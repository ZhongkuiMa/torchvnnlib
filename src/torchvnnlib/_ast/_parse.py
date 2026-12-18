"""Recursive descent parser for tokenized VNN-LIB S-expressions."""

__docformat__ = "restructuredtext"
__all__ = ["parse"]

import logging
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import partial
from typing import Final

from torchvnnlib._ast._expr import Add, And, Cst, Div, Eq, Expr, Geq, Leq, Mul, Or, Sub, Var
from torchvnnlib._logging import _enable_verbose

_logger = logging.getLogger(__name__)

OPS_MAP: Final[dict[str, tuple[type[Expr], bool]]] = {
    "and": (And, True),
    "or": (Or, True),
    "+": (Add, True),
    "<=": (Leq, False),
    ">=": (Geq, False),
    "=": (Eq, False),
    "-": (Sub, False),
    "*": (Mul, False),
    "/": (Div, False),
}

# Soft recursion guard: VNN-LIB nesting beyond this is almost certainly hostile
# input. Raised before Python's own RecursionError so users get a useful message
# instead of a stack-frame dump.
_MAX_PARSE_DEPTH: Final[int] = 500
_MAX_DECIMAL_DIGITS: Final[int] = 4096


def _parse_tokens_list(
    tokens_list: list[deque[str]],
    verbose: bool = False,
    use_parallel: bool = True,
    *,
    exact: bool = False,
) -> list[Expr]:
    """Parse tokens with optional parallel processing.

    :param tokens_list: One deque of tokens per S-expression line.
    :param verbose: Emit timing logs.
    :param use_parallel: Run parses in a thread pool.
    :return: One ``Expr`` per input deque.
    """
    if verbose:
        _enable_verbose()

    parse_one = partial(_parse_tokens, exact=exact)
    if not use_parallel:
        t = time.perf_counter()
        exprs = [parse_one(tokens) for tokens in tokens_list]
        if verbose:
            _logger.info(f"    - Parse tokens (sequential): {time.perf_counter() - t:.4f}s")
        return exprs

    t = time.perf_counter()
    with ThreadPoolExecutor() as executor:
        exprs = list(executor.map(parse_one, tokens_list))
        if verbose:
            _logger.info(f"    - Parse tokens (parallel): {time.perf_counter() - t:.4f}s")
    return exprs


def _pop_token(tokens: deque[str], context: str) -> str:
    """Pop one token or raise a grammar error with local context."""
    if not tokens:
        raise ValueError(f"Unexpected end of VNN-LIB expression while parsing {context}.")
    return tokens.popleft()


def _pop_closing_paren(tokens: deque[str], context: str) -> None:
    """Consume the closing parenthesis for ``context`` or fail closed."""
    token = _pop_token(tokens, context)
    if token != ")":
        raise ValueError(f"Expected ')' after {context}, got {token!r}.")


def _atom(token: str, *, exact: bool) -> Expr:
    """Read numeric atoms before any algebra or deduplication can change their value."""
    try:
        value = float(token)
    except ValueError:
        return Var(token)
    if not exact:
        return Cst(value)
    if not math.isfinite(value):
        raise ValueError("Exact input requires finite literals within binary64 range")
    try:
        decimal = Decimal(token)
    except InvalidOperation as error:
        raise ValueError("Invalid decimal literal") from error
    # Bound the power of ten before allocating its denominator. A short
    # scientific literal can otherwise request an arbitrarily large integer.
    if decimal.is_zero():
        return Cst(Fraction(0))
    if len(token) > _MAX_DECIMAL_DIGITS or decimal.adjusted() < -_MAX_DECIMAL_DIGITS:
        raise ValueError("Exact decimal literal exceeds the precision limit")
    return Cst(Fraction(decimal))


def _parse_expr(tokens: deque[str], depth: int, *, exact: bool = False) -> Expr:
    """Parse one expression from ``tokens``.

    Uses ``deque.popleft`` (O(1)) for token consumption -- list-based pop is
    thousands of times slower at this scale.

    :param tokens: Tokens for one S-expression.
    :param depth: Current recursion depth (internal).
    :return: Root ``Expr`` of the parsed subtree.
    :raises ValueError: On unknown operator or excessive nesting.
    """
    if depth > _MAX_PARSE_DEPTH:
        raise ValueError(
            f"VNN-LIB expression exceeds max nesting depth ({_MAX_PARSE_DEPTH}); "
            "input is likely malformed or adversarial."
        )

    tok = _pop_token(tokens, "expression")

    if tok == "(":
        op = _pop_token(tokens, "operator")

        if op == "assert":
            expr = _parse_expr(tokens, depth + 1, exact=exact)
            _pop_closing_paren(tokens, "assert expression")
            return expr

        op_info = OPS_MAP.get(op)
        if op_info is not None:
            op_class, is_nary = op_info

            args = []
            while tokens and tokens[0] != ")":
                args.append(_parse_expr(tokens, depth + 1, exact=exact))
            _pop_closing_paren(tokens, f"{op} expression")
            if is_nary:
                return op_class(args)  # type: ignore[call-arg]
            if op == "-" and len(args) == 1:
                if isinstance(args[0], Cst):
                    return Cst(-args[0].value)
                return Sub(Cst(Fraction(0) if exact else 0.0), args[0])
            if len(args) != 2:
                expected = "one or two" if op == "-" else "two"
                raise ValueError(f"Operator {op!r} expects {expected} operands, got {len(args)}.")
            return op_class(args[0], args[1])  # type: ignore[call-arg]
        raise ValueError(f"Unknown operator: {op}")

    return _atom(tok, exact=exact)


def _parse_tokens(tokens: deque[str], depth: int = 0, *, exact: bool = False) -> Expr:
    """Parse exactly one complete S-expression token stream.

    :param tokens: Tokens for one top-level S-expression.
    :param depth: Initial recursion depth, retained for internal compatibility.
    :return: Root ``Expr`` of the parsed expression.
    :raises ValueError: On incomplete input or unconsumed trailing tokens.
    """
    expr = _parse_expr(tokens, depth, exact=exact)
    if tokens:
        raise ValueError(f"Unexpected trailing tokens after VNN-LIB expression: {list(tokens)!r}")
    return expr


def _merge_all_exprs_as_and(exprs_list: list[Expr]) -> Expr:
    """Merge a list of expressions under a single ``And`` (or pass through if singleton).

    :param exprs_list: Top-level expressions parsed from the file.
    :return: Single ``Expr`` representing the conjunction.
    """
    if len(exprs_list) == 1:
        return exprs_list[0]
    return And(exprs_list)


def parse(
    tokens_list: list[deque[str]],
    verbose: bool = False,
    use_parallel: bool = True,
    *,
    exact: bool = False,
) -> Expr:
    """Parse a VNN-LIB token stream into an ``Expr`` tree.

    :param tokens_list: One deque of tokens per assertion line.
    :param verbose: Emit timing logs.
    :param use_parallel: Run per-line parses in a thread pool.
    :param exact: Preserve finite decimal constants as rational numbers.
    :return: Root ``Expr`` of the parsed file (an ``And`` for multi-assert files).
    """
    if verbose:
        _enable_verbose()

    # No global ``sys.setrecursionlimit`` adjustment: mutating it from a worker
    # racing with other threads (parallel parse, host application) corrupts a
    # process-wide setting. The :data:`_MAX_PARSE_DEPTH` soft cap rejects
    # adversarial nesting long before CPython's own limit is hit.
    exprs_list = _parse_tokens_list(
        tokens_list, verbose=verbose, use_parallel=use_parallel, exact=exact
    )

    t = time.perf_counter()
    expr = _merge_all_exprs_as_and(exprs_list)
    if verbose:
        _logger.info(f"    - Merge exprs: {time.perf_counter() - t:.4f}s")

    return expr
