"""Bounded streaming parser for canonical VNN-LIB 2.0 queries."""

from __future__ import annotations

__docformat__ = "restructuredtext"
__all__ = ["STREAMING_ABI", "try_parse_canonical_query"]

import gzip
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO, TypeAlias

from torchvnnlib._query import (
    VNNLibBranch,
    VNNLibCapabilities,
    VNNLibComparator,
    VNNLibConstant,
    VNNLibConstraint,
    VNNLibExpression,
    VNNLibInputDomain,
    VNNLibNetwork,
    VNNLibParseBackend,
    VNNLibQuery,
    VNNLibTensor,
    VNNLibTensorKind,
    VNNLibVariable,
    VNNLibVersion,
    _pack_input_domain,
)

STREAMING_ABI = 2

_MAX_LINE_CHARS = 1024 * 1024
# ``<2.0>`` is one version token in the official grammar; a spaced
# ``< 2.0 >`` lexes as three tokens and so falls back to the official parser.
_TOKEN_RE = re.compile(r"\s+|;[^\r\n]*|<[0-9]+\.[0-9]+>|<=|>=|!=|==|[()\[\],<>]|[^\s()\[\],;<>!=]+")
# The official 1.0.2 grammar gives Float32 and Real comparisons a decimal
# literal with digits on both sides of the point. Keeping this recognizer
# narrower than Python's float syntax prevents the fast path from accepting a
# query that the language authority rejects.
_DECIMAL = r"-?[0-9]+\.[0-9]+"
_NUMBER_RE = re.compile(_DECIMAL)
# Fuse two closed bounds only if both name the exact same scalar.
_PAIR = (
    r"\(>= (?P<variable>(?P<name>[A-Za-z][A-Za-z0-9_]*)\[(?P<indices>[0-9]+(?:,[0-9]+)*)\]) "
    rf"(?P<lower>{_DECIMAL})\) \(<= (?P=variable) (?P<upper>{_DECIMAL})\)"
)
_BRANCH_PAIR = re.compile(_PAIR)
_GLOBAL_PAIR = re.compile(rf"\(assert \(and {_PAIR}\)\)")
_Bound: TypeAlias = tuple[str, tuple[int, ...], VNNLibComparator, str]
# Narrower than the official identifier grammar on purpose: anything else
# (and every grammar keyword) is left to the official parser to accept or
# reject, so the fast path never accepts a query the authority rejects.
_SYMBOL_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_KEYWORDS = frozenset(
    {"and", "or", "not", "assert", "true", "false", "let", "ite", "real", "bool"}
    | {f"{kind}{bits}" for kind in ("float", "int", "uint") for bits in (8, 16, 32, 64)}
)
_COMPARATORS = {
    "<": VNNLibComparator.LT,
    "<=": VNNLibComparator.LE,
    "==": VNNLibComparator.EQ,
    "!=": VNNLibComparator.NE,
    ">=": VNNLibComparator.GE,
    ">": VNNLibComparator.GT,
}
_REVERSED_COMPARATOR = {
    VNNLibComparator.LT: VNNLibComparator.GT,
    VNNLibComparator.LE: VNNLibComparator.GE,
    VNNLibComparator.EQ: VNNLibComparator.EQ,
    VNNLibComparator.NE: VNNLibComparator.NE,
    VNNLibComparator.GE: VNNLibComparator.LE,
    VNNLibComparator.GT: VNNLibComparator.LT,
}
_DTYPES = {"float32": "F32", "real": "Real"}


class _NotCanonicalError(Exception):
    """Signal that the official parser must own this query."""


class _TokenStream:
    """Single-token lookahead retaining at most one bounded source line."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._line = ""
        self._position = 0
        self._lookahead: str | None = None

    def peek(self) -> str | None:
        """Leave the cursor at the first non-comment token."""
        while self._lookahead is None:
            if self._position == len(self._line):
                self._line = self._stream.readline(_MAX_LINE_CHARS + 1)
                self._position = 0
                if not self._line:
                    return None
                if len(self._line) > _MAX_LINE_CHARS:
                    raise _NotCanonicalError("source line exceeds streaming grammar limit")
            match = _TOKEN_RE.match(self._line, self._position)
            if match is None:
                raise _NotCanonicalError("unsupported lexical token")
            token = match.group()
            if token.isspace() or token.startswith(";"):
                self._position = match.end()
            else:
                self._lookahead = token
        return self._lookahead

    def take(self) -> str:
        """Consume and return one token."""
        token = self.peek()
        if token is None:
            raise _NotCanonicalError("unexpected end of file")
        self._position += len(token)
        self._lookahead = None
        return token

    def input_bounds(
        self,
        pattern: re.Pattern[str],
        tensors: dict[str, VNNLibTensor],
    ) -> Iterator[_Bound]:
        """Consume complete pairs only where the enclosing grammar permits them."""
        while self.peek() == "(":
            pair = pattern.match(self._line, self._position)
            if pair is None:
                break
            tensor = tensors.get(pair["name"])
            if tensor is None or tensor.kind is not VNNLibTensorKind.INPUT:
                break
            lower, upper = pair["lower"], pair["upper"]
            if not (math.isfinite(float(lower)) and math.isfinite(float(upper))):
                raise _NotCanonicalError("non-finite numeric literal")
            indices = tuple(map(int, pair["indices"].split(",")))
            _check_indices(tensor, indices)
            self._lookahead = None
            self._position = pair.end()
            yield tensor.name, indices, VNNLibComparator.GE, lower
            yield tensor.name, indices, VNNLibComparator.LE, upper

    def expect(self, expected: str) -> None:
        """Consume one exact grammar token."""
        if self.take() != expected:
            raise _NotCanonicalError(f"expected {expected!r}")


def _symbol(tokens: _TokenStream) -> str:
    value = tokens.take()
    if _SYMBOL_RE.fullmatch(value) is None or value.lower() in _KEYWORDS:
        raise _NotCanonicalError("unsupported symbol")
    return value


def _is_ascii_decimal(token: str) -> bool:
    """Whether ``token`` is a plain ASCII decimal (``str.isdecimal`` admits any script)."""
    return token.isascii() and token.isdecimal()


def _shape(tokens: _TokenStream) -> tuple[int, ...]:
    tokens.expect("[")
    dimensions: list[int] = []
    while True:
        token = tokens.take()
        if not _is_ascii_decimal(token) or int(token) <= 0:
            raise _NotCanonicalError("invalid tensor dimension")
        dimensions.append(int(token))
        delimiter = tokens.take()
        if delimiter == "]":
            return tuple(dimensions)
        if delimiter != ",":
            raise _NotCanonicalError("invalid tensor shape")


def _tensor_declaration(
    tokens: _TokenStream,
    *,
    network_name: str,
    keyword: str,
) -> VNNLibTensor:
    kind = {
        "declare-input": VNNLibTensorKind.INPUT,
        "declare-output": VNNLibTensorKind.OUTPUT,
    }.get(keyword)
    if kind is None:
        raise _NotCanonicalError("unsupported network declaration")
    name = _symbol(tokens)
    try:
        dtype = _DTYPES[tokens.take()]
    except KeyError as error:
        raise _NotCanonicalError("unsupported tensor dtype") from error
    shape = _shape(tokens)
    tokens.expect(")")
    return VNNLibTensor(
        name=name,
        network_name=network_name,
        kind=kind,
        dtype=dtype,
        shape=shape,
    )


def _network(tokens: _TokenStream) -> VNNLibNetwork:
    tokens.expect("(")
    tokens.expect("declare-network")
    name = _symbol(tokens)
    tensors: list[VNNLibTensor] = []
    while tokens.peek() == "(":
        tokens.take()
        tensors.append(
            _tensor_declaration(
                tokens,
                network_name=name,
                keyword=tokens.take(),
            )
        )
    tokens.expect(")")
    inputs = tuple(tensor for tensor in tensors if tensor.kind is VNNLibTensorKind.INPUT)
    outputs = tuple(tensor for tensor in tensors if tensor.kind is VNNLibTensorKind.OUTPUT)
    if not inputs or len(outputs) != 1:
        raise _NotCanonicalError("streaming grammar requires inputs and one output")
    if len({tensor.name for tensor in tensors}) != len(tensors):
        raise _NotCanonicalError("tensor names must be unique")
    return VNNLibNetwork(name=name, inputs=inputs, hidden=(), outputs=outputs)


def _number(token: str) -> VNNLibConstant:
    if _NUMBER_RE.fullmatch(token) is None:
        raise _NotCanonicalError("unsupported numeric literal")
    value = float(token)
    if not math.isfinite(value):
        raise _NotCanonicalError("non-finite numeric literal")
    return VNNLibConstant(value=value, lexeme=token)


def _operand(
    tokens: _TokenStream,
    tensors: dict[str, VNNLibTensor],
) -> VNNLibExpression:
    token = tokens.take()
    if _NUMBER_RE.fullmatch(token) is not None:
        return _number(token)
    try:
        tensor = tensors[token]
    except KeyError as error:
        raise _NotCanonicalError("unknown or unsupported variable") from error
    tokens.expect("[")
    indices: list[int] = []
    if tokens.peek() != "]":
        while True:
            index = tokens.take()
            if not _is_ascii_decimal(index):
                raise _NotCanonicalError("invalid tensor index")
            indices.append(int(index))
            delimiter = tokens.take()
            if delimiter == "]":
                break
            if delimiter != ",":
                raise _NotCanonicalError("invalid tensor index list")
    else:
        tokens.take()
    coordinates = tuple(indices)
    _check_indices(tensor, coordinates)
    return VNNLibVariable(tensor=tensor, indices=coordinates)


def _check_indices(tensor: VNNLibTensor, indices: tuple[int, ...]) -> None:
    if len(indices) != len(tensor.shape) or any(
        index >= dimension for index, dimension in zip(indices, tensor.shape, strict=True)
    ):
        raise _NotCanonicalError("tensor index is outside its declaration")


def _comparison(
    tokens: _TokenStream,
    tensors: dict[str, VNNLibTensor],
) -> tuple[_Bound | None, VNNLibConstraint | None, bool]:
    tokens.expect("(")
    try:
        comparator = _COMPARATORS[tokens.take()]
    except KeyError as error:
        raise _NotCanonicalError("unsupported comparison") from error
    lhs = _operand(tokens, tensors)
    rhs = _operand(tokens, tensors)
    tokens.expect(")")
    if isinstance(lhs, VNNLibVariable) and isinstance(rhs, VNNLibConstant):
        variable, constant, normalized = lhs, rhs, comparator
    elif isinstance(rhs, VNNLibVariable) and isinstance(lhs, VNNLibConstant):
        variable, constant = rhs, lhs
        normalized = _REVERSED_COMPARATOR[comparator]
    else:
        raise _NotCanonicalError("comparison must relate one tensor scalar and one number")
    strict = comparator in {VNNLibComparator.LT, VNNLibComparator.GT}
    if variable.tensor.kind is VNNLibTensorKind.INPUT:
        if normalized is VNNLibComparator.NE:
            raise _NotCanonicalError("not-equal input bounds require the official parser")
        return (
            (variable.tensor.name, variable.indices, normalized, constant.lexeme),
            None,
            strict,
        )
    return None, VNNLibConstraint(comparator=comparator, lhs=lhs, rhs=rhs), strict


def _disjunction(
    tokens: _TokenStream,
    network: VNNLibNetwork,
    tensors: dict[str, VNNLibTensor],
) -> tuple[tuple[VNNLibBranch, ...], tuple[VNNLibInputDomain, ...], bool]:
    """Keep each conjunction's input bounds local to its output constraints."""
    tokens.expect("(")
    tokens.expect("or")
    branches: list[VNNLibBranch] = []
    domains: list[VNNLibInputDomain] = []
    has_strict = False
    while tokens.peek() == "(":
        tokens.take()
        tokens.expect("and")
        bounds: list[_Bound] = []
        constraints: list[VNNLibConstraint] = []
        while True:
            bounds.extend(tokens.input_bounds(_BRANCH_PAIR, tensors))
            if tokens.peek() != "(":
                break
            bound, constraint, strict = _comparison(tokens, tensors)
            has_strict |= strict
            if bound is not None:
                bounds.append(bound)
            if constraint is not None:
                constraints.append(constraint)
        tokens.expect(")")
        if not bounds or not constraints:
            raise _NotCanonicalError("each canonical branch requires input and output constraints")
        branches.append(tuple(constraints))
        domains.append(_pack_input_domain(network.inputs, bounds))
    if not branches:
        raise _NotCanonicalError("canonical disjunction must contain at least one branch")
    tokens.expect(")")
    return tuple(branches), tuple(domains), has_strict


def _query(tokens: _TokenStream) -> VNNLibQuery:
    """Parse the supported canonical streaming subset into one owned query."""
    tokens.expect("(")
    tokens.expect("vnnlib-version")
    tokens.expect("<2.0>")
    tokens.expect(")")
    network = _network(tokens)
    tensors = {t.name: t for t in (*network.inputs, *network.outputs)}
    global_domain = _pack_input_domain(network.inputs, tokens.input_bounds(_GLOBAL_PAIR, tensors))
    tokens.expect("(")
    tokens.expect("assert")
    branches: tuple[VNNLibBranch, ...]
    domains: tuple[VNNLibInputDomain, ...]
    if len(global_domain):
        _, constraint, has_strict = _comparison(tokens, tensors)
        if constraint is None:
            raise _NotCanonicalError("expected an output comparison after global inputs")
        branches = ((constraint,),)
        domains = (_pack_input_domain(network.inputs, ()),)
    else:
        branches, domains, has_strict = _disjunction(tokens, network, tensors)
    tokens.expect(")")
    if tokens.peek() is not None:
        raise _NotCanonicalError("canonical query has trailing statements")
    return VNNLibQuery(
        version=VNNLibVersion(2, 0),
        networks=(network,),
        branches=branches,
        capabilities=VNNLibCapabilities(
            has_hidden=False,
            has_multiple_networks=False,
            has_multiple_inputs=len(network.inputs) > 1,
            has_multiple_outputs=False,
            has_nonlinear=False,
            has_strict_comparisons=has_strict,
        ),
        global_input_domain=global_domain,
        branch_input_domains=domains,
        parse_backend=VNNLibParseBackend.CANONICAL_STREAM,
    )


@contextmanager
def _open_text(source: Path) -> Iterator[TextIO]:
    """Open plain or gzip-compressed UTF-8 text with one ownership shape."""
    if source.suffix == ".gz":
        with gzip.open(source, mode="rt", encoding="utf-8") as stream:
            yield stream
    else:
        with source.open(mode="rt", encoding="utf-8") as stream:
            yield stream


def try_parse_canonical_query(path: str | Path) -> VNNLibQuery | None:
    """Return a streamed query, or ``None`` when the official parser must run."""
    try:
        with _open_text(Path(path)) as stream:
            return _query(_TokenStream(stream))
    except _NotCanonicalError:
        return None
