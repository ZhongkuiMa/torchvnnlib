"""Fast type detection and simple-pattern parsing for VNN-LIB files."""

__docformat__ = "restructuredtext"
__all__ = [
    "ParsedPatterns",
    "VNNLIBType",
    "fast_detect_type",
    "parse_simple_patterns",
]

import logging
import time
from typing import TypedDict

from torchvnnlib._ast import And, Cst, Eq, Expr, Geq, Leq, Or, Var, parse, tokenize
from torchvnnlib._fast_type._enums import VNNLIBType
from torchvnnlib._fast_type._utils import (
    SIMPLE_INPUT_BOUND_PATTERN,
    SIMPLE_OUTPUT_BOUND_PATTERN,
    SIMPLE_OUTPUT_CONSTRAINT_PATTERN,
)
from torchvnnlib._logging import _enable_verbose


# Public structural type for :func:`parse_simple_patterns` results. Replaces
# the prior bare ``dict[str, Any]`` so static type-checkers catch key typos.
# The runtime value is still a plain ``dict`` -- existing callers that
# subscript by string key keep working unchanged.
class ParsedPatterns(TypedDict):
    """Buckets returned by :func:`parse_simple_patterns`.

    The three ``simple_*`` lists carry already-classified constraint tuples;
    ``complex_lines`` carries the residual lines that did not match any simple
    regex and must fall through to the AST path.
    """

    simple_input_bounds: list[tuple[str, str, int, float]]
    simple_output_constrs: list[tuple[str, str, int, str, int]]
    simple_output_bounds: list[tuple[str, str, int, float]]
    complex_lines: list[str]


_logger = logging.getLogger(__name__)


def _comparison_form(expr: Expr) -> str | None:
    """Return the exact terminal form implemented by a fast lowering."""
    if not isinstance(expr, Leq | Geq | Eq):
        return None
    left = expr.left
    right = expr.right
    if isinstance(left, Var) and isinstance(right, Cst):
        return f"{left.var_type}_BOUND"
    if (
        isinstance(expr, Leq | Geq)
        and isinstance(left, Var)
        and isinstance(right, Var)
        and left.var_type == right.var_type == "Y"
    ):
        return "Y_COMPARE"
    return None


def _disjunction_kind(expr: Expr) -> str | None:
    """Match one OR against the exact grammar of its fast processor."""
    if not isinstance(expr, Or) or not expr.args:
        return None
    branch_forms: list[set[str]] = []
    for branch in expr.args:
        if not isinstance(branch, And) or not branch.args:
            return None
        forms: set[str] = set()
        for comparison in branch.args:
            form = _comparison_form(comparison)
            if form is None:
                return None
            forms.add(form)
        branch_forms.append(forms)
    all_forms = set().union(*branch_forms)
    if all_forms == {"X_BOUND"}:
        return "X"
    if all_forms <= {"Y_BOUND", "Y_COMPARE"}:
        return "Y"
    if all(forms == {"X_BOUND", "Y_BOUND"} for forms in branch_forms):
        return "MIXED"
    return None


def _classify_strict_exprs(assertions: list[Expr]) -> VNNLIBType:
    """Match all assertions against one processor's complete ordered grammar."""
    forms: list[str] = []
    for assertion in assertions:
        comparison_form = _comparison_form(assertion)
        if comparison_form == "X_BOUND":
            forms.append("simple_input")
            continue
        if comparison_form in {"Y_BOUND", "Y_COMPARE"}:
            forms.append("simple_output")
            continue
        disjunction_kind = _disjunction_kind(assertion)
        if disjunction_kind == "X":
            forms.append("or_input")
        elif disjunction_kind == "Y":
            forms.append("or_output")
        elif disjunction_kind == "MIXED":
            forms.append("or_mixed")
        else:
            return VNNLIBType.COMPLEX

    form_set = set(forms)
    if form_set == {"simple_input", "simple_output"}:
        return VNNLIBType.TYPE1
    if forms.count("or_output") == 1 and form_set == {"simple_input", "or_output"}:
        return VNNLIBType.TYPE2
    if forms.count("or_input") == 1 and form_set == {"or_input", "simple_output"}:
        return VNNLIBType.TYPE3
    if forms == ["or_input", "or_output"]:
        return VNNLIBType.TYPE4
    if forms == ["or_mixed"]:
        return VNNLIBType.TYPE5
    return VNNLIBType.COMPLEX


def fast_detect_type(lines: list[str], verbose: bool = False) -> VNNLIBType:
    """Classify VNN-LIB structural shape without building an AST.

    :param lines: Preprocessed assertion lines.
    :param verbose: Emit timing logs.
    :return: :class:`VNNLIBType` enum value.
    """
    start_time = time.perf_counter()

    if verbose:
        _enable_verbose()

    try:
        tokens = tokenize(lines, verbose=False, use_parallel=False)
        if any(
            operator in line_tokens for line_tokens in tokens for operator in {"+", "-", "*", "/"}
        ):
            return VNNLIBType.COMPLEX
        assertions = [parse([line_tokens], use_parallel=False) for line_tokens in tokens]
    except ValueError:
        return VNNLIBType.COMPLEX
    vnnlib_type = _classify_strict_exprs(assertions)

    if verbose:
        elapsed = time.perf_counter() - start_time
        _logger.info(f"  Fast type detection: {elapsed:.4f}s")
        _logger.info(f"    Detected: {vnnlib_type.name}")
        _logger.info("    Classification required complete AST consumption")

    return vnnlib_type


def parse_simple_patterns(lines: list[str], verbose: bool = False) -> ParsedPatterns:
    """Parse simple input/output bound patterns without building an AST.

    Recognises three flat regex shapes:

    - Simple input bound: ``(assert (<=/>=|= X_5 0.123))``
    - Simple output constraint: ``(assert (<=/>= Y_0 Y_1))``
    - Simple output bound: ``(assert (<=/>=|= Y_5 0.123))``

    Anything else lands in ``complex_lines`` for the AST fallback. Call this
    once the file's :class:`VNNLIBType` is known and you only need the simple
    buckets.

    :param lines: Preprocessed assertion lines.
    :param verbose: Print timing information.
    :return: :class:`ParsedPatterns` mapping bucket names to constraint
        tuples (input/output bounds, output constraints) and residual lines.
    """
    start_time = time.perf_counter()

    if verbose:
        _enable_verbose()

    simple_input_bounds = []
    simple_output_constrs = []
    simple_output_bounds = []
    complex_lines = []

    for line in lines:
        stripped = line.strip()

        # Skip OR/AND structures - these are complex
        if stripped.startswith("(assert (or"):
            complex_lines.append(line)
            continue

        # Try to parse simple assertions
        if stripped.startswith("(assert"):
            has_x = "X_" in stripped
            has_y = "Y_" in stripped

            # Simple input bound: (assert (<=/>=|= X_5 0.123))
            if has_x and not has_y:
                match = SIMPLE_INPUT_BOUND_PATTERN.match(line)
                if match:
                    op, var_prefix, idx, value = match.groups()
                    simple_input_bounds.append((op, var_prefix, int(idx), float(value)))
                else:
                    complex_lines.append(line)
                continue

            # Simple output patterns
            if has_y and not has_x:
                # Try simple output constraint: (assert (<=/>= Y_0 Y_1))
                match = SIMPLE_OUTPUT_CONSTRAINT_PATTERN.match(line)
                if match:
                    op, var_prefix1, idx1, var_prefix2, idx2 = match.groups()
                    simple_output_constrs.append(
                        (op, var_prefix1, int(idx1), var_prefix2, int(idx2))
                    )
                    continue
                # Try simple output bound: (assert (<=/>=|= Y_5 0.123))
                match = SIMPLE_OUTPUT_BOUND_PATTERN.match(line)
                if match:
                    op, var_prefix, idx, value = match.groups()
                    simple_output_bounds.append((op, var_prefix, int(idx), float(value)))
                    continue

            # No match - complex
            complex_lines.append(line)
            continue

        # Other lines - complex
        complex_lines.append(line)

    data: ParsedPatterns = {
        "simple_input_bounds": simple_input_bounds,
        "simple_output_constrs": simple_output_constrs,
        "simple_output_bounds": simple_output_bounds,
        "complex_lines": complex_lines,
    }

    if verbose:
        elapsed = time.perf_counter() - start_time
        _logger.info(f"  Parse simple patterns: {elapsed:.4f}s")
        _logger.info(f"    Input bounds: {len(simple_input_bounds)}")
        _logger.info(f"    Output constraints: {len(simple_output_constrs)}")
        _logger.info(f"    Output bounds: {len(simple_output_bounds)}")
        _logger.info(f"    Complex lines: {len(complex_lines)}")

    return data
