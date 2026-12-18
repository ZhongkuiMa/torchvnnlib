"""AST expression types for VNN-LIB formula representation."""
# pyright: reportIncompatibleMethodOverride=false

from __future__ import annotations

from abc import ABC, abstractmethod
from fractions import Fraction
from typing import Literal

__docformat__ = "restructuredtext"
__all__ = [
    "Add",
    "And",
    "BinaryOp",
    "Cst",
    "Div",
    "Eq",
    "Expr",
    "Geq",
    "Leq",
    "Mul",
    "NaryOp",
    "Or",
    "Sub",
    "Var",
]


class Expr(ABC):
    """Abstract base class for all VNN-LIB AST expression nodes."""

    __slots__ = ("_has_input_vars", "_has_output_vars")

    _has_input_vars: bool | None
    _has_output_vars: bool | None

    def __init__(self) -> None:
        self._has_input_vars = None
        self._has_output_vars = None

    @abstractmethod
    def __repr__(self) -> str:
        """Return string representation."""

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """Check equality. Must be implemented in subclasses."""

    def __hash__(self) -> int:
        return hash(self.__repr__())

    @property
    def has_input_vars(self) -> bool:
        """Check if expression contains input variables (X_*)."""
        if self._has_input_vars is None:
            self._has_input_vars = self._compute_has_input_vars()
        return self._has_input_vars

    @property
    def has_output_vars(self) -> bool:
        """Check if expression contains output variables (Y_*)."""
        if self._has_output_vars is None:
            self._has_output_vars = self._compute_has_output_vars()
        return self._has_output_vars

    def _compute_has_input_vars(self) -> bool:
        """Compute whether expression contains input variables. Override in subclasses."""
        return False

    def _compute_has_output_vars(self) -> bool:
        """Compute whether expression contains output variables. Override in subclasses."""
        return False


class Cst(Expr):
    """Constant literal node in a VNN-LIB expression.

    :param value: The numeric constant value.
    """

    __slots__ = ("value",)

    def __init__(self, value: float | Fraction) -> None:
        super().__init__()
        self.value = value

    def __repr__(self) -> str:
        return f"{self.value}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Cst):
            return False
        return self.value == other.value

    def __hash__(self) -> int:
        return hash(self.value)


class Var(Expr):
    """Variable reference node (``X_i`` for inputs, ``Y_i`` for outputs).

    :param name: Variable name in ``X_<idx>`` or ``Y_<idx>`` format.
    :raises ValueError: If name does not match the expected format.
    """

    __slots__ = ("index", "name", "var_type")

    name: str
    var_type: Literal["X", "Y"]
    index: int

    def __init__(self, name: str) -> None:
        """Store variable name, type, and index.

        :param name: Variable name (e.g., ``X_0``, ``Y_3``).
        :raises ValueError: If name does not match ``X_<idx>`` or ``Y_<idx>``,
            or carries a leading-zero index (``X_007``) that would corrupt
            round-trip equality.
        """
        super().__init__()
        if len(name) < 3 or name[0] not in ("X", "Y") or name[1] != "_" or not name[2:].isdigit():
            raise ValueError(f"Variable name must match 'X_<idx>' or 'Y_<idx>', got: {name!r}")
        idx_str = name[2:]
        if len(idx_str) > 1 and idx_str[0] == "0":
            raise ValueError(
                f"Variable index must not have leading zeros (got {name!r}); "
                "ambiguous round-trip with int parsing."
            )
        self.name = name
        self.var_type = name[0]  # type: ignore[assignment]
        self.index = int(idx_str)
        self._has_input_vars = self.var_type == "X"
        self._has_output_vars = self.var_type == "Y"

    def __repr__(self) -> str:
        return f"{self.name}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Var):
            return False
        return self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def _compute_has_input_vars(self) -> bool:
        """Compute whether this variable is an input variable."""
        return self.var_type == "X"

    def _compute_has_output_vars(self) -> bool:
        """Compute whether this variable is an output variable."""
        return self.var_type == "Y"


class BinaryOp(Expr):
    """Abstract base for binary operations with left and right operands.

    :param left: Left operand expression.
    :param right: Right operand expression.
    """

    __slots__ = ("left", "right")

    def __init__(self, left: Expr, right: Expr) -> None:
        super().__init__()
        self.left = left
        self.right = right

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BinaryOp):
            return False
        return self.left == other.left and self.right == other.right

    def __hash__(self) -> int:
        return hash((self.left, self.right))

    def _compute_has_input_vars(self) -> bool:
        """Compute whether either operand contains input variables."""
        return self.left.has_input_vars or self.right.has_input_vars

    def _compute_has_output_vars(self) -> bool:
        """Compute whether either operand contains output variables."""
        return self.left.has_output_vars or self.right.has_output_vars


class NaryOp(Expr):
    """Abstract base for n-ary operations with a variable number of operands.

    :param args: List of operand expressions.
    """

    __slots__ = ("args",)

    def __init__(self, args: list[Expr]) -> None:
        super().__init__()
        self.args = args

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NaryOp):
            return False
        if len(self.args) != len(other.args):
            return False
        return all(a == b for a, b in zip(self.args, other.args, strict=True))

    def __hash__(self) -> int:
        return hash(tuple(self.args))

    def __iter__(self):
        return iter(self.args)

    def _compute_has_input_vars(self) -> bool:
        """Compute whether any operand contains input variables."""
        return any(arg.has_input_vars for arg in self.args)

    def _compute_has_output_vars(self) -> bool:
        """Compute whether any operand contains output variables."""
        return any(arg.has_output_vars for arg in self.args)


# Concrete operator subclasses do not redefine ``__eq__``, so Python keeps
# inheriting ``__hash__`` from ``BinaryOp`` / ``NaryOp`` automatically. Each
# class only owns its ``__repr__``.


class Add(NaryOp):
    """N-ary addition node ``(+ a b ...)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(+ {' '.join(map(str, self.args))})"


class Sub(BinaryOp):
    """Binary subtraction node ``(- left right)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(- {self.left} {self.right})"


class Mul(BinaryOp):
    """Binary multiplication node ``(* left right)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(* {self.left} {self.right})"


class Div(BinaryOp):
    """Binary division node ``(/ left right)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(/ {self.left} {self.right})"


class Eq(BinaryOp):
    """Equality constraint node ``(= left right)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(= {self.left} {self.right})"


class Leq(BinaryOp):
    """Less-than-or-equal constraint ``(<= left right)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(<= {self.left} {self.right})"


class Geq(BinaryOp):
    """Greater-than-or-equal constraint ``(>= left right)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(>= {self.left} {self.right})"


class And(NaryOp):
    """Logical conjunction node ``(and a b ...)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(and {' '.join(map(str, self.args))})"


class Or(NaryOp):
    """Logical disjunction node ``(or a b ...)`` in VNN-LIB S-expression form."""

    def __repr__(self) -> str:
        return f"(or {' '.join(map(str, self.args))})"
