"""Shared helpers for the stats namespace: value coercion and the mixin base."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Self, Sequence

import polars as pl

from core_lens.errors import check_columns
from core_lens.utils.polars_utils import collect_lf

if TYPE_CHECKING:
    from core_lens.base.result import Result


def _coerce_method(method: Any, enum_cls: type[Enum]) -> Any:
    """Return ``method`` as a member of ``enum_cls`` when it names one.

    Accepts the enum member itself, its value (``"spearman"``) or its name
    (``"SPEARMAN"``), case-insensitively.  Anything else is returned unchanged
    so the caller's own check raises its usual error.
    """
    if isinstance(method, enum_cls) or not isinstance(method, str):
        return method
    key = method.strip().casefold()
    for member in enum_cls:
        if key in (str(member.value).casefold(), member.name.casefold()):
            return member
    return method


def _sf(x: object) -> float:
    """Narrow a polars scalar (mean/std/median/quantile return type) to float.

    Polars returns a wide union that includes non-numeric types; mypy cannot
    narrow it automatically. This helper asserts the value is numeric at
    runtime and returns a proper ``float``, or ``nan`` when the value is
    ``None`` (empty series).

    Args:
        x: The scalar value returned by a Polars aggregation.

    Returns:
        float: The numeric value as a float, or NaN if the input is None.

    """
    if x is None:
        return float("nan")
    return float(x)  # type: ignore[arg-type]


class _StatsBase:
    """State and helpers shared by every stats mixin: the bound ``Result``."""

    def __init__(self, result: Result) -> None:
        """Initialize StatsNamespace.

        Args:
            result: The parent Result object this namespace is bound to.
        """
        self._r = result

    def _check_columns(self, cols: Sequence[str | None], method: str) -> None:
        """Raise UnknownColumnError (with close matches) for unknown column names."""

        check_columns(
            [c for c in cols if c is not None],
            self._r.columns,
            f"StatsNamespace.{method}",
        )

    def _with_exprs(
        self, cols: Sequence[str | pl.Expr]
    ) -> tuple[Self, list[str], dict[str, str]]:
        """Turn expression arguments into derived columns.

        Args:
            cols (Sequence[str | pl.Expr]): Column names or Polars expressions.

        Returns:
            tuple[StatsNamespace, list[str], dict[str, str]]: The namespace to
            run on (``self`` when every item is a name), the column names to
            use, and ``{name: expression}`` for each derived column.

        Raises:
            TypeError: If an item is neither a string nor an expression.
            ValueError: If an expression has no usable name, or its name
                clashes with an existing column or another expression.
            core_lens.errors.UnknownColumnError: If an expression reads an
                unknown column.

        """
        names: list[str] = []
        derived: dict[str, pl.Expr] = {}
        for c in cols:
            if isinstance(c, str):
                names.append(c)
                continue
            if not isinstance(c, pl.Expr):
                raise TypeError(
                    f"StatsNamespace: expected a column name or a Polars expression, got {c!r}."
                )
            if c.meta.is_column():
                names.append(c.meta.output_name())
                continue
            try:
                name = c.meta.output_name()
            except pl.exceptions.PolarsError:
                name = ""
            if not name or name in self._r.columns or name in derived:
                raise ValueError(
                    f"StatsNamespace: name the expression {c} with .alias('<new name>'); "
                    f"its output name {name!r} is missing or already used."
                )
            derived[name] = c
            names.append(name)

        if not derived:
            return self, names, {}
        result = self._r
        for name, expr in derived.items():
            result = result.derive(name, expr)
        return type(self)(result), names, {n: str(e) for n, e in derived.items()}

    @staticmethod
    def _record_exprs(out: Result, exprs: dict[str, str]) -> Result:
        """Add ``metadata["expressions"]`` to a stats result."""
        out.metadata = {**out.metadata, "expressions": exprs}
        return out

    def _numeric_cols(self) -> list[str]:
        return [c for c, dtype in self._r.schema.items() if dtype.is_numeric()]

    def _year_col(self) -> str | None:
        """Return the year column of this result, or ``None`` if it has none."""
        schema = self._r.schema
        if "year" in schema:
            return "year"
        col = self._r.entity.schema_profile.annual_time_col
        return col if col is not None and col in schema else None

    def _collect(self, *cols: str | None) -> pl.DataFrame:
        """Collect only the named columns, so Parquet reads skip the rest.

        ``None`` entries and names absent from the result are ignored;
        duplicates are kept once, in first-seen order.
        """
        schema = self._r.schema
        keep = [c for c in dict.fromkeys(cols) if c is not None and c in schema]
        return collect_lf(self._r.lazy().select(keep))
