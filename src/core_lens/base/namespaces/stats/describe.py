"""Descriptive statistics: ``result.stats.describe``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, cast

import polars as pl

from core_lens.base.namespaces.stats._common import _StatsBase

if TYPE_CHECKING:
    from core_lens.base.result import Result


class DescribeMixin(_StatsBase):
    """Per-column and per-entity summaries."""

    def describe(
        self,
        columns: Sequence[str | pl.Expr] | None = None,
        by: str = "column",
    ) -> Result:
        r"""Per-column or per-entity descriptive statistics.

        Uses polars' in-built methods for mean, std, min, max, quantiles etc.

        Args:
            columns (Sequence[str | pl.Expr] | None, optional): Numeric columns to describe,
                or named Polars expressions (``(pl.col("a") / pl.col("b")).alias("ratio")``).
                Defaults to all numeric cols.
            by (str, optional): ``"column"`` (one row per column, design default) or
                ``"entity"`` (one row per entity with mean/std per column).

        Returns:
            Result: New :class:`~core_lens.base.result.Result` with descriptive stats.

        Raises:
            ValueError: If ``by`` is not ``\"column\"`` or ``\"entity\"``.

        """
        names: list[str] | None = None
        if columns is not None:
            ns, names, derived = self._with_exprs(columns)
            if derived:
                return self._record_exprs(ns.describe(names, by=by), derived)
        self._check_columns(names or [], "describe")
        cols = names if names is not None else self._numeric_cols()
        df = self._collect(*self._r.key_cols[:1], *cols)
        if by == "column":
            rows = []
            for col in cols:
                s = df[col].drop_nulls()
                n = len(s)
                rows.append(
                    {
                        "column": col,
                        "count": n,
                        "mean": float(cast(float, s.mean())) if n > 0 else None,
                        "std": float(cast(float, s.std())) if n > 1 else None,
                        "min": float(cast(float, s.min())) if n > 0 else None,
                        "p25": float(cast(float, s.quantile(0.25))) if n > 0 else None,
                        "median": float(cast(float, s.median())) if n > 0 else None,
                        "p75": float(cast(float, s.quantile(0.75))) if n > 0 else None,
                        "max": float(cast(float, s.max())) if n > 0 else None,
                    }
                )
            data = pl.DataFrame(rows)

        elif by == "entity":
            key = self._r.key_cols[0]
            exprs = []
            for col in cols:
                exprs.append(pl.col(col).mean().alias(f"{col}_mean"))
                exprs.append(pl.col(col).std().alias(f"{col}_std"))
            data = df.group_by(key).agg(exprs).sort(key)

        else:
            raise ValueError(
                f"StatsNamespace.describe: Unknown by={by!r}. Valid options: 'column', 'entity'."
            )

        return self._r._replace(data=data, has_geometry=False, metadata={})
