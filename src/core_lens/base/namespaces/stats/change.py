"""Change between years or periods: ``result.stats.change``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from core_lens.base.namespaces.stats._common import _StatsBase, _coerce_method
from core_lens.base.namespaces.stats.enums import (
    ChangeMethod,
)
from core_lens.utils.polars_utils import collect_lf

if TYPE_CHECKING:
    from core_lens.base.result import Result


def _period_bounds(period: int | tuple[int, int], name: str) -> tuple[int, int]:
    """Return ``(start, end)`` for a single year or an inclusive year tuple.

    Raises:
        ValueError: If ``period`` is not an int or a ``(start, end)`` tuple of
            ints with ``start <= end``.
    """
    if isinstance(period, int) and not isinstance(period, bool):
        return period, period
    if (
        isinstance(period, tuple)
        and len(period) == 2
        and all(isinstance(y, int) and not isinstance(y, bool) for y in period)
        and period[0] <= period[1]
    ):
        return period
    raise ValueError(
        f"StatsNamespace.change: {name} must be a year or an inclusive (start, end) "
        f"tuple of years with start <= end, got {period!r}."
    )


def _period_label(bounds: tuple[int, int]) -> str:
    """Return ``"2015-2020"`` for a range, or ``"2021"`` for a single year."""
    start, end = bounds
    return str(start) if start == end else f"{start}-{end}"


class ChangeMixin(_StatsBase):
    """Absolute, percentage and trend change."""

    def change(
        self,
        column: str | pl.Expr,
        from_period: int | tuple[int, int],
        to_period: int | tuple[int, int],
        method: ChangeMethod = ChangeMethod.ABSOLUTE,
    ) -> Result:
        """Change between two years or two multi-year periods per entity.

        *Absolute* (the default) and *percentage* compare the value in
        ``from_period`` with the value in ``to_period``.  Each period is a single
        year or an inclusive ``(start, end)`` tuple of years; for a tuple the
        entity's mean over the years in it is used, e.g. "2023 against its
        2015–2020 baseline"::

            res.stats.change("ndvi", from_period=(2015, 2020), to_period=2023)

        *Trend* fits a linear regression over every year in
        ``[from_period, to_period]`` inclusive and takes single years only.

        Values are first averaged to one row per entity per year (and per
        ``season`` for *absolute* / *percentage*, when that column is present).
        On annual data with one row per entity-year this is a no-op; on
        sub-annual data it compares yearly (or seasonal-yearly) means instead
        of pairing every observation in one year with every observation in the
        other.  ``metadata["aggregated_to_year"]`` is ``True`` when any
        averaging took place.

        Args:
            column (str | pl.Expr): Value column, or a named Polars expression, to compute
                change for.
            from_period (int | tuple[int, int]): Start year, or inclusive
                ``(start, end)`` baseline period (absolute / percentage only).
            to_period (int | tuple[int, int]): End year, or inclusive
                ``(start, end)`` comparison period (absolute / percentage only).
            method (ChangeMethod, optional): A :class:`~core_lens.base.namespaces.stats.ChangeMethod`
                enum value. Defaults to ``ChangeMethod.ABSOLUTE``.

        Returns:
            Result: For *absolute* / *percentage* with single years: data has
            ``key_col [| season] | year_from | year_to | value_from | value_to | change | pct_change``.
            When either period is a tuple, ``year_from`` / ``year_to`` are
            replaced by ``period_from`` / ``period_to`` (strings such as
            ``"2015-2020"``) and ``n_from`` / ``n_to`` (years with data in each
            period) are added after the values.  Only entities with data in both
            periods are kept.
            For *trend*: ``key_col | year_from | year_to | slope | r_squared | direction``
            (entities with fewer than 2 non-null years are skipped).

        Raises:
            ValueError: If ``method`` is not recognised, the year column is
                absent, a period is malformed, or *trend* is given a tuple.

        Under the hood:
            - Absolute and Percentage methods use native Polars expressions.
            - Trend fits an ordinary least-squares line per entity in one Polars
              ``group_by`` (slope = cov(year, value) / var(year)); it matches
              ``scipy.stats.linregress``.

        """
        ns, (column,), exprs = self._with_exprs([column])
        if exprs:
            return self._record_exprs(
                ns.change(column, from_period, to_period, method=method), exprs
            )
        self._check_columns([column], "change")
        method = _coerce_method(method, ChangeMethod)
        if not isinstance(method, ChangeMethod):
            raise ValueError(
                f"StatsNamespace.change: method must be a ChangeMethod. Valid options: {[e.name for e in ChangeMethod]}."
            )

        from_bounds = _period_bounds(from_period, "from_period")
        to_bounds = _period_bounds(to_period, "to_period")
        is_multi_year = not (
            isinstance(from_period, int) and isinstance(to_period, int)
        )
        if method is ChangeMethod.TREND and is_multi_year:
            raise ValueError(
                "StatsNamespace.change: method=TREND takes single years; pass "
                "from_period=<first year> and to_period=<last year>."
            )

        key = self._r.key_cols[0]
        year_col = self._year_col()
        if year_col is None:
            raise ValueError(
                "StatsNamespace.change: Requires an integer 'year' column, available on annual "
                "and sub-annual results but not on static results."
            )

        is_point_change = method in (ChangeMethod.ABSOLUTE, ChangeMethod.PERCENTAGE)
        join_keys = [key]
        if is_point_change and "season" in self._r.schema:
            join_keys.append("season")

        lo = min(from_bounds[0], to_bounds[0])
        hi = max(from_bounds[1], to_bounds[1])
        df = collect_lf(
            self._r.lazy()
            .select(list(dict.fromkeys([*join_keys, year_col, column])))
            .filter(pl.col(year_col).is_between(lo, hi))
        )

        # Collapse to one row per entity(-season)-year so sub-annual data does
        # not produce a many-to-many join (abs/pct) or over-weight dense years
        # (trend).  A no-op on annual data with unique entity-years.
        group_cols = join_keys + [year_col]
        n_before = df.height
        df = df.group_by(group_cols, maintain_order=True).agg(pl.col(column).mean())
        aggregated_to_year = df.height < n_before

        if is_point_change:

            def _period_values(bounds: tuple[int, int], side: str) -> pl.DataFrame:
                return (
                    df.filter(pl.col(year_col).is_between(*bounds))
                    .group_by(join_keys, maintain_order=True)
                    .agg(
                        pl.col(column).mean().alias(f"value_{side}"),
                        pl.col(column).count().alias(f"n_{side}"),
                    )
                )

            joined = (
                _period_values(from_bounds, "from")
                .join(
                    _period_values(to_bounds, "to"),
                    on=join_keys,
                    how="inner",
                    maintain_order="left",
                )
                .with_columns(
                    (pl.col("value_to") - pl.col("value_from")).alias("change"),
                    (
                        (pl.col("value_to") - pl.col("value_from"))
                        / pl.col("value_from")
                        * 100
                    ).alias("pct_change"),
                )
            )

            if is_multi_year:
                joined = joined.with_columns(
                    pl.lit(_period_label(from_bounds)).alias("period_from"),
                    pl.lit(_period_label(to_bounds)).alias("period_to"),
                )
                label_cols = ["period_from", "period_to"]
                value_cols = ["value_from", "value_to", "n_from", "n_to"]
            else:
                joined = joined.with_columns(
                    pl.lit(from_period).alias("year_from").cast(pl.Int32),
                    pl.lit(to_period).alias("year_to").cast(pl.Int32),
                )
                label_cols = ["year_from", "year_to"]
                value_cols = ["value_from", "value_to"]

            data = joined.select(
                join_keys + label_cols + value_cols + ["change", "pct_change"]
            )

        else:  # trend
            period_df = df.filter(
                pl.col(year_col).is_between(from_bounds[0], to_bounds[1])
            )
            # Least-squares slope = cov(x, y) / var(x) per entity, in one
            # group_by; r_squared is NaN when y is constant, as in linregress.
            x = pl.col(year_col).cast(pl.Float64)
            y = pl.col(column).cast(pl.Float64)
            data = (
                period_df.drop_nulls(column)
                .group_by(key)
                .agg(
                    pl.len().alias("_n"),
                    (pl.cov(x, y) / x.var()).alias("slope"),
                    pl.corr(x, y).alias("_r"),
                )
                .filter(pl.col("_n") >= 2)
                .sort(key)
                .select(
                    key,
                    pl.lit(from_bounds[0], dtype=pl.Int64).alias("year_from"),
                    pl.lit(to_bounds[1], dtype=pl.Int64).alias("year_to"),
                    "slope",
                    (pl.col("_r") ** 2).fill_null(float("nan")).alias("r_squared"),
                    pl.when(pl.col("slope") > 0)
                    .then(pl.lit("increasing"))
                    .when(pl.col("slope") < 0)
                    .then(pl.lit("decreasing"))
                    .otherwise(pl.lit("stable"))
                    .alias("direction"),
                )
            )

        metadata: dict[str, Any] = {
            "method": method.value if method is not None else None,
            "column": column,
            "from_period": from_period,
            "to_period": to_period,
            "aggregated_to_year": aggregated_to_year,
        }
        return self._r._replace(data=data, has_geometry=False, metadata=metadata)
