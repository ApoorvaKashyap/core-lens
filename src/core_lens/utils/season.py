"""Season-to-date-range resolution for time filtering and temporal column derivation."""

from __future__ import annotations

import datetime
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class SeasonConfig:
    """Date-range definitions for the three Indian crop seasons.

    Each season is a ``(MM-DD, MM-DD)`` inclusive range.  Seasons that cross
    the calendar year-end (e.g. rabi: Nov → Mar) are handled by comparing
    the month-day portion of a date against each range, rolling over where
    necessary.

    The library ships with agronomic defaults for the Indo-Gangetic plain:
    ``kharif=("07-01", "10-31")``, ``rabi=("11-01", "03-31")``,
    ``zaid=("04-01", "06-30")``.  Override at AoI construction time to match a
    different agro-climatic zone.  The windows below are an *illustrative
    override*, not the defaults; take the actual windows for your region from
    local crop calendars::

        aoi = AoI("data/", district="Dharwad", seasons=SeasonConfig(
            kharif=("06-01", "10-15"),
            rabi=("10-16", "02-28"),
            zaid=("03-01", "05-31"),
        ))

    Attributes:
        kharif: Kharif (monsoon) season range as ``(start_MM-DD, end_MM-DD)``.
        rabi: Rabi (winter) season range.
        zaid: Zaid (summer) season range.

    """

    kharif: tuple[str, str] = ("07-01", "10-31")
    rabi: tuple[str, str] = ("11-01", "03-31")
    zaid: tuple[str, str] = ("04-01", "06-30")

    def __post_init__(self) -> None:
        """Initialize after dataclass creation.

        Validates that all configured seasons have valid MM-DD ranges.

        Raises:
            ValueError: If a season date format is invalid.
        """
        for attr in ("kharif", "rabi", "zaid"):
            start, end = getattr(self, attr)
            try:
                # Use a leap year (2000) to allow "02-29"
                datetime.datetime.strptime(f"2000-{start}", "%Y-%m-%d")
                datetime.datetime.strptime(f"2000-{end}", "%Y-%m-%d")
            except ValueError as e:
                raise ValueError(
                    f"SeasonConfig: Invalid date format for {attr}=('{start}', '{end}'). "
                    f"Expected valid 'MM-DD' strings. Original error: {e}"
                ) from e

    def season_for(self, d: datetime.date) -> str:
        """Return the season name for a given date.

        Args:
            d (date): The date to classify.

        Returns:
            str: ``"kharif"``, ``"rabi"``, or ``"zaid"``.

        """
        md = f"{d.month:02d}-{d.day:02d}"
        for name in ("kharif", "rabi", "zaid"):
            start, end = getattr(self, name)
            if _md_in_range(md, start, end):
                return name
        # A date that falls in no season (can happen if ranges have gaps) is
        # assigned to the nearest season.  In practice the defaults cover the
        # whole year, so this branch should never fire with library defaults.
        raise ValueError(
            f"Date {d} does not fall within any configured season. "
            "Ensure the three SeasonConfig ranges together cover the full year."
        )


def _md_in_range(md: str, start: str, end: str) -> bool:
    """Return True if a MM-DD string falls within [start, end], handling year rollover."""
    if start <= end:
        return start <= md <= end
    # Year-crossing range (e.g. rabi: 11-01 to 03-31)
    return md >= start or md <= end


# Singleton for the default SeasonConfig — constructed once per process.
# SeasonConfig.__post_init__ runs 6× datetime.strptime calls for validation;
# sharing the default instance eliminates that cost for every AoI() call
# that does not supply a custom season config.
_DEFAULT_SEASON_CONFIG: SeasonConfig | None = None


def _default_season_config() -> SeasonConfig:
    """Return the shared default :class:`SeasonConfig` instance.

    Constructed once per process and reused thereafter.  Callers that need
    a custom config should construct their own :class:`SeasonConfig` and
    pass it to :class:`AoI`.

    Returns:
        SeasonConfig: The shared default instance.

    """
    global _DEFAULT_SEASON_CONFIG
    if _DEFAULT_SEASON_CONFIG is None:
        _DEFAULT_SEASON_CONFIG = SeasonConfig()
    return _DEFAULT_SEASON_CONFIG


def resolve_time_filter(
    time_filter: dict[str, str | int | tuple[int, int] | None],
    time_col: str,
    season_config: SeasonConfig,
) -> pl.Expr:
    """Convert a ``View.time_filter`` dict to a Polars filter expression.

    Two modes are supported, matching the dict shapes produced by
    :meth:`~core_lens.base.view.View.between`:

    **Date range mode** — ``{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}``.
    Translated directly to a ``between`` predicate on ``time_col``.

    **Season mode** — ``{"season": name, "year": int | (int, int)}``.
    The season name is resolved to a ``(MM-DD, MM-DD)`` range from
    ``season_config``.  Year-crossing seasons (e.g. rabi: Nov–Mar) produce an
    ``OR`` expression.  When ``year`` is absent, all years are matched.  When
    ``year`` is a single integer, only that year (or the transition year for
    year-crossing seasons) is matched.

    Args:
        time_filter (dict[str, str | int | tuple[int, int] | None]): The dictionary
            stored on :attr:`~core_lens.base.view.View.time_filter`.
        time_col (str): Name of the time column in the Parquet file.
        season_config (SeasonConfig): The :class:`SeasonConfig` in effect.

    Returns:
        pl.Expr: A Polars expression that can be passed to ``.filter()``.

    Raises:
        ValueError: If ``time_filter`` has an unrecognised structure.

    """
    if "start" in time_filter and "end" in time_filter:
        start = time_filter["start"]
        end = time_filter["end"]
        assert isinstance(start, str)
        assert isinstance(end, str)
        # _is_year_col is injected by _materialise when the parquet schema is
        # available.  When absent (e.g. direct test calls) pass None so that
        # _date_range_expr uses its runtime when/then fallback.
        _raw = time_filter.get("_is_year_col")
        is_year_col: bool | None = bool(_raw) if _raw is not None else None
        return _date_range_expr(time_col, start, end, is_year_col=is_year_col)

    if "season" in time_filter:
        season_name = time_filter["season"]
        assert isinstance(season_name, str)
        if season_name == "current":
            season_name = season_config.season_for(datetime.date.today())
        year = time_filter.get("year")
        assert year is None or isinstance(year, int) or isinstance(year, tuple)
        return _season_expr(time_col, season_name, year, season_config)

    raise ValueError(
        f"Unrecognised time_filter structure: {time_filter!r}. "
        "Expected {'start': ..., 'end': ...} or {'season': ..., 'year': ...}."
    )


def _date_range_expr(
    time_col: str,
    start: str,
    end: str,
    is_year_col: bool | None = None,
) -> pl.Expr:
    """Return a Polars expression for an inclusive ISO-8601 date range.

    When ``is_year_col`` is known (``True`` / ``False``) branches at *build
    time* — no runtime copies of the column.  When ``None`` (caller has no
    schema info) falls back to a ``when/then`` that handles both integer-year
    and Date columns at runtime.

    Args:
        time_col (str): Name of the time column.
        start (str): ISO-8601 start date string (``"YYYY-MM-DD"``).
        end (str): ISO-8601 end date string (``"YYYY-MM-DD"``).
        is_year_col (bool | None, optional): ``True`` means integer calendar-year column;
            ``False`` means ``pl.Date`` column; ``None`` means unknown, use runtime
            detection. Defaults to ``None``.

    Returns:
        pl.Expr: A Polars expression.

    """
    start_date = datetime.date.fromisoformat(start)
    end_date = datetime.date.fromisoformat(end)
    col = pl.col(time_col)

    if is_year_col is True:
        # Integer year column — compare year integers directly, no string cast.
        return col.is_between(start_date.year, end_date.year)

    if is_year_col is False:
        # Date column — compare against date literals directly.
        return col.is_between(pl.lit(start_date), pl.lit(end_date))

    # is_year_col is None — dtype unknown (e.g. direct test call without schema).
    # Use a runtime when/then that handles both representations.
    s_col = col.cast(pl.String)
    is_year_like = s_col.str.len_bytes() == 4
    return (
        pl.when(is_year_like)
        .then(
            col.cast(pl.Int32, strict=False).is_between(start_date.year, end_date.year)
        )
        .otherwise(col.is_between(pl.lit(start_date), pl.lit(end_date)))
    )


def _season_expr(
    time_col: str,
    season_name: str,
    year: int | tuple[int, int] | None,
    season_config: SeasonConfig,
) -> pl.Expr:
    """Build a Polars expression for a season (and optional year range).

    For non-year-crossing seasons the expression is a single ``between`` call.
    For year-crossing seasons (e.g. rabi: Nov–Mar) the expression uses an
    ``OR`` of two half-range predicates so that rows from both calendar years
    are included.

    Args:
        time_col (str): Name of the time column.
        season_name (str): One of ``"kharif"``, ``"rabi"``, ``"zaid"``.
        year (int | tuple[int, int] | None): Single year, ``(from_year, to_year)``
            inclusive tuple, or ``None`` to match all years.
        season_config (SeasonConfig): The :class:`SeasonConfig` in effect.

    Returns:
        pl.Expr: A Polars expression.

    """
    start_md, end_md = getattr(season_config, season_name)
    year_crossing = start_md > end_md

    year_from, year_to = _year_bounds(year)

    col = pl.col(time_col)

    if not year_crossing:
        # Simple case: season stays within a single calendar year.
        # Build concrete date literals for the year range.
        start_date = datetime.date(year_from, *_parse_md(start_md))
        end_date = datetime.date(year_to, *_parse_md(end_md))
        return col.is_between(pl.lit(start_date), pl.lit(end_date))

    # Year-crossing season: split into two halves.
    # For rabi (11-01 → 03-31) in years [y_from, y_to]:
    #   - Nov–Dec of year in [y_from, y_to]
    #   - Jan–Mar of year in [y_from+1, y_to+1]
    start_m, start_d = _parse_md(start_md)
    end_m, end_d = _parse_md(end_md)

    late_start = datetime.date(year_from, start_m, start_d)
    late_end = datetime.date(year_to, 12, 31)

    early_start = datetime.date(year_from + 1, 1, 1)
    early_end = datetime.date(year_to + 1, end_m, end_d)

    return col.is_between(pl.lit(late_start), pl.lit(late_end)) | col.is_between(
        pl.lit(early_start), pl.lit(early_end)
    )


def _parse_md(md: str) -> tuple[int, int]:
    """Parse a month-day string into integer month and day.

    Args:
        md (str): A month-day string in ``"MM-DD"`` format.

    Returns:
        tuple[int, int]: A tuple containing ``(month, day)`` as integers.

    """
    month, day = md.split("-")
    return int(month), int(day)


def _year_bounds(year: int | tuple[int, int] | None) -> tuple[int, int]:
    """Resolve a year input into a lower and upper bound tuple.

    When ``year`` is ``None``, a wide range covering past and future data is used.

    Args:
        year (int | tuple[int, int] | None): A single year, an inclusive
            tuple of years, or ``None``.

    Returns:
        tuple[int, int]: A tuple containing ``(from_year, to_year)``.

    """
    # When year is None use a wide range covering past and future data.
    if year is None:
        return 1900, 2100
    if isinstance(year, int):
        return year, year
    return year[0], year[1]


def add_temporal_columns(
    df: pl.DataFrame | pl.LazyFrame,
    time_col: str,
    season_config: SeasonConfig,
) -> pl.DataFrame | pl.LazyFrame:
    """Return *df* with temporal grouping columns appended.

    Adds the five columns that :meth:`~core_lens.base.result.Result.aggregate`
    accepts as ``by`` values.  Called by the materialisation layer
    (:meth:`~core_lens.base.view.View._materialise`) immediately after collect
    for every sub_annual :class:`~core_lens.base.result.Result`.

    Columns added (if not already present):

    * ``year``        — integer calendar year of the date.
    * ``month``       — integer month (1–12).
    * ``year_month``  — string ``"YYYY-MM"`` (zero-padded).
    * ``season``      — season name string (``"kharif"`` | ``"rabi"`` | ``"zaid"``).
    * ``season_year`` — string ``"{season}_{year}"`` (e.g. ``"kharif_2022"``).

    If a column with one of those names already exists on *df* it is left
    untouched — this prevents overwriting data the entity itself may supply.

    Args:
        df (pl.DataFrame | pl.LazyFrame): The collected sub_annual DataFrame.
        time_col (str): Name of the date/datetime column to derive from.
        season_config (SeasonConfig): The :class:`SeasonConfig` in effect,
            used to map each date to its season name.

    Returns:
        pl.DataFrame | pl.LazyFrame: A new DataFrame with the temporal grouping columns appended.

    """
    existing = set(
        df.columns if isinstance(df, pl.DataFrame) else df.collect_schema().names()
    )

    # --- year / month / year_month -----------------------------------------
    date_col = pl.col(time_col)

    exprs: list[pl.Expr] = []
    if "year" not in existing:
        exprs.append(date_col.dt.year().cast(pl.Int32).alias("year"))
    if "month" not in existing:
        exprs.append(date_col.dt.month().cast(pl.Int32).alias("month"))
    if "year_month" not in existing:
        exprs.append(
            (
                date_col.dt.year().cast(pl.String)
                + pl.lit("-")
                + date_col.dt.month().cast(pl.String).str.pad_start(2, "0")
            ).alias("year_month")
        )

    if exprs:
        df = df.with_columns(exprs)

    # --- season / season_year -----------------------------------------------
    # Vectorized via Polars when/then on MM-DD string — no Python loop,
    # no .to_list(), no Python date objects per row.
    #
    # Guard each column independently: the outer `or` was incorrect — it caused
    # `season_year` to be added even when it was already present in the Parquet
    # data whenever `season` was absent (and vice-versa), producing a
    # DuplicateError from Polars.  Use `and` (both absent) for the shared
    # expression build, then guard each with_columns call individually.
    need_season = "season" not in existing
    need_season_year = "season_year" not in existing

    if need_season or need_season_year:
        date_col = pl.col(time_col)
        md = (
            date_col.dt.month().cast(pl.String).str.pad_start(2, "0")
            + pl.lit("-")
            + date_col.dt.day().cast(pl.String).str.pad_start(2, "0")
        )
        k_start, k_end = season_config.kharif
        r_start, r_end = season_config.rabi
        z_start, z_end = season_config.zaid

        def _md_between(expr: pl.Expr, start: str, end: str) -> pl.Expr:
            """Evaluate if a month-day string expression falls within a range.

            Args:
                expr (pl.Expr): The month-day string expression to evaluate.
                start (str): The start month-day string in ``"MM-DD"`` format.
                end (str): The end month-day string in ``"MM-DD"`` format.

            Returns:
                pl.Expr: A Polars boolean expression handling year rollover.

            """
            if start <= end:
                # is_between with bare strings → column-name lookup; use pl.lit().
                return expr.is_between(pl.lit(start), pl.lit(end))
            # Year-crossing: e.g. rabi 11-01 → 03-31
            return (expr >= pl.lit(start)) | (expr <= pl.lit(end))

        season_expr = (
            pl.when(_md_between(md, k_start, k_end))
            .then(pl.lit("kharif"))
            .when(_md_between(md, r_start, r_end))
            .then(pl.lit("rabi"))
            .otherwise(pl.lit("zaid"))
            .alias("season")
        )

        if need_season:
            df = df.with_columns(season_expr)

        if need_season_year:
            # At this point col("season") is always available:
            # - either it was already in the Parquet data (need_season=False), or
            # - we just added it in the block above (need_season=True).
            # Guard only `year`: derive inline from time_col when absent.
            year_for_sy = (
                pl.col(time_col).dt.year().cast(pl.String)
                if "year" not in existing
                else pl.col("year").cast(pl.String)
            )
            df = df.with_columns(
                (pl.col("season") + pl.lit("_") + year_for_sy).alias("season_year")
            )

    return df
