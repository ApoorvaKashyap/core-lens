"""Place discovery and lenient place-name matching.

CoRE Stack static tables carry administrative and hydrological place columns
(``state``, ``district``, ``tehsil``, a basin name such as ``ba_name``, ...).
This module

* lists the places a data root covers (:func:`place_table`), and
* resolves place names as people write them ("nashik", "Nasik", "PUNE ")
  to the exact values stored in the data (:func:`resolve_place_kwargs`),
  reporting how each name was read (:class:`PlaceMatch`).
"""

from __future__ import annotations

import difflib
import functools
import re
from dataclasses import dataclass
from typing import Any, Iterable

import polars as pl

from core_lens.cache import persistent
from core_lens.utils.polars_utils import _so_key, cached_read_schema, parquet_scan_path

# Known column names for each place level, in order of preference.
PLACE_COLUMNS: dict[str, tuple[str, ...]] = {
    "state": ("state", "state_name"),
    "district": ("district", "district_name"),
    "tehsil": ("tehsil", "tehsil_name", "block", "block_name"),
    "village": ("village", "village_name"),
    "basin": ("ba_name", "basin_name", "basin"),
}

# Administrative levels are resolved top-down so a lower level is matched
# only within the higher levels already given (e.g. a district within its
# state).  Basin is independent of the administrative hierarchy.
_RESOLUTION_ORDER: tuple[str, ...] = ("state", "district", "tehsil", "village", "basin")

#: Levels listed by :func:`place_table` when ``levels`` is not given.  Villages
#: are excluded by default because they multiply the number of rows.
DEFAULT_LEVELS: tuple[str, ...] = ("state", "district", "tehsil", "basin")

# Minimum difflib similarity for a spelling-tolerant match to be accepted
# without asking ("Nasik" -> "Nashik" is 0.91; "Raipur" -> "Rajpur" is 0.83).
_FUZZY_ACCEPT = 0.85
# Minimum similarity for a name to be offered as a suggestion in an error.
_FUZZY_SUGGEST = 0.6


class PlaceNotFoundError(ValueError):
    """A place name matched no value (or several values) in the data.

    Attributes:
        column: The place column that was searched.
        given: The name as supplied.
        suggestions: The closest values present in the data, best first.
        within: The higher-level places the search was restricted to.

    """

    def __init__(
        self,
        column: str,
        given: str,
        suggestions: list[str],
        within: dict[str, Any] | None = None,
        ambiguous: bool = False,
    ) -> None:
        """Build the error message from the search details."""
        self.column = column
        self.given = given
        self.suggestions = suggestions
        self.within = within or {}
        scope = (
            " within " + ", ".join(f"{k}={v!r}" for k, v in self.within.items())
            if self.within
            else ""
        )
        if ambiguous:
            msg = (
                f"{column}={given!r} is ambiguous{scope}: it is close to "
                f"{suggestions}. Pass the exact name."
            )
        elif suggestions:
            msg = f"No {column} named {given!r}{scope}. Did you mean {suggestions}?"
        else:
            msg = (
                f"No {column} named {given!r}{scope}, and no similar names. "
                "Use AoI.places(data_root) to list the places in this data."
            )
        super().__init__(msg)


@dataclass(frozen=True)
class PlaceMatch:
    """How one place name was read.

    Attributes:
        column: The place column matched against (e.g. ``"district"``).
        given: The name as supplied.
        matched: The exact value found in the data.
        how: ``"exact"``, ``"case"`` (case, spacing or punctuation differed)
            or ``"fuzzy"`` (spelling differed).

    """

    column: str
    given: str
    matched: str
    how: str


def place_columns(column_names: Iterable[str]) -> dict[str, str]:
    """Map each place level to the column that carries it in a schema.

    Args:
        column_names (Iterable[str]): Column names of a static table.

    Returns:
        dict[str, str]: ``{level: column}`` for each level present, e.g.
        ``{"state": "state", "basin": "ba_name"}``.

    """
    names = set(column_names)
    out: dict[str, str] = {}
    for level, candidates in PLACE_COLUMNS.items():
        for col in candidates:
            if col in names:
                out[level] = col
                break
    return out


@functools.cache
def _hive_schema(path: str, so_key: tuple[tuple[str, Any], ...]) -> Any:
    """Schema of a dataset including its Hive partition columns (cached)."""
    from core_lens.utils.polars_utils import scan_parquet

    return scan_parquet(
        path, hive_partitioning=True, storage_options=dict(so_key) or None
    ).collect_schema()


def basin_partition_filter(
    static_path: str,
    temporal_path: str,
    key_cols: list[str],
    keys: pl.DataFrame | pl.LazyFrame,
    storage_options: dict[str, Any] | None = None,
) -> pl.Expr | None:
    """Return a filter that limits a temporal scan to the basins of ``keys``.

    Temporal datasets are partitioned by basin (``basin_name=...`` or
    ``ba_name=...``), so a filter on that column lets Polars skip every other
    basin's files.  A key filter alone cannot: the keys are spread across the
    row groups of every partition.  The basins come from the static table's
    basin column, read for the given keys only.

    Args:
        static_path (str): Resolved static parquet file or directory.
        temporal_path (str): Resolved annual or sub-annual dataset.
        key_cols (list[str]): Key column(s) of the entity.
        keys (pl.DataFrame | pl.LazyFrame): The wanted keys.
        storage_options (dict[str, Any] | None, optional): Cloud options.

    Returns:
        pl.Expr | None: ``basin_col.is_in(basins)``, or ``None`` when the
        static table has no basin column, the temporal data lacks it, a key
        has no basin, or ``keys`` is empty (no pruning, still correct).

    """
    from core_lens.utils.polars_utils import scan_with_key_filter

    column = place_columns(cached_read_schema(static_path, storage_options)).get(
        "basin"
    )
    if column is None or column not in _hive_schema(
        temporal_path, _so_key(storage_options)
    ):
        return None
    kv = keys.collect(engine="in-memory") if isinstance(keys, pl.LazyFrame) else keys
    if kv.is_empty():
        return None
    basins = (
        scan_with_key_filter(static_path, key_cols, kv, storage_options=storage_options)
        .select(pl.col(column).unique())
        .collect(engine="in-memory")[column]
    )
    if basins.is_empty() or basins.null_count() > 0:
        return None
    return pl.col(column).is_in(basins.implode())


def place_table(
    static_path: str,
    storage_options: dict[str, Any] | None = None,
    levels: Iterable[str] = DEFAULT_LEVELS,
    count_name: str = "n",
) -> pl.DataFrame:
    """Return the distinct place combinations in a static table, with counts.

    Args:
        static_path (str): Resolved static parquet file or directory.
        storage_options (dict[str, Any] | None, optional): Cloud options.
        levels (Iterable[str], optional): Place levels to list.
        count_name (str, optional): Name of the row-count column.

    Returns:
        pl.DataFrame: One row per distinct combination of the place columns
        present, sorted, plus a ``count_name`` column with the number of
        static rows (entities) in that combination.  Columns keep their names
        in the data (e.g. ``ba_name``), so values can be passed straight to
        :class:`~core_lens.aoi.AoI` or ``where()``.

        A list-typed place column (an entity that touches several districts
        stores ``["Barmer", "Jaisalmer"]``) is unpacked, so every value is a
        single name.  Such an entity is counted once under *each* place it
        touches, as ``where()`` returns it for any of them, so the counts can
        sum to more than the number of entities.

    Raises:
        ValueError: If ``levels`` contains an unknown level.

    """
    levels = tuple(levels)
    unknown = [lv for lv in levels if lv not in PLACE_COLUMNS]
    if unknown:
        raise ValueError(
            f"Unknown place level(s) {unknown}. Valid levels: {list(PLACE_COLUMNS)}."
        )
    schema = cached_read_schema(static_path, storage_options)
    colmap = place_columns(schema)
    cols = tuple(colmap[lv] for lv in levels if lv in colmap)
    return _cached_place_table(
        static_path, _so_key(storage_options), cols, count_name
    ).clone()


@functools.cache
@persistent("places", lambda static_path, *_: [("static", static_path)])
def _cached_place_table(
    static_path: str,
    so_key: tuple[tuple[str, Any], ...],
    cols: tuple[str, ...],
    count_name: str,
) -> pl.DataFrame:
    if not cols:
        return pl.DataFrame()
    lf = pl.scan_parquet(
        parquet_scan_path(static_path), storage_options=dict(so_key) or None
    ).select(cols)
    # Unpack list-typed place columns one at a time.  The lists are sets of the
    # places an entity touches, not aligned by position (one state can go with
    # two districts), so each is exploded separately.  An empty list becomes a
    # single null, which keeps the entity in the table.
    schema = lf.collect_schema()
    for col in cols:
        if isinstance(schema[col], pl.List):
            lf = lf.explode(col, empty_as_null=True)
    return (
        lf.group_by(list(cols))
        .agg(pl.len().alias(count_name))
        .sort(list(cols), nulls_last=True)
        .collect(engine="in-memory")
    )


def _normalise(name: str) -> str:
    """Casefold and collapse spaces, underscores, hyphens, dots and commas."""
    return re.sub(r"[\s_\-.,]+", " ", name).strip().casefold()


def match_place(
    column: str,
    given: str,
    candidates: Iterable[str],
    within: dict[str, Any] | None = None,
) -> PlaceMatch:
    """Match one place name against the values present in the data.

    Tries, in order: an exact match; a match ignoring case, spacing and
    punctuation; then a spelling-tolerant match, accepted only when exactly
    one value is at least 85% similar.

    Args:
        column (str): Place column being matched (for messages).
        given (str): Name as supplied.
        candidates (Iterable[str]): Values present in the data.
        within (dict[str, Any] | None, optional): Higher-level places the
            candidates are restricted to (for messages).

    Returns:
        PlaceMatch: How the name was read.

    Raises:
        PlaceNotFoundError: If nothing matches, or the match is ambiguous.

    """
    # Only strings can be names; anything else (null, or a stray list from an
    # unpacked column) is skipped rather than passed to the normaliser.
    values = [c for c in candidates if isinstance(c, str)]
    if given in values:
        return PlaceMatch(column, given, given, "exact")

    by_norm: dict[str, list[str]] = {}
    for v in values:
        by_norm.setdefault(_normalise(v), []).append(v)

    norm_given = _normalise(given)
    same = by_norm.get(norm_given, [])
    if len(same) == 1:
        return PlaceMatch(column, given, same[0], "case")
    if len(same) > 1:
        raise PlaceNotFoundError(column, given, sorted(same), within, ambiguous=True)

    scored = sorted(
        ((difflib.SequenceMatcher(None, norm_given, n).ratio(), n) for n in by_norm),
        reverse=True,
    )
    strong = [n for score, n in scored if score >= _FUZZY_ACCEPT]
    if len(strong) == 1 and len(by_norm[strong[0]]) == 1:
        return PlaceMatch(column, given, by_norm[strong[0]][0], "fuzzy")

    suggestions = [
        v for score, n in scored[:5] if score >= _FUZZY_SUGGEST for v in by_norm[n]
    ]
    raise PlaceNotFoundError(
        column, given, suggestions, within, ambiguous=len(strong) > 1
    )


def resolve_place_kwargs(
    kwargs: dict[str, Any],
    table: pl.DataFrame,
    colmap: dict[str, str],
) -> tuple[dict[str, Any], list[PlaceMatch]]:
    """Resolve the place values in ``kwargs`` to exact values in the data.

    Place columns are resolved top-down (state, district, tehsil, village,
    then basin), each within the places already resolved, so a district is
    looked up only in the given state.  Non-place kwargs pass through
    unchanged.  List values are resolved element by element.

    Args:
        kwargs (dict[str, Any]): Boundary filters, keyed by column name.
        table (pl.DataFrame): Distinct place combinations (from
            :func:`place_table` with the levels in ``kwargs``).
        colmap (dict[str, str]): ``{level: column}`` from :func:`place_columns`.

    Returns:
        tuple[dict[str, Any], list[PlaceMatch]]: The resolved kwargs and one
        :class:`PlaceMatch` per place value.

    Raises:
        PlaceNotFoundError: If a place value cannot be matched.

    """
    resolved = dict(kwargs)
    matches: list[PlaceMatch] = []
    subset = table
    within: dict[str, Any] = {}

    for level in _RESOLUTION_ORDER:
        col = colmap.get(level)
        if col is None or col not in kwargs or col not in table.columns:
            continue
        given = kwargs[col]
        givens = list(given) if isinstance(given, (list, tuple)) else [given]
        if not all(isinstance(g, str) for g in givens):
            continue
        candidates = subset[col].drop_nulls().unique().to_list()
        level_matches = [match_place(col, g, candidates, within) for g in givens]
        matches.extend(level_matches)
        values = [m.matched for m in level_matches]
        resolved[col] = values if isinstance(given, (list, tuple)) else values[0]
        if level != "basin":
            subset = subset.filter(pl.col(col).is_in(values))
            within[col] = resolved[col]

    return resolved, matches
