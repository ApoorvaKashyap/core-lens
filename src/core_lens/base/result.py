"""Concrete, immutable result of a materialised View."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
import shapely

from core_lens.base.namespaces.plot import PlotNamespace
from core_lens.base.namespaces.stats import StatsNamespace
from core_lens.errors import check_columns, expr_columns
from core_lens.schema.profile import Resolution
from core_lens.utils.polars_utils import (
    cached_read_schema,
    collect_lf,
    parquet_scan_path,
)

if TYPE_CHECKING:
    import geopandas as gpd
    from core_lens.base.entity import BaseEntity

_SUB_ANNUAL_ONLY_BY = {"month", "year_month", "season", "season_year"}
_ANNUAL_OR_SUB_ANNUAL_BY = {"year"}
_ALL_BY = "all"
_ALL_YEAR_BY = "all_year"
_PROVENANCE_KEYS = ("season_windows", "season_windows_default")
_VALID_BY = (
    {None, _ALL_BY, _ALL_YEAR_BY} | _SUB_ANNUAL_ONLY_BY | _ANNUAL_OR_SUB_ANNUAL_BY
)


def _output_name(expr: pl.Expr) -> str | None:
    """Return the column name ``expr`` produces, or ``None`` if it has none."""
    meta = getattr(expr, "meta", None)
    return None if meta is None else meta.output_name()


class _Schema(pl.Schema):
    """A ``pl.Schema`` that also returns itself when called.

    Lets :attr:`Result.schema` be read as a property (the ``pl.DataFrame``
    spelling) or called as a method (``result.schema()``), so either form of
    generated code works.
    """

    def __call__(self) -> "_Schema":
        return self


class Result:
    """Concrete, immutable result of a materialised :class:`~core_lens.base.view.View`.

    ``Result`` is the shared output type for every entity and every
    materialisation path.  It wraps a ``pl.LazyFrame``, carries enough
    context to know how to re-attach geometry, and exposes compute methods
    that always return a fresh ``Result``, keeping the chain composable::

        result = aoi.mws.where(tehsil="Pangi").annual.between("2010-01-01", "2023-12-31")
        mean_ndvi = result.aggregate(pl.mean("ndvi"), by="all_year")
        mean_ndvi.plot.timeseries(x="year", y="ndvi")

    Attributes:
        data: The underlying ``pl.LazyFrame``. Use :meth:`df` to materialise it
            into a ``pl.DataFrame``. All compute methods produce a new
            ``Result`` whose ``data`` is the transformed frame.
        metadata: Free-form dict populated by stats methods to carry
            method parameters (e.g. ``{"method": "pearson", "p_value": 0.003}``).
            Empty on freshly materialised results.
        resolution: A :class:`~core_lens.schema.profile.Resolution` member
            (``STATIC``, ``ANNUAL``, or ``SUB_ANNUAL``).  Used to validate
            which ``aggregate`` groupings are legal.
        has_geometry: ``True`` only for ``resolution="static"`` results and
            results on which :meth:`with_geometry` has been called.  When
            ``True``, :meth:`gdf` is available.
        columns: Column names present in :attr:`data` at construction time.
            Snapshots the schema so callers can introspect without touching
            the frame.
        key_cols: The entity's key column(s) as carried from
            :class:`~core_lens.base.entity.BaseEntity`.
        entity_name: Human-readable entity identifier (e.g. ``"mws"``).
        entity: Reference to the parent entity, retained so
            :meth:`with_geometry` can locate the static file without
            requiring callers to pass it again.

    """

    def __init__(
        self,
        data: pl.DataFrame | pl.LazyFrame,
        resolution: Resolution,
        has_geometry: bool,
        key_cols: list[str],
        entity_name: str,
        entity: "BaseEntity",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Initialize Result.

        Args:
            data: The underlying dataframe or lazyframe.
            resolution: The spatial and temporal resolution of the data.
            has_geometry: True if the geometry column is populated.
            key_cols: Primary key columns linking back to the entity.
            entity_name: Registered name of the parent entity.
            entity: The BaseEntity object that produced this result.
            metadata: Additional metadata dictionary to store.
        """
        self.data = data.lazy() if isinstance(data, pl.DataFrame) else data
        self.resolution = resolution
        self.has_geometry = has_geometry
        # A lazy frame's schema can cost a Parquet footer read, so it is looked
        # up on first use and kept; a DataFrame already has it.
        self._schema_cache: pl.Schema | None = (
            data.schema if isinstance(data, pl.DataFrame) else None
        )
        self.key_cols = key_cols
        self.entity_name = entity_name
        self.entity = entity
        self.metadata: dict[str, Any] = metadata if metadata is not None else {}
        # Warning to give, once, if this result's data turns out to be empty.
        self._empty_note: str | None = None

    def df(self) -> pl.DataFrame:
        """Return the underlying ``pl.DataFrame``.

        Returns:
            pl.DataFrame: The materialised data frame.

        """
        out = collect_lf(self.data)
        if self._empty_note is not None:
            note, self._empty_note = self._empty_note, None
            if out.is_empty():
                warnings.warn(note, UserWarning, stacklevel=2)
        return out

    def collect(self) -> pl.DataFrame:
        """Return the underlying ``pl.DataFrame`` (alias of :meth:`df`).

        Provided so code written for Polars ``LazyFrame`` works unchanged.

        Returns:
            pl.DataFrame: The materialised data frame.

        """
        return self.df()

    @property
    def schema(self) -> pl.Schema:
        """Column names and Polars dtypes of :attr:`data`, without collecting it.

        A property, as on ``pl.DataFrame``.  Calling it, ``result.schema()``,
        also works and returns the same schema, as with
        ``pl.LazyFrame.collect_schema()``.

        Returns:
            pl.Schema: Ordered mapping of column name to dtype.

        """
        return _Schema(self._lazy_schema())

    def _lazy_schema(self) -> pl.Schema:
        """Return the schema of :attr:`data`, computed once per result."""
        if self._schema_cache is None:
            self._schema_cache = self.data.collect_schema()
        return self._schema_cache

    @property
    def columns(self) -> list[str]:
        """Column names of :attr:`data`, without collecting it."""
        return list(self._lazy_schema().names())

    @classmethod
    def from_frame(
        cls,
        data: pl.DataFrame | pl.LazyFrame,
        like: "Result",
        *,
        key_cols: list[str] | None = None,
        resolution: Resolution | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "Result":
        """Wrap a Polars frame as a ``Result`` that behaves like ``like``.

        Use it to bring a frame computed outside core-lens back into the
        ``Result`` API (``stats``, ``plot``, ``with_static``, ...)::

            subset = Result.from_frame(res.df().filter(pl.col("ndvi") > 0.4), like=res)
            subset.stats.describe(["ndvi"])

        Args:
            data (pl.DataFrame | pl.LazyFrame): The frame to wrap.
            like (Result): Result whose entity, key columns and resolution
                are reused.
            key_cols (list[str] | None, optional): Override ``like.key_cols``.
            resolution (Resolution | None, optional): Override ``like.resolution``.
            metadata (dict[str, Any] | None, optional): Metadata for the new
                result. Defaults to empty.

        Returns:
            Result: A new :class:`Result`.  ``has_geometry`` is ``True`` only
            if ``like`` had geometry and ``data`` has the geometry column.

        Raises:
            core_lens.errors.UnknownColumnError: If a key column is missing
                from ``data``.

        """

        keys = list(like.key_cols if key_cols is None else key_cols)
        cols = data.collect_schema().names()
        check_columns(keys, cols, "Result.from_frame", where="the frame")
        return cls(
            data=data,
            resolution=like.resolution if resolution is None else resolution,
            has_geometry=like.has_geometry and like.entity.geometry_col in cols,
            key_cols=keys,
            entity_name=like.entity_name,
            entity=like.entity,
            metadata=metadata,
        )

    def materialise(self) -> "Result":
        """Evaluate the lazy computation graph and cache it in memory.

        Returns:
            Result: A new Result with the data cached as an in-memory LazyFrame.

        """
        return self._replace(data=self.df().lazy())

    def gdf(self) -> "gpd.GeoDataFrame":
        """Return the data as a ``GeoDataFrame``.

        Only valid when :attr:`has_geometry` is ``True``.  Use
        :meth:`with_geometry` first on non-static results.

        Returns:
            gpd.GeoDataFrame: A ``geopandas.GeoDataFrame`` built from :attr:`data`.

        Raises:
            TypeError: If :attr:`has_geometry` is ``False``.

        """
        if not self.has_geometry:
            raise TypeError(
                f"Result.gdf: This Result (resolution={self.resolution!r}) has no geometry. "
                "Call .with_geometry() first to join the static geometry column before extracting GeoDataFrame."
            )
        import geopandas as gpd

        geometry_col = self.entity.geometry_col
        # Vectorised C-level decode — shapely.from_wkb operates on the whole
        # numpy array at once, avoiding a Python-loop per row.
        df = self.df()
        geometries = shapely.from_wkb(df[geometry_col].to_numpy())
        geo_series = gpd.GeoSeries(geometries, crs="EPSG:4326")
        return gpd.GeoDataFrame(
            df.drop(geometry_col).to_pandas(),
            geometry=geo_series,
        )

    def lazy(self) -> pl.LazyFrame:
        """Return a ``pl.LazyFrame`` for arbitrary further transformations.

        This is an escape hatch for operations not covered by the Result API.
        The resulting ``LazyFrame`` is disconnected from ``Result`` — callers
        are responsible for collecting and wrapping the output themselves.

        Returns:
            pl.LazyFrame: A lazy frame backed by :attr:`data`.

        """
        return self.data

    def with_geometry(self) -> "Result":
        """Return a new ``Result`` with the static geometry column joined in.

        Reads only the key and geometry columns from the entity's static file
        (no full scan), joins on :attr:`key_cols`, and returns a new
        ``Result`` with ``has_geometry=True``.

        This is the intended path for attaching coordinates to annual or
        sub_annual results before calling :meth:`gdf` or
        ``result.plot.choropleth()``.

        Returns:
            Result: A new :class:`Result` with the geometry column merged in and
            ``has_geometry=True``.  If ``has_geometry`` is already ``True``,
            returns ``self`` unchanged.

        """
        if self.has_geometry:
            return self

        # 1. Evaluate the heavy aggregation graph ONCE to prevent Polars from
        # evaluating it twice during the geometry extraction and join.
        res = self.materialise()

        # 2. Push down the key filter into the Parquet reader so we don't scan
        # the entire static geometry file (which takes ~0.4s).
        geo_lf = res._restrict_static_to_keys(
            self.entity.geometry_lazy,
            cached_read_schema(
                self.entity._resolve(self.entity.static_path),
                self.entity._storage_options or None,
            ),
        )
        joined = res.data.join(
            geo_lf, on=self.key_cols, how="left", maintain_order="left"
        )

        # 3. Cache the joined geometry so multiple plots are instant.
        return res._replace(data=joined, has_geometry=True).materialise()

    def with_static(self, columns: str | list[str]) -> "Result":
        """Return a new ``Result`` with static (per-entity) columns joined in.

        Static attributes such as area, aquifer class, terrain or basin do not
        change over time, so they live in the entity's static file rather than
        in the annual / sub-annual files.  This method attaches them to every
        row by joining on :attr:`key_cols`, so indicators that mix yearly and
        static fields (e.g. forest share = forest area / MWS area) need no
        manual join::

            res = aoi.mws.between(years=(2015, 2021)).annual.with_static(
                ["aquifer_class", "area_in_ha"]
            )
            res = res.derive("forest_share", pl.col("forest_area") / pl.col("area_in_ha"))

        Only the key columns and the requested columns are read from the
        static file, and only for the entities present in this result.

        Args:
            columns (str | list[str]): One static column name or a list of them.
                Use :meth:`with_geometry` for the geometry column.

        Returns:
            Result: A new :class:`Result` with the static columns appended.
            Entities missing from the static file get nulls.

        Raises:
            ValueError: If called on a static result, on a result without key
                columns (e.g. ``aggregate(by="all")``), with the geometry
                column, with a column that already exists on this result, or
                with a column that is not in the static file (the error lists
                close matches).

        """

        cols = [columns] if isinstance(columns, str) else list(columns)
        if not cols:
            return self

        if self.resolution == Resolution.STATIC:
            raise ValueError(
                "Result.with_static: this result is already static; its columns are "
                "available directly."
            )
        if not self.key_cols:
            raise ValueError(
                "Result.with_static: this result has no key columns (e.g. after "
                "aggregate(by='all')), so static columns cannot be joined to it."
            )

        profile = self.entity.schema_profile
        if profile.geometry_col in cols:
            raise ValueError(
                f"Result.with_static: use with_geometry() to attach the geometry column "
                f"{profile.geometry_col!r}."
            )

        static_path = self.entity._resolve(self.entity.static_path)
        storage_options = self.entity._storage_options or None
        static_cols = list(cached_read_schema(static_path, storage_options))

        check_columns(
            cols,
            [c for c in static_cols if c != profile.geometry_col],
            "Result.with_static",
            where=f"the static data for entity {self.entity_name!r}",
        )

        clashes = [c for c in cols if c in self.columns]
        if clashes:
            raise ValueError(
                f"Result.with_static: column(s) {clashes} already exist on this result. "
                "Drop or rename them first."
            )
        cols = [c for c in cols if c not in self.key_cols]

        res = self.materialise()
        static_lf = pl.scan_parquet(
            parquet_scan_path(static_path), storage_options=storage_options
        ).select(self.key_cols + cols)
        static_lf = res._restrict_static_to_keys(
            static_lf, cached_read_schema(static_path, storage_options)
        )

        # Align key dtypes with this result so the join cannot fail on a
        # String/Int mismatch between the static and time-series files.
        res_schema = res._lazy_schema()
        static_lf = static_lf.with_columns(
            [pl.col(k).cast(res_schema[k]) for k in self.key_cols]
        )

        joined = res.data.join(
            static_lf, on=self.key_cols, how="left", maintain_order="left"
        )
        return res._replace(data=joined).materialise()

    def _restrict_static_to_keys(
        self, static_lf: pl.LazyFrame, static_schema: pl.Schema
    ) -> pl.LazyFrame:
        """Filter a static-file scan to the entities present in this result.

        Casts this result's key values to the static file's key dtypes, then
        pushes the filter down as ``is_in`` (single key, < 50 000 values) or a
        semi-join.  Call on a materialised result to avoid re-evaluating it.
        """
        key_cols = self.key_cols
        keys_df = self.df().select(key_cols).unique(maintain_order=True)

        cast_exprs = [
            pl.col(k).cast(static_schema[k])
            for k in key_cols
            if k in static_schema and keys_df[k].dtype != static_schema[k]
        ]
        if cast_exprs:
            keys_df = keys_df.with_columns(cast_exprs)

        if len(key_cols) == 1 and keys_df.height < 50000:
            key = key_cols[0]
            return static_lf.filter(pl.col(key).is_in(keys_df[key].to_list()))
        return static_lf.join(
            keys_df.lazy(), on=key_cols, how="semi", maintain_order="left"
        )

    def derive(self, name: str, expr: pl.Expr) -> "Result":
        """Return a new ``Result`` with a computed column appended.

        The derived column is a regular Polars column — no special tagging.
        It is fully chainable::

            result.derive("ndwi", (pl.col("green") - pl.col("nir")) / (pl.col("green") + pl.col("nir")))
                  .derive("drought_flag", pl.when(pl.col("rainfall") < 500).then(1).otherwise(0))

        Args:
            name (str): Name for the new column.
            expr (pl.Expr): A Polars expression that evaluates to the column values.

        Returns:
            Result: A new :class:`Result` with ``name`` appended to :attr:`data`.

        Raises:
            core_lens.errors.UnknownColumnError: If ``expr`` reads a column
                that does not exist; the message lists the closest names.

        """

        check_columns(expr_columns(expr), self.columns, "Result.derive")
        new_data = self.data.with_columns(expr.alias(name))
        return self._replace(data=new_data)

    def filter(self, *predicates: pl.Expr, **constraints: Any) -> "Result":
        """Return a new ``Result`` keeping only the rows that match.

        Takes the same arguments as ``pl.LazyFrame.filter``: expressions, and
        ``column=value`` equality constraints.  All are AND-ed::

            dry = res.filter(pl.col("rainfall") < 500, year=2022)

        Args:
            *predicates (pl.Expr): Boolean Polars expressions.
            **constraints (Any): ``column=value`` equality filters.

        Returns:
            Result: A new :class:`Result` with the matching rows.

        Raises:
            core_lens.errors.UnknownColumnError: If a predicate or constraint
                names a column that does not exist.

        """

        check_columns(
            expr_columns(*predicates) + list(constraints), self.columns, "Result.filter"
        )
        return self._replace(data=self.data.filter(*predicates, **constraints))

    def join(
        self,
        other: "Result | pl.DataFrame | pl.LazyFrame",
        on: str | list[str] | None = None,
        how: Literal["left", "inner", "full", "semi", "anti"] = "left",
        suffix: str = "_right",
    ) -> "Result":
        """Return a new ``Result`` joined with another result or frame.

        The result keeps this result's entity, key columns, resolution and
        metadata::

            both = annual_ndvi.join(annual_rain)            # on mws_id + year
            tagged = res.join(labels_df, on="mws_id", how="inner")

        Args:
            other (Result | pl.DataFrame | pl.LazyFrame): Right-hand side.
            on (str | list[str] | None, optional): Join columns.  Defaults to
                :attr:`key_cols`, plus ``year`` when both sides have it.  Pass
                it explicitly for other time grains (e.g. ``date``).
            how (str, optional): ``"left"`` (default), ``"inner"``, ``"full"``,
                ``"semi"`` or ``"anti"``.  ``"full"`` coalesces the join columns.
            suffix (str, optional): Suffix for clashing right-hand columns.

        Returns:
            Result: A new :class:`Result` with the joined data.

        Raises:
            ValueError: If there are no join columns (e.g. after
                ``aggregate(by="all")`` with ``on`` omitted).
            core_lens.errors.UnknownColumnError: If a join column is missing
                from either side.

        """

        other_lf = other.data if isinstance(other, Result) else other.lazy()
        other_cols = other_lf.collect_schema().names()

        if on is None:
            on_cols = list(self.key_cols)
            if "year" in self.columns and "year" in other_cols:
                on_cols.append("year")
        else:
            on_cols = [on] if isinstance(on, str) else list(on)
        if not on_cols:
            raise ValueError(
                "Result.join: no join columns; this result has no key columns, so pass on=."
            )
        check_columns(on_cols, self.columns, "Result.join", where="this result")
        check_columns(on_cols, other_cols, "Result.join", where="the other frame")

        # Align the right side's key dtypes with ours so String/Int mismatches
        # between sources do not fail the join.
        self_schema = self.schema
        other_lf = other_lf.with_columns(
            [pl.col(c).cast(self_schema[c]) for c in on_cols]
        )
        joined = self.data.join(
            other_lf,
            on=on_cols,
            how=how,
            suffix=suffix,
            coalesce=True if how == "full" else None,
            maintain_order="left" if how != "full" else "none",
        )
        return self._replace(data=joined)

    def aggregate(self, *exprs: pl.Expr, by: str | None = None) -> "Result":
        """Return a new ``Result`` with the data grouped and aggregated.

        The ``by`` parameter controls the grouping dimension.  Not all
        groupings are valid for every resolution — the matrix below is
        enforced at call time:

        .. list-table::
           :header-rows: 1

           * - ``by``
             - static
             - annual
             - sub_annual
           * - ``None``
             - ❌
             - ✅
             - ✅
           * - ``"all"``
             - ✅
             - ✅
             - ✅
           * - ``"year"`` / ``"all_year"``
             - ❌
             - ✅
             - ✅
           * - ``"month"`` / ``"year_month"`` / ``"season"`` / ``"season_year"``
             - ❌
             - ❌
             - ✅

        Args:
            *exprs (pl.Expr): One or more Polars aggregation expressions
                (e.g. ``pl.mean("ndvi")``, ``pl.max("rainfall")``).
            by (str | None, optional): Grouping dimension.  ``None`` groups by entity
                (``self.key_cols``), collapsing all time periods into one row per entity.
                ``"all"`` collapses every row (all entities and all time periods) into a
                single row for the whole AoI; the returned result has no key columns
                (``key_cols == []``) and no geometry, so entity-keyed operations such as
                :meth:`with_geometry` and most ``stats`` methods do not apply to it.
                ``"year"`` groups by entity + year and is valid for both
                annual and sub_annual resolution.  ``"all_year"`` pools every
                entity within each year: one row per year, sorted by year, for
                the whole AoI.  Each expression runs over all rows of that
                year (a pooled mean, not a mean of per-entity means).  Like
                ``"all"``, the result has no key columns and no geometry.
                Other temporal groupings (``"month"``, ``"year_month"``,
                ``"season"``, ``"season_year"``) require
                ``resolution="sub_annual"``.

        Returns:
            Result: A new :class:`Result` whose ``data`` is the aggregated frame.

        Raises:
            ValueError: If ``by`` is incompatible with :attr:`resolution`, or
                if ``by`` is not a recognised grouping name.
            core_lens.errors.UnknownColumnError: If an expression reads a
                column that does not exist; the message lists the closest names.

        """

        check_columns(expr_columns(*exprs), self.columns, "Result.aggregate")

        if by is not None and by not in _VALID_BY:
            raise ValueError(
                f"Result.aggregate: Unknown grouping by={by!r}. "
                f"Valid options: None, {sorted(v for v in _VALID_BY if v is not None)}."
            )

        if by == _ALL_BY:
            return self._replace(
                data=self.data.select(*exprs),
                key_cols=[],
                has_geometry=False,
            )

        if by == _ALL_YEAR_BY and self.resolution != Resolution.STATIC:
            check_columns(["year"], self.columns, "Result.aggregate(by='all_year')")
            return self._replace(
                data=self.data.group_by("year")
                .agg(*(e for e in exprs if _output_name(e) != "year"))
                .sort("year"),
                key_cols=[],
                has_geometry=False,
            )

        if self.resolution == Resolution.STATIC:
            raise ValueError(
                "Result.aggregate: Aggregation is not supported on static results. "
                "Static data has one row per entity with no time dimension to collapse. "
                "Use by='all' to collapse all entities into a single row."
            )

        if by in _SUB_ANNUAL_ONLY_BY and self.resolution != Resolution.SUB_ANNUAL:
            raise ValueError(
                f"Result.aggregate: Grouping by={by!r} requires data at sub_annual resolution, "
                f"but this result has resolution={self.resolution!r}."
            )

        if by is None:
            group_cols = self.key_cols
        else:
            # Temporal grouping columns are expected to already exist on the
            # frame (added by the materialisation layer from the time column).
            group_cols = self.key_cols + [by]

        # Polars group_by throws DuplicateError if an aggregation expression
        # outputs a column name that is already present in the grouping keys.
        # Filter them out to prevent crashes when users iterate over all columns.
        safe_exprs = [
            expr
            for expr in exprs
            if getattr(expr, "meta", None) is None
            or expr.meta.output_name() not in group_cols
        ]

        new_data = self.data.group_by(group_cols).agg(*safe_exprs)

        return self._replace(data=new_data)

    @property
    def stats(self) -> "StatsNamespace":
        """Return the statistical analysis namespace for this result.

        All methods on this namespace return a fresh :class:`Result` with
        computed values in ``data`` and method parameters in ``metadata``.

        Example::

            result.stats.describe()
            result.stats.correlate(["ndvi", "rainfall"], method="spearman")
            result.stats.anomaly("ndvi", mode="cross_sectional", method="zscore")

        Returns:
            StatsNamespace: The statistical analysis namespace.

        """

        return StatsNamespace(self)

    @property
    def plot(self) -> "PlotNamespace":
        """Return the visualisation namespace for this result.

        Methods here return Lonboard or Bokeh objects.

        Example::

            result.plot.choropleth("ndvi")
            result.plot.timeseries(x="year", y="rainfall")

        Returns:
            PlotNamespace: The visualisation namespace.

        """

        return PlotNamespace(self)

    def _replace(self, **overrides: Any) -> "Result":
        # Thin copy-with-modification helper to keep the public methods clean.
        # metadata is intentionally carried forward so chained derive() calls
        # preserve stats context from an earlier step.  Provenance keys (how
        # the data was shaped, e.g. season windows) survive even when a stats
        # method supplies fresh metadata.
        if "metadata" in overrides:
            carried = {
                k: self.metadata[k]
                for k in _PROVENANCE_KEYS
                if k in self.metadata and k not in (overrides["metadata"] or {})
            }
            if carried:
                overrides["metadata"] = {**(overrides["metadata"] or {}), **carried}
        return Result(
            data=overrides.get("data", self.data),
            resolution=overrides.get("resolution", self.resolution),
            has_geometry=overrides.get("has_geometry", self.has_geometry),
            key_cols=overrides.get("key_cols", self.key_cols),
            entity_name=overrides.get("entity_name", self.entity_name),
            entity=overrides.get("entity", self.entity),
            metadata=overrides.get("metadata", self.metadata),
        )
