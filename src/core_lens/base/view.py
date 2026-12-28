"""Lazy, immutable view of a scoped entity pending materialisation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
import shapely.geometry as sgeom
from loguru import logger

from enum import Enum

from core_lens.base.entity import _entity_name
from core_lens.base.result import Result
from core_lens.errors import check_columns
from core_lens.places import (
    basin_partition_filter,
    place_columns,
    place_table,
    resolve_place_kwargs,
)
from core_lens.schema.profile import Resolution
from core_lens.utils.polars_utils import (
    scan_with_key_filter,
    collect_lf,
    cached_read_schema,
    build_filter_expr,
)
from core_lens.utils.season import (
    SeasonConfig,
    _default_season_config,
    add_temporal_columns,
    resolve_time_filter,
)
from core_lens.utils.spatial import (
    bbox_intersects_geometry,
    exact_spatial_filter,
    execute_spatial_join,
    scan_geometry_for_keys,
)

if TYPE_CHECKING:
    import shapely
    from core_lens.base.entity import BaseEntity


class Season(Enum):
    """Season enum.

    Enumerates standard agronomic seasons used across Core Lens for temporal filtering.
    """

    KHARIF = "kharif"
    RABI = "rabi"
    ZAID = "zaid"
    CURRENT = "current"


class _ResultOnly:
    """Descriptor for a :class:`Result` member that a View does not have.

    Looking the member up on a View raises
    :class:`~core_lens.errors.NotMaterialisedError`, which says to pick a
    resolution first.  A descriptor (rather than ``__getattr__``) is used so
    that an ``AttributeError`` raised inside a real View property is never
    masked.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, obj: "View | None", objtype: type | None = None) -> Any:
        if obj is None:
            return self
        from core_lens.errors import NotMaterialisedError

        raise NotMaterialisedError(self.name, obj._resolutions())


class View:
    """Lazy, immutable snapshot of a scoped entity pending materialisation.

    A ``View`` is produced by the filter methods on :class:`~core_lens.base.entity.BaseEntity`
    (:meth:`~BaseEntity.where`, :meth:`~BaseEntity.spatial_filter`,
    :meth:`~BaseEntity.spatial_join`).  It records *what* to load without
    touching any Parquet file.  Data is only scanned when one of the three
    materialisation properties is accessed, and is materialised when ``.df()``
    is called on the returned ``Result``.

    ``View`` is immutable.  Every method that would mutate state instead
    returns a new ``View`` with the updated field, leaving the original
    untouched.  This makes it safe to branch a view and materialise it in
    different ways::

        view = aoi.mws.where(tehsil="Pangi")
        annual = view.between("2010-01-01", "2023-12-31").annual
        static = view.static

    Attributes:
        keys: A ``pl.LazyFrame`` containing the resolved key column(s) for
            all entity instances that passed the spatial/attribute filters.
            This is the index slice — no data columns, only IDs.
        entity: Reference to the parent :class:`~core_lens.base.entity.BaseEntity`
            that produced this view.  Used during materialisation to resolve
            file paths and schema.
        entity_name: Human-readable name for the entity (e.g. ``"mws"``).
            Used to namespace joined columns and populate
            :attr:`~core_lens.base.result.Result.entity_name`.
        time_filter: A dict encoding the pending time constraint set by
            :meth:`between`, or ``None`` if no time filter has been applied.
            The materialisation step reads this dict to build predicate
            pushdown expressions.
        join_spec: A dict encoding a deferred :meth:`~BaseEntity.spatial_join`
            request, or ``None``.  Evaluated during materialisation after the
            primary scan is complete.

    """

    stats = _ResultOnly()
    plot = _ResultOnly()
    df = _ResultOnly()
    collect = _ResultOnly()
    lazy = _ResultOnly()
    gdf = _ResultOnly()
    schema = _ResultOnly()
    columns = _ResultOnly()
    materialise = _ResultOnly()
    derive = _ResultOnly()
    aggregate = _ResultOnly()
    filter = _ResultOnly()
    join = _ResultOnly()
    with_static = _ResultOnly()
    with_geometry = _ResultOnly()

    def __init__(
        self,
        keys: pl.DataFrame | pl.LazyFrame,
        entity: BaseEntity,
        entity_name: str,
        time_filter: dict[str, Any] | None = None,
        join_spec: dict[str, Any] | None = None,
        season_config: SeasonConfig | None = None,
    ) -> None:
        """Initialize View.

        Args:
            keys: Polars LazyFrame or DataFrame containing the resolved IDs.
            entity: Parent BaseEntity instance defining the schema and paths.
            entity_name: Registered string name of the entity.
            time_filter: Active time filter conditions, if any.
            join_spec: Active spatial join spec, if any.
            season_config: Optional season date configuration overrides.
        """
        self.keys = keys.lazy() if isinstance(keys, pl.DataFrame) else keys
        self.entity = entity
        self.entity_name = entity_name
        self.time_filter = time_filter
        self.join_spec = join_spec
        # Lazy plan of this View's static rows (set by where()), so a static
        # result scans the file once; and the warning to give if it is empty.
        self._static_lf: pl.LazyFrame | None = None
        self._empty_note: str | None = None
        # season_config is only needed at materialisation time when a season
        # time_filter is present.  Carried forward by between() to new Views.
        self._season_config = season_config
        # Inherit storage_options from entity so all I/O uses the same credentials.
        self._storage_options: dict[str, Any] = dict(entity._storage_options)

    @property
    def _seasons(self) -> SeasonConfig:
        """The season windows in effect: this view's, else the library default."""
        return self._season_config or _default_season_config()

    def where(self, **kwargs: Any) -> "View":
        """Return a new View further filtered by attributes.

        Each keyword argument is interpreted as ``column=value`` applied to
        the static file's attribute columns.  Multiple arguments are AND-ed.

        Place columns (state, district, tehsil, village, basin) are matched
        leniently, as in :class:`~core_lens.aoi.AoI`: case, spacing and small
        spelling differences are tolerated, with a ``UserWarning`` naming what
        each changed name was read as.  ``basin=`` maps to the data's basin
        column (``ba_name``, ``basin_name`` or ``basin``).

        Nothing is read until the View is materialised.  A ``UserWarning`` is
        then issued, when the result's data is first collected, if the filters
        left it empty (valid names, but none of this view's entities match
        them).

        Args:
            **kwargs (Any): Arbitrary column–value pairs to filter on.

        Returns:
            View: A new :class:`View` with the narrowed keys.

        Raises:
            core_lens.errors.UnknownColumnError: If a column is not in the
                static data; the message lists the closest names.
            core_lens.places.PlaceNotFoundError: If a place name matches no
                value in the data; the message lists the closest names.

        """
        import warnings

        static = self.entity._resolve(self.entity.static_path)

        # Build on this View's own static plan when it has one (a chained
        # where), else restrict the static file to this View's keys.
        base_lf = (
            self._static_lf
            if self._static_lf is not None
            else scan_with_key_filter(
                path=static,
                key_cols=self.entity.key_cols,
                key_values=self.keys,
                storage_options=self._storage_options or None,
            )
        )
        schema_types = cached_read_schema(static, self._storage_options)
        colmap = place_columns(schema_types)

        if "basin" in kwargs and "basin" not in schema_types and "basin" in colmap:
            kwargs = {
                (colmap["basin"] if k == "basin" else k): v for k, v in kwargs.items()
            }

        check_columns(
            kwargs,
            list(schema_types),
            "View.where",
            where=f"the static data for entity {self.entity_name!r}",
        )

        if any(c in colmap.values() for c in kwargs):
            levels = [lv for lv, c in colmap.items() if c in kwargs]
            table = place_table(static, self._storage_options, levels=levels)
            kwargs, matches = resolve_place_kwargs(kwargs, table, colmap)
            for m in matches:
                if m.how != "exact":
                    warnings.warn(
                        f"View.where: read {m.column}={m.given!r} as {m.matched!r}.",
                        UserWarning,
                        stacklevel=2,
                    )

        filter_expr = build_filter_expr(kwargs, schema_types)

        # Nothing is read here: the keys are a lazy plan, and a static result
        # reuses the same plan, so the file is scanned once, when materialised.
        static_lf = base_lf.filter(filter_expr)
        view = View(
            keys=static_lf.select(self.entity.key_cols),
            entity=self.entity,
            entity_name=self.entity_name,
            time_filter=self.time_filter,
            join_spec=self.join_spec,
            season_config=self._season_config,
        )
        view._static_lf = static_lf
        if kwargs:
            view._empty_note = (
                f"View.where: no {self.entity_name} in this view matched "
                f"{', '.join(f'{k}={v!r}' for k, v in kwargs.items())}; "
                "the view is empty."
            )
        return view

    def _carry_scope(self, view: "View") -> "View":
        """Copy this View's static plan and empty-view note onto ``view`` (same keys)."""
        view._static_lf = self._static_lf
        view._empty_note = self._empty_note
        return view

    def spatial_filter(
        self,
        geometry: "shapely.Geometry | None" = None,
        bbox: tuple[float, float, float, float] | None = None,
        relationship: str = "centroid",
        threshold: float = 0.5,
    ) -> "View":
        """Return a new View further filtered by geometry.

        Uses the in-memory bbox index for a fast rectangular pre-filter, then
        refines with a Shapely STRtree exact-relationship check.

        Args:
            geometry (shapely.Geometry | None, optional): A Shapely geometry representing the spatial extent.
            bbox (tuple[float, float, float, float] | None, optional): Bounding box as ``(minx, miny, maxx, maxy)`` in WGS-84.
            relationship (str, optional): ``"centroid"`` (default) or ``"area"`` mode.
            threshold (float, optional): Area coverage threshold for ``"area"`` mode.  Default 0.5.

        Returns:
            View: A new lazy :class:`View` scoped to the given spatial extent.

        Raises:
            ValueError: If neither ``geometry`` nor ``bbox`` is provided.

        """

        if geometry is None and bbox is None:
            raise ValueError(
                "spatial_filter() requires either 'geometry' or 'bbox' to be provided."
            )
        if bbox is not None and geometry is None:
            geometry = sgeom.box(*bbox)

        assert geometry is not None

        profile = self.entity.schema_profile
        candidates = bbox_intersects_geometry(self.entity._index, geometry)
        candidates = (
            candidates.lazy()
            .join(
                self.keys, on=self.entity.key_cols, how="inner", maintain_order="left"
            )
            .collect(engine="in-memory")
        )

        keys_df = exact_spatial_filter(
            candidates=candidates,
            static_path=self.entity._resolve(self.entity.static_path),
            key_cols=self.entity.key_cols,
            geometry_col=profile.geometry_col,
            geometry_type=profile.geometry_type,
            aoi_geometry=geometry,
            relationship=relationship,
            threshold=threshold,
            storage_options=self.entity._storage_options,
        )

        keys_lf = keys_df.lazy()

        return View(
            keys=keys_lf,
            entity=self.entity,
            entity_name=self.entity_name,
            time_filter=self.time_filter,
            join_spec=self.join_spec,
            season_config=self._season_config,
        )

    def spatial_join(
        self, other: "BaseEntity | View", agg: dict[str, "str | tuple[str, str]"]
    ) -> "View":
        """Return a new View with a cross-entity join pending.

        The join is recorded in the View's ``join_spec`` and computed only at
        materialisation time (``.static``, ``.annual``, or ``.sub_annual``).

        ``other`` may be either a :class:`~core_lens.base.entity.BaseEntity`
        **or** a :class:`View` (e.g. ``aoi.waterbody``).  When a ``View`` is
        supplied its underlying ``.entity`` is extracted automatically, so
        both of the following are equivalent::

            aoi.mws.spatial_join(aoi.waterbody, agg={"kharif": "mean"})
            aoi.mws.spatial_join(aoi.waterbody.entity, agg={"kharif": "mean"})

        Each ``agg`` value is either a plain aggregation string (column read
        from the **static** file of ``other``) or a
        ``(aggregation, resolution)`` tuple when the column lives in a
        temporal file::

            # column from the static file — shorthand
            aoi.mws.spatial_join(aoi.waterbody, agg={"area_in_ha": "sum"})

            # column from the annual file
            aoi.mws.spatial_join(
                aoi.waterbody,
                agg={"kharif": ("mean", "annual")},
            )

            # mix static and temporal in one call
            aoi.mws.spatial_join(
                aoi.waterbody,
                agg={
                    "count": "count",
                    "area_in_ha": "sum",
                    "kharif": ("mean", "annual"),
                    "ndvi": ("mean", "sub_annual"),
                },
            )

        On an annual or sub-annual result, a temporal column of the same
        resolution is joined per time step, and one of the other temporal
        resolution per calendar year.  On a static result, temporal columns
        are reduced over all time steps.

        Args:
            other (BaseEntity | View): The secondary entity whose columns will
                be joined and aggregated onto ``self``.  Accepts either a
                :class:`~core_lens.base.entity.BaseEntity` instance or a
                :class:`View` (the latter is automatically unwrapped).
            agg (dict[str, str | tuple[str, str]]): Mapping of column to
                aggregation.  Each value is either a plain aggregation string
                (``"count"``, ``"mean"``, ``"sum"``, ``"min"``, ``"max"``,
                ``"area"``, ``"first"``) — column assumed to be in the static
                file — or a ``(aggregation, resolution)`` tuple where
                resolution is one of ``"static"``, ``"annual"``,
                ``"sub_annual"``.

        Returns:
            View: A new lazy :class:`View` with the join spec recorded.

        """
        if self.join_spec is not None:
            raise ValueError("View already has a pending spatial_join.")

        # Accept a View as `other` (e.g. aoi.waterbody) by unwrapping it.
        # AoI attributes return scoped Views, not bare BaseEntity instances,
        # so this is the natural way to reference a secondary entity.
        other_entity = other.entity if isinstance(other, View) else other
        # A View carries the other entity's scope (e.g. the AoI's waterbodies);
        # keep its keys so only those instances are joined.
        other_keys = other.keys if isinstance(other, View) else None

        view = View(
            keys=self.keys,
            entity=self.entity,
            entity_name=self.entity_name,
            time_filter=self.time_filter,
            join_spec={"other": other_entity, "agg": agg, "other_keys": other_keys},
            season_config=self._season_config,
        )
        return self._carry_scope(view)

    def between(
        self,
        start: str | None = None,
        end: str | None = None,
        *,
        season: Season | None = None,
        year: int | tuple[int, int] | None = None,
        years: int | tuple[int, int] | None = None,
    ) -> "View":
        """Return a new ``View`` with a pending time filter applied.

        Three mutually exclusive modes are supported:

        **Date range mode** — pass ``start`` and ``end`` as ISO-8601 strings::

            view.between("2010-01-01", "2023-12-31")

        **Year range mode** — pass ``years`` as a single calendar year or an
        inclusive ``(from, to)`` tuple.  Works for annual and sub-annual data::

            view.between(years=(2015, 2021)).annual
            view.between(years=2020).sub_annual

        Years are **calendar years** (1 January – 31 December): the annual
        ``year`` label 2021 covers January–December 2021, not the agricultural
        year 2021–22.  ``years=(a, b)`` is equivalent to
        ``between(f"{a}-01-01", f"{b}-12-31")``.

        **Season mode** — pass ``season`` as a keyword argument.  ``year`` is
        optional and may be a single year or an inclusive ``(from, to)`` tuple::

            from core_lens.base.view import Season

            view.between(season=Season.KHARIF)
            view.between(season=Season.KHARIF, year=2020)
            view.between(season=Season.KHARIF, year=(2018, 2023))
            view.between(season=Season.CURRENT)

        The returned ``View`` carries the filter in :attr:`time_filter` but
        does not execute any I/O.  The filter is applied during materialisation
        via predicate pushdown on the Parquet scan.

        Args:
            start (str | None, optional): Start of the date range (ISO-8601).  Required in date range
                mode; must be ``None`` in season mode.
            end (str | None, optional): End of the date range (ISO-8601).  Required in date range
                mode; must be ``None`` in season mode.
            season (Season | None, optional): A :class:`~core_lens.base.view.Season` enum value. Activates season mode.
            year (int | tuple[int, int] | None, optional): Year or inclusive year range to restrict the season filter.
                Only valid in season mode.  ``"current"`` season ignores this.
            years (int | tuple[int, int] | None, optional): Calendar year or inclusive calendar-year
                range.  Activates year range mode; cannot be combined with ``start``/``end`` or
                ``season``.

        Returns:
            View: A new :class:`View` with :attr:`time_filter` set.

        Raises:
            ValueError: If the arguments are inconsistent (e.g. mixing date
                range and season arguments, omitting required args, or
                supplying ``year`` with ``season="current"``).

        """
        if years is not None:
            if (
                start is not None
                or end is not None
                or season is not None
                or year is not None
            ):
                raise ValueError(
                    "View.between: 'years' cannot be combined with 'start'/'end', 'season' or 'year'. "
                    "Use years=(from, to) on its own, or season=... with year=... for a season filter."
                )
            if isinstance(years, bool) or not (
                isinstance(years, int)
                or (
                    isinstance(years, tuple)
                    and len(years) == 2
                    and all(
                        isinstance(y, int) and not isinstance(y, bool) for y in years
                    )
                )
            ):
                raise ValueError(
                    f"View.between: 'years' must be an int or a (from, to) tuple of ints, got {years!r}."
                )
            y_from, y_to = (years, years) if isinstance(years, int) else years
            if y_from > y_to:
                raise ValueError(
                    f"View.between: 'years' range is reversed: {years!r}. Use (from, to) with from <= to."
                )
            start, end = f"{y_from:04d}-01-01", f"{y_to:04d}-12-31"

        if season is not None and (start is not None or end is not None):
            raise ValueError(
                "View.between: Date range (start/end) and season mode are mutually exclusive. "
                "Use either positional date strings or the 'season' keyword, not both."
            )

        if season is None and year is not None:
            raise ValueError(
                "View.between: 'year' argument is only valid when 'season' is also provided. "
                "To filter by calendar year without a season, use years=... "
                "(e.g. between(years=(2015, 2021)))."
            )

        if season is not None:
            if not isinstance(season, Season):
                raise ValueError(
                    f"View.between: season must be a Season enum. "
                    f"Valid options: {[e.name for e in Season]}."
                )
            if season is Season.CURRENT and year is not None:
                raise ValueError(
                    "View.between: Cannot combine year with season='current'. "
                    "The current season is always resolved to the present calendar date."
                )
            time_filter: dict[str, Any] = {"season": season.value}
            if year is not None:
                time_filter["year"] = year
        else:
            if start is None or end is None:
                raise ValueError(
                    "View.between: Both 'start' and 'end' must be provided for date range mode."
                )
            time_filter = {"start": start, "end": end}

        view = View(
            keys=self.keys,
            entity=self.entity,
            entity_name=self.entity_name,
            time_filter=time_filter,
            join_spec=self.join_spec,
            season_config=self._season_config,
        )
        return self._carry_scope(view)

    @property
    def static(self) -> "Result":
        """Resolve the static GeoParquet file scan and return a :class:`~core_lens.base.result.Result`.

        The result always has ``has_geometry=True`` because the static file is
        a GeoParquet carrying geometry for every entity instance.

        Returns:
            Result: A :class:`~core_lens.base.result.Result` with
            ``resolution="static"`` and ``has_geometry=True``.

        Raises:
            AttributeError: If the entity has no ``static_path`` (should not
                happen in practice since ``static_path`` is mandatory).

        """
        return self._materialise(Resolution.STATIC)

    @property
    def annual(self) -> "Result":
        """Resolve the annual Parquet file scan and return a :class:`~core_lens.base.result.Result`.

        Returns:
            Result: A :class:`~core_lens.base.result.Result` with
            ``resolution="annual"`` and ``has_geometry=False``.

        Raises:
            AttributeError: If the entity has no ``annual_path``.

        """
        return self._materialise(Resolution.ANNUAL)

    @property
    def sub_annual(self) -> "Result":
        """Resolve the sub_annual Parquet file scan and return a :class:`~core_lens.base.result.Result`.

        Returns:
            Result: A :class:`~core_lens.base.result.Result` with
            ``resolution="sub_annual"`` and ``has_geometry=False``.

        Raises:
            AttributeError: If the entity has no ``sub_annual_path``.

        """
        return self._materialise(Resolution.SUB_ANNUAL)

    def _resolutions(self) -> list[str]:
        # Resolutions this View's entity can materialise, for error messages.
        # Path lookups can raise (e.g. a missing local file); an error message
        # must not fail, so such a resolution is simply left out.
        out = ["static"]
        for name, attr in (
            ("annual", "annual_path"),
            ("sub_annual", "sub_annual_path"),
        ):
            try:
                if getattr(self.entity, attr) is not None:
                    out.append(name)
            except Exception as exc:
                logger.debug("View._resolutions: {} lookup failed: {}", attr, exc)
        return out

    def _materialise(self, resolution: Resolution) -> "Result":
        profile = self.entity.schema_profile

        logger.info(
            "Materialising {} resolution for {}", resolution.name, self.entity_name
        )

        path: str
        if resolution == Resolution.STATIC:
            path = self.entity.static_path
        elif resolution == Resolution.ANNUAL:
            annual_path = self.entity.annual_path
            if annual_path is None:
                raise AttributeError(
                    f"Entity {self.entity_name!r} has no annual_path declared."
                )
            path = annual_path
        else:
            fn_path = self.entity.sub_annual_path
            if fn_path is None:
                raise AttributeError(
                    f"Entity {self.entity_name!r} has no sub_annual_path declared."
                )
            path = fn_path

        abs_path = self.entity._resolve(path)

        # Build a time filter expression when a time_filter is present and the
        # resolution is not static (static files have no time column).
        time_expr: pl.Expr | None = None
        if self.time_filter is not None and resolution != Resolution.STATIC:
            time_col = (
                profile.annual_time_col
                if resolution == Resolution.ANNUAL
                else profile.sub_annual_time_col
            )
            if time_col is not None:
                # Fall back to the default SeasonConfig if none was supplied on this View.

                season_cfg = self._seasons

                # Read is_year_col from the cached schema profile — populated at
                # detect() time from the Parquet schema, so no extra I/O here.
                _is_year_col: bool | None = (
                    profile.annual_is_year_col
                    if resolution == Resolution.ANNUAL
                    else profile.sub_annual_is_year_col
                )

                # Pass as a private hint inside the filter dict (non-mutating copy).
                _tf = dict(self.time_filter)
                if "start" in _tf and "end" in _tf:
                    _tf["_is_year_col"] = _is_year_col
                logger.debug("Applying time filter expr using {}", _tf)
                time_expr = resolve_time_filter(_tf, time_col, season_cfg)

        if resolution == Resolution.STATIC and self._static_lf is not None:
            lf = self._static_lf
            keys_df = None
        else:
            keys_df = collect_lf(self.keys)
        if resolution != Resolution.STATIC and keys_df is not None:
            # Scan only the basin partitions that hold these keys.
            basin_expr = basin_partition_filter(
                self.entity._resolve(self.entity.static_path),
                abs_path,
                self.entity.key_cols,
                keys_df,
                self._storage_options or None,
            )
            if basin_expr is not None:
                time_expr = basin_expr if time_expr is None else time_expr & basin_expr

        if keys_df is not None:
            lf = scan_with_key_filter(
                path=abs_path,
                key_cols=self.entity.key_cols,
                key_values=keys_df,
                time_expr=time_expr,
                storage_options=self._storage_options or None,
            )
        data = lf

        # For sub_annual results, inject temporal grouping columns so that
        # aggregate(by="year"), aggregate(by="season"), etc. work out of the
        # box without callers having to derive them manually.
        if (
            resolution == Resolution.SUB_ANNUAL
            and profile.sub_annual_time_col is not None
        ):
            season_cfg = self._seasons
            from typing import cast

            data = cast(
                pl.LazyFrame,
                add_temporal_columns(data, profile.sub_annual_time_col, season_cfg),
            )

        if self.join_spec is not None:
            other = self.join_spec["other"]
            agg = self.join_spec["agg"]

            # Defensively unwrap a View to its entity — join_spec["other"] may be a
            # View when callers pass e.g. aoi.waterbody directly (AoI.__getattr__
            # returns Views, not bare entities).  spatial_join() already does this
            # unwrap, but _materialise guards here too for robustness.
            other_keys = self.join_spec.get("other_keys")
            if isinstance(other, View):
                other_keys = other.keys
                other = other.entity

            other_entity_name = _entity_name(type(other))

            # Ensure geometry is present in data for the join.
            # For non-static resolutions, load geometry from static file.
            data_df = collect_lf(data) if isinstance(data, pl.LazyFrame) else data
            geom_col = profile.geometry_col
            geom_added = geom_col not in data_df.columns
            if geom_added:
                geom_df = scan_geometry_for_keys(
                    self.entity, data_df.select(self.entity.key_cols).unique()
                ).collect(engine="in-memory")
                data_df = data_df.join(
                    geom_df, on=self.entity.key_cols, how="left", maintain_order="left"
                )

            logger.debug("Executing spatial join with {}", other_entity_name)
            joined = execute_spatial_join(
                primary_df=data_df,
                primary_key_cols=self.entity.key_cols,
                primary_geom_col=geom_col,
                primary_geom_type=profile.geometry_type,
                other_entity=other,
                agg=agg,
                other_entity_name=other_entity_name,
                other_keys=other_keys,
                time_resolution=(
                    resolution.value if resolution != Resolution.STATIC else None
                ),
                primary_time_col=(
                    profile.annual_time_col
                    if resolution == Resolution.ANNUAL
                    else profile.sub_annual_time_col
                ),
            )
            if geom_added:
                joined = joined.drop(geom_col)
            data = joined.lazy()

        result = Result(
            data=data,
            resolution=resolution,
            has_geometry=(resolution == Resolution.STATIC),
            key_cols=self.entity.key_cols,
            entity_name=self.entity_name,
            entity=self.entity,
            metadata=self._season_metadata(resolution),
        )
        result._empty_note = self._empty_note
        return result

    def _season_metadata(self, resolution: Resolution) -> dict[str, Any]:
        """Return the season windows that shaped a result, for its metadata.

        Seasons matter for sub-annual results (``season`` / ``season_year``
        columns are derived from them) and for any season time filter.

        Args:
            resolution (Resolution): The resolution being materialised.

        Returns:
            dict[str, Any]: ``{"season_windows": {name: (start, end)},
            "season_windows_default": bool}``, or ``{}`` when seasons were not used.

        """
        season_filtered = self.time_filter is not None and "season" in self.time_filter
        if resolution != Resolution.SUB_ANNUAL and not (
            season_filtered and resolution == Resolution.ANNUAL
        ):
            return {}

        cfg = self._seasons
        return {
            "season_windows": {
                "kharif": cfg.kharif,
                "rabi": cfg.rabi,
                "zaid": cfg.zaid,
            },
            "season_windows_default": cfg == SeasonConfig(),
        }
