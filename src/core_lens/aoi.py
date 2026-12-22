"""AoI (Area of Interest) — primary entry point for core_lens."""

from __future__ import annotations

import functools
import os
import pathlib
import warnings
from datetime import date
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core_lens.base.result import Result

import polars as pl
import shapely
import shapely.geometry as sgeom
import shapely.ops as sops
from loguru import logger

from core_lens.base.entity import BaseEntity, EntityValidationError
from core_lens.base.entity import _entity_name
from core_lens.base.namespaces.plot import _wkb_to_arrow_table
from core_lens.cache import persistent
from core_lens.registry import _REGISTRY
from core_lens.places import (
    DEFAULT_LEVELS,
    PLACE_COLUMNS,
    PlaceMatch,
    place_columns,
    place_table,
    resolve_place_kwargs,
)
from core_lens.utils.optional import requires
from core_lens.utils.paths import is_cloud_uri, redact_uri
from core_lens.utils.season import SeasonConfig as SeasonConfig
from core_lens.utils.season import _default_season_config
from core_lens.utils.polars_utils import (
    _so_key,
    cached_read_schema,
    build_filter_expr,
    parquet_scan_path,
)

if TYPE_CHECKING:
    from core_lens.base.view import View


# ---------------------------------------------------------------------------
# Process-level boundary cache — shared across all AoI instances.
#
# Keyed on (data_root, storage_options_key, entity_kwargs_key).
# Returns a (geometry_wkb, entity_name, key_rows_tuple) triple so the
# expensive scan + WKB decode + unary_union is only paid once per process
# per unique boundary specification.
#
# Cache diagnostics: _cached_resolve_boundary.cache_info()
# Cache reset (tests): _cached_resolve_boundary.cache_clear()
# ---------------------------------------------------------------------------


def _boundary_sources(
    data_root: str,
    storage_options_key: tuple[tuple[str, Any], ...],
    entity_kwargs_key: tuple[tuple[str, Any], ...],
) -> list[tuple[str, str]]:
    """List the static data a boundary can be resolved from.

    The resolving entity is the first registered one whose columns match the
    kwargs, so every registered entity's static data, and the registry order,
    are part of the data version.
    """
    storage_options = dict(storage_options_key) or None
    sources = []
    for ename, entity_cls in _REGISTRY.items():
        entity = entity_cls(data_root=data_root, storage_options=storage_options)
        label = f"{ename}={entity_cls.__module__}.{entity_cls.__qualname__}"
        sources.append((label, entity._resolve(entity.static_path)))
    return sources


@functools.cache
@persistent("boundary", _boundary_sources)
def _cached_resolve_boundary(
    data_root: str,
    storage_options_key: tuple[tuple[str, Any], ...],
    entity_kwargs_key: tuple[tuple[str, Any], ...],
) -> tuple[bytes, str, tuple[tuple[Any, ...], ...]]:
    """Return cached boundary resolution: ``(geometry_wkb, entity_name, key_rows)``.

    All arguments must be hashable.  ``entity_kwargs`` must be converted to a
    sorted tuple of ``(key, value)`` pairs before calling this function.

    The returned triple contains:

    * **geometry_wkb** — WKB bytes of the unioned boundary geometry.
    * **entity_name** — name of the entity that defined the boundary
      (e.g. ``"mws"`` or ``"tehsil"``).
    * **key_rows** — tuple of key-value tuples for the matched rows
      (e.g. ``(("mws_id", "13_551"),)`` for a single-row result).

    Args:
        data_root (str): Resolved data root path or cloud URI.
        storage_options_key (tuple): Sorted ``storage_options`` items (hashable).
        entity_kwargs_key (tuple): Sorted ``entity_kwargs`` items (hashable).

    Returns:
        tuple: ``(geometry_wkb, entity_name, key_rows)``.

    """

    entity_kwargs: dict[str, Any] = dict(entity_kwargs_key)
    storage_options: dict[str, Any] = dict(storage_options_key)

    # A module-level function on plain entity instances, not an AoI method, so
    # functools.cache can key it on hashable arguments shared by every AoI.
    candidate: BaseEntity | None = None

    # First pass: find entity whose schema columns match the kwargs.
    for ename in _REGISTRY:
        entity_cls = _REGISTRY[ename]
        entity = entity_cls(
            data_root=data_root,
            storage_options=storage_options or None,
        )
        schema = entity.schema_profile  # uses _cached_detect — I/O only once
        if any(
            k in schema.key_cols or k in schema.extra_static_cols for k in entity_kwargs
        ):
            candidate = entity
            break

    # Fallback: entity name matches a kwarg key.
    if candidate is None:
        for ename in _REGISTRY:
            if ename in entity_kwargs:
                entity_cls = _REGISTRY[ename]
                candidate = entity_cls(
                    data_root=data_root,
                    storage_options=storage_options or None,
                )
                break

    if candidate is None:
        raise EntityValidationError(
            f"No registered entity can satisfy the filters {entity_kwargs}. "
            f"Registered entities: {sorted(_REGISTRY)}."
        )

    schema = candidate.schema_profile
    geom_col = schema.geometry_col
    static_path = candidate._resolve(candidate.static_path)

    lf = pl.scan_parquet(
        parquet_scan_path(static_path), storage_options=storage_options or None
    )
    filter_expr = build_filter_expr(
        {
            col: val
            for col, val in entity_kwargs.items()
            if col in schema.key_cols or col in schema.extra_static_cols
        },
        cached_read_schema(static_path, storage_options),
    )

    df = (
        lf.filter(filter_expr)
        .select(candidate.key_cols + [geom_col])
        .collect(engine="in-memory")
    )

    if df.is_empty():
        raise ValueError(
            f"No rows matched the filters {entity_kwargs} in {candidate.static_path!r}."
        )

    geoms = shapely.from_wkb(df[geom_col].to_numpy())
    unified = sops.unary_union(geoms) if len(geoms) > 1 else geoms[0]
    geom_wkb: bytes = shapely.to_wkb(unified)

    entity_name = _entity_name(type(candidate))
    # Serialise key DataFrame as a tuple-of-tuples for the cache return value.
    key_rows = tuple(
        tuple(row[c] for c in candidate.key_cols)
        for row in df.select(candidate.key_cols).to_dicts()
    )

    return geom_wkb, entity_name, key_rows


class AoI:
    """Area of Interest — the primary entry point for querying geospatial data.

    An ``AoI`` is two things simultaneously:

    1. **A geometry** — the resolved boundary of the named administrative unit
       (or a raw bbox / Shapely polygon), stored as :attr:`geometry`.
    2. **A collection of scoped entities** — every registered entity
       pre-filtered to instances that fall within :attr:`geometry`.  Accessed
       as attributes: ``aoi.mws``, ``aoi.village``, ``aoi.forest``, etc.

    ``AoI`` holds no data itself.  Entity attributes are lazy
    :class:`~core_lens.base.view.View` objects; no Parquet I/O occurs until a
    materialisation property (``.static``, ``.annual``, ``.sub_annual``) is
    accessed on a View.

    **Registration** must happen before any ``AoI`` is constructed::

        from core_lens import AoI
        from core_lens.entities import MWSEntity, TehsilEntity

        AoI.register(MWSEntity)
        AoI.register(TehsilEntity)

    **Initialisation** — exactly one boundary argument is required::

        aoi = AoI("data/", tehsil="Pangi", district="Chamba", state="Himachal Pradesh")
        aoi = AoI("data/", bbox=(minx, miny, maxx, maxy))
        aoi = AoI("data/", geometry=some_shapely_polygon)
        aoi = AoI("data/", village="Shiroor")
        aoi = AoI("data/", mws_id="13_551")
        aoi = AoI("data/", basin="Krishna")   # maps to the data's basin column

    Place names are matched leniently: case, spacing and small spelling
    differences are tolerated (``district="nasik"`` reads as ``"Nashik"``),
    with a ``UserWarning`` naming what each changed name was read as (see
    :attr:`place_matches`).  Use :meth:`places` to list the places a data
    root covers.

    **Entity access**::

        aoi.mws        # View — all MWS within the AoI boundary
        aoi.tehsil     # View — all tehsils within the AoI boundary
        aoi.forest     # View — plugin entity (if registered)

    Attributes:
        data_root: Resolved path to the data directory.
        geometry: Shapely polygon representing the AoI boundary.
        seasons: :class:`SeasonConfig` in effect for this AoI.

    """

    def __init__(
        self,
        data_root: str,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        geometry: "shapely.Geometry | None" = None,
        seasons: SeasonConfig | None = None,
        storage_options: dict[str, Any] | None = None,
        validate_all: bool = False,
        scope: "str | dict[str, str] | None" = None,
        **entity_kwargs: str | list[str],
    ) -> None:
        """Resolve the AoI boundary and scope all registered entities.

        Args:
            data_root (str): Path to the root data directory or cloud URI
                prefix (e.g. ``"s3://my-bucket/data"``).  Prepended to every
                relative entity path.
            bbox (tuple[float, float, float, float] | None, optional): Bounding box as ``(minx, miny, maxx, maxy)`` in WGS-84.
                Mutually exclusive with ``geometry`` and ``entity_kwargs``.
            geometry (shapely.Geometry | None, optional): Arbitrary Shapely geometry.  Used as-is.  Mutually
                exclusive with ``bbox`` and ``entity_kwargs``.
            seasons (SeasonConfig | None, optional): :class:`SeasonConfig` override.  Defaults to the library
                agronomic defaults.
            storage_options (dict[str, Any] | None, optional): Cloud credential / configuration
                options forwarded to all ``pyarrow.fs`` and ``polars.scan_parquet``
                calls.  For S3 the common keys are ``"region"``,
                ``"access_key"``, and ``"secret_key"``.  ``None`` (default)
                uses ambient credentials (env-vars / ``~/.aws/``).
            validate_all (bool, optional): When ``True``, eagerly instantiate
                and validate every registered entity at construction time,
                preserving the original fail-fast behaviour.  When ``False``
                (default), entities are built and validated lazily on first
                access — a broken entity only surfaces an error when it is
                actually used.  Use ``True`` in startup health-checks or
                long-running services where early failure is preferable.
            scope (str | dict[str, str] | None, optional): How a *named* AoI
                (``tehsil="Banka"``) selects the instances of each entity.

                * ``"attribute"`` — match the place columns (the default).
                * ``"centroid"`` — the entity's centroid lies inside the
                  resolved boundary polygon.
                * ``"area"`` — at least half of the entity's area lies inside
                  the boundary polygon.

                A string applies to every entity; a dict maps entity names to
                modes and leaves the others on their default (the entity's
                ``aoi_scope`` class attribute, else ``"attribute"``).  For
                example ``scope={"waterbody": "centroid"}`` scopes
                microwatersheds by attribute and waterbodies by polygon under
                one AoI.  Only valid with named places; ``bbox=`` and
                ``geometry=`` AoIs always scope by polygon.
            **entity_kwargs (str | list[str]): Named filter pairs that identify the boundary,
                e.g. ``tehsil="Pangi"``, ``district="Chamba"``,
                ``state="Himachal Pradesh"``, ``mws_id="13_551"``.
                ``basin="..."`` is mapped to the data's basin column
                (``ba_name``, ``basin_name`` or ``basin``).  Place values
                (state, district, tehsil, village, basin) are matched
                leniently, top-down; an unmatched name raises
                :class:`~core_lens.places.PlaceNotFoundError` listing the
                closest names.  Mutually exclusive with ``bbox`` and ``geometry``.

        Raises:
            ValueError: If no boundary argument is supplied, or if more than
                one boundary mode is used simultaneously.
            :class:`~core_lens.base.EntityValidationError`: If a boundary entity referenced in
                ``entity_kwargs`` is not registered.

        """
        # Preserve cloud URIs as-is; resolve local paths to absolute.
        data_root_str = str(data_root)
        if is_cloud_uri(data_root_str):
            self.data_root: pathlib.Path | str = data_root_str
        else:
            self.data_root = pathlib.Path(data_root_str).resolve()

        self._storage_options: dict[str, Any] = storage_options or {}
        self.seasons: SeasonConfig = seasons or _default_season_config()
        logger.info("Initializing AoI with data_root={}", redact_uri(self.data_root))

        n_modes = sum(
            [
                bbox is not None,
                geometry is not None,
                bool(entity_kwargs),
            ]
        )
        if n_modes == 0:
            raise ValueError(
                "AoI requires exactly one boundary argument: "
                "bbox=, geometry=, or entity keyword filters such as tehsil='Pangi'."
            )
        if n_modes > 1:
            raise ValueError(
                "bbox, geometry, and entity keyword filters are mutually exclusive. "
                "Provide exactly one boundary mode."
            )

        self._scope = _validate_scope(scope, named=bool(entity_kwargs))

        # Entity instances are created lazily on first access via _get_entity().
        self._entity_instances: dict[str, BaseEntity] = {}

        # Initialise boundary kwargs and lazily computed geometry.
        self._boundary_kwargs: dict[str, str | list[str]] | None = None
        self._resolved_boundary: (
            tuple[dict[str, str | list[str]], list[PlaceMatch]] | None
        ) = None
        self._geometry: shapely.Geometry | None = None

        if geometry is not None:
            self._geometry = geometry
        elif bbox is not None:
            self._geometry = _bbox_to_polygon(bbox)
        else:
            self._boundary_kwargs = entity_kwargs

        # Entity views are created lazily on demand in __getattr__.
        self._scoped: dict[str, "View"] = {}

        # Opt-in eager validation: instantiate + validate every registered
        # entity now so that a bad entity fails immediately rather than on
        # first access.  Useful for startup health-checks.
        if validate_all:
            self.validate()

    @property
    def geometry(self) -> "shapely.Geometry":
        """The resolved boundary of this AoI as a Shapely geometry."""
        if self._geometry is None:
            if self._boundary_kwargs is not None:
                self._geometry = self._resolve_named_boundary(self._boundary_filters())
            else:
                # Should not happen if initialization was correct
                raise ValueError("No boundary defined.")
        return self._geometry

    @property
    def place_matches(self) -> list[PlaceMatch]:
        """How each place name in the boundary was read.

        Empty for ``bbox=`` / ``geometry=`` AoIs.  Each
        :class:`~core_lens.places.PlaceMatch` gives the column, the name as
        given, the value matched in the data and how (``"exact"``,
        ``"case"`` or ``"fuzzy"``).  Resolving the names reads the place
        columns of one static table.

        Returns:
            list[PlaceMatch]: One entry per place value.

        """
        if self._boundary_kwargs is None:
            return []
        self._boundary_filters()
        assert self._resolved_boundary is not None
        return list(self._resolved_boundary[1])

    def _boundary_filters(self) -> dict[str, str | list[str]]:
        """Return the boundary kwargs with place names resolved (computed once)."""
        assert self._boundary_kwargs is not None
        if self._resolved_boundary is None:
            resolved, matches = _resolve_place_names(
                str(self.data_root), self._storage_options, self._boundary_kwargs
            )
            for m in matches:
                if m.how != "exact":
                    warnings.warn(
                        f"AoI: read {m.column}={m.given!r} as {m.matched!r}.",
                        UserWarning,
                        stacklevel=3,
                    )
            self._resolved_boundary = (resolved, matches)
        return self._resolved_boundary[0]

    @classmethod
    def places(
        cls,
        data_root: str | pathlib.Path,
        *,
        entity: str | None = None,
        levels: list[str] | tuple[str, ...] = DEFAULT_LEVELS,
        storage_options: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        """List the places a data root covers.

        Reads only the place columns of one registered entity's static table
        and returns each distinct combination with the number of entities in
        it::

            AoI.places("data/")
            # state | district | tehsil | ba_name | n_mws

            AoI.places("data/", levels=["state", "district"])

        Column names are those in the data (e.g. ``ba_name`` for basins), so
        values can be passed straight to ``AoI(...)``; ``basin=`` also works.
        Results are cached per process.

        Args:
            data_root (str | pathlib.Path): Data directory or cloud URI prefix.
            entity (str | None, optional): Registered entity whose static
                table to read.  Defaults to the registered entity with the
                most place columns (registration order breaks ties).
            levels (list[str] | tuple[str, ...], optional): Place levels to
                list, from ``"state"``, ``"district"``, ``"tehsil"``,
                ``"village"``, ``"basin"``.  Defaults to all but village.
                Levels missing from the data are skipped.
            storage_options (dict[str, Any] | None, optional): Cloud options.

        Returns:
            pl.DataFrame: Distinct place combinations plus an ``n_<entity>``
            count column, sorted.

        Raises:
            ValueError: If no entity is registered, ``entity`` is unknown,
                a level is unknown, or the entity has none of the levels.

        """

        root = (
            str(data_root)
            if is_cloud_uri(str(data_root))
            else str(pathlib.Path(data_root).resolve())
        )
        so = storage_options or {}

        unknown = [lv for lv in levels if lv not in PLACE_COLUMNS]
        if unknown:
            raise ValueError(
                f"AoI.places: Unknown place level(s) {unknown}. "
                f"Valid levels: {list(PLACE_COLUMNS)}."
            )

        if entity is not None:
            if entity not in _REGISTRY:
                raise ValueError(
                    f"AoI.places: entity {entity!r} is not registered. "
                    f"Registered entities: {sorted(_REGISTRY)}."
                )
            names = [entity]
        else:
            names = list(_REGISTRY)
        if not names:
            raise ValueError(
                "AoI.places: no entities are registered. Call AoI.register(...) first."
            )

        best: tuple[int, BaseEntity, str] | None = None
        for name in names:
            inst = _REGISTRY[name](data_root=root, storage_options=so or None)
            try:
                static = inst._resolve(inst.static_path)
                schema = cached_read_schema(static, so)
            except Exception:
                if entity is not None:
                    raise
                continue
            colmap = place_columns(schema)
            n = sum(1 for lv in levels if lv in colmap)
            if best is None or n > best[0]:
                best = (n, inst, static)

        if best is None or best[0] == 0:
            raise ValueError(
                f"AoI.places: no static table under {redact_uri(root)!r} has any of the place "
                f"levels {list(levels)}."
            )
        _, inst, static = best
        return place_table(
            static, so, levels=levels, count_name=f"n_{_entity_name(type(inst))}"
        )

    @property
    def current_season(self) -> str:
        """The season name for today's date under the AoI's SeasonConfig.

        Returns:
            str: ``"kharif"``, ``"rabi"``, or ``"zaid"``.

        """
        return self.seasons.season_for(date.today())

    @property
    def current_year(self) -> int:
        """The current calendar year.

        Returns:
            int: Current year as an integer.

        """
        return date.today().year

    def plot(self, overlay: "Result | None" = None) -> Any:
        """Render an interactive Lonboard map of the AoI and its entity layers.

        Args:
            overlay (Result | None, optional): An optional :class:`~core_lens.base.result.Result` to
                overlay on the map.

        Returns:
            Any: A Lonboard Map object.

        """
        with requires("viz"):
            import lonboard
        import geopandas as gpd

        layers = []

        # Base layer: single AoI boundary (one Shapely geom — GeoPandas is fine here).
        aoi_gdf = gpd.GeoDataFrame(geometry=[self.geometry], crs="EPSG:4326")
        base_layer = lonboard.PolygonLayer.from_geopandas(
            aoi_gdf,
            get_fill_color=[0, 0, 0, 0],
            get_line_color=[0, 0, 0, 255],
            line_width_min_pixels=2,
        )
        layers.append(base_layer)

        if overlay is not None:
            # We duck-type the overlay to avoid circular imports of Result
            if hasattr(overlay, "has_geometry") and not overlay.has_geometry:
                overlay = overlay.with_geometry()

            if hasattr(overlay, "entity") and hasattr(overlay, "data"):
                # --- Direct Polars → GeoArrow → Lonboard (no Shapely, no GeoPandas) ---

                geom_col = overlay.entity.geometry_col
                key_cols = (
                    list(overlay.key_cols) if hasattr(overlay, "key_cols") else []
                )
                arrow_table = _wkb_to_arrow_table(
                    overlay.df(), geom_col, extra_cols=key_cols
                )
                overlay_layer = lonboard.PolygonLayer(
                    arrow_table,
                    get_fill_color=[255, 0, 0, 100],
                    get_line_color=[255, 0, 0, 200],
                    line_width_min_pixels=1,
                )
                layers.append(overlay_layer)

        return lonboard.Map(layers=layers)

    def _get_entity(self, name: str) -> BaseEntity:
        """Instantiate, validate, and cache an entity on first access.

        Subsequent calls for the same *name* return the cached instance.
        Validation delegates to :func:`_validate_entity` which routes
        through the process-level :func:`_cached_detect` cache, so
        repeated ``AoI()`` calls against the same ``data_root`` pay no
        redundant Parquet footer reads.

        Args:
            name (str): The registered entity name (e.g. ``"mws"``).

        Returns:
            BaseEntity: The validated entity instance.

        Raises:
            KeyError: If *name* is not in :data:`_REGISTRY`.
            :class:`~core_lens.base.EntityValidationError`: If validation fails.

        """
        if name not in self._entity_instances:
            entity_cls = _REGISTRY[name]
            entity = entity_cls(
                data_root=self.data_root,
                storage_options=self._storage_options or None,
            )
            # Only validate path existence here — schema detection (parquet
            # footer reads) is deferred to first data access via schema_profile.
            _validate_entity_paths(entity, name)
            self._entity_instances[name] = entity
        return self._entity_instances[name]

    def validate(self) -> None:
        """Eagerly validate every registered entity.

        Instantiates and validates all entities in :data:`_REGISTRY` that
        have not yet been accessed.  Raises on the first failure.

        This is equivalent to the old eager-validation behaviour and is
        useful for startup health-checks in long-running services::

            aoi = AoI("data/", bbox=(...), validate_all=True)
            # or:
            aoi = AoI("data/", bbox=(...))
            aoi.validate()  # explicit call, same effect

        Raises:
            :class:`~core_lens.base.EntityValidationError`: If any registered
                entity fails validation.

        """
        for name in _REGISTRY:
            self._get_entity(name)

    def __getattr__(self, name: str) -> "View":
        """Get view by entity name.

        Resolves and caches a scoped view for a registered entity on first access.

        Args:
            name: The registered entity name (e.g. 'mws').

        Returns:
            The scoped View for the entity.

        Raises:
            AttributeError: If the entity is not registered.
        """
        # Called only when normal attribute lookup has already failed, so this
        # never shadows real attributes.  Maps entity names to their scoped Views.
        if name in _REGISTRY:
            if name not in self._scoped:
                entity = self._get_entity(name)

                mode = self._scope_for(name, entity)
                if self._boundary_kwargs is not None and mode == "attribute":
                    view = entity.where(**self._boundary_filters())
                elif mode == "area":
                    view = entity.spatial_filter(
                        geometry=self.geometry, relationship="area"
                    )
                else:
                    view = entity.spatial_filter(geometry=self.geometry)

                view._season_config = self.seasons
                self._scoped[name] = view
            return self._scoped[name]
        raise AttributeError(
            f"'AoI' object has no attribute {name!r}. "
            f"Registered entities: {sorted(_REGISTRY)}. "
            "Use AoI.register(EntityClass) to add a new entity."
        )

    def _scope_for(self, name: str, entity: BaseEntity) -> str:
        """Return how entity ``name`` is scoped: ``attribute``, ``centroid`` or ``area``."""
        if self._boundary_kwargs is None:
            return "centroid"
        if isinstance(self._scope, str):
            return self._scope
        if name in self._scope:
            return self._scope[name]
        return entity.aoi_scope or "attribute"

    def _resolve_named_boundary(
        self, entity_kwargs: dict[str, str | list[str]]
    ) -> "shapely.Geometry":
        """Resolve a set of named attribute filters to a Shapely geometry.

        Delegates to the process-level :func:`_cached_resolve_boundary` cache
        so that the expensive Parquet scan + WKB decode + ``unary_union`` is
        only paid once per unique ``(data_root, entity_kwargs)`` combination
        within a Python process.  Subsequent ``AoI()`` calls with the same
        boundary specification reconstruct the geometry from cached WKB bytes.

        Args:
            entity_kwargs (dict[str, str | list[str]]): Column–value pairs used to identify the boundary.

        Returns:
            shapely.Geometry: The union of all matching entity geometries as a Shapely object.

        Raises:
            :class:`~core_lens.base.EntityValidationError`: If no registered entity can satisfy the filters.
            ValueError: If the filters match zero rows.

        """
        logger.debug("Resolving named boundary using kwargs: {}", entity_kwargs)

        # Build hashable cache key from entity_kwargs.
        # list values are converted to tuples so they are hashable.
        kwargs_hashable: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in entity_kwargs.items()
        }
        entity_kwargs_key = tuple(sorted(kwargs_hashable.items()))
        data_root_str = str(self.data_root)
        so_key = _so_key(self._storage_options)

        # Delegate to the process-level cache.  On a cache miss this runs the
        # full scan + WKB decode + unary_union; on a hit it returns instantly.
        geom_wkb, boundary_entity_name, key_rows = _cached_resolve_boundary(
            data_root_str, so_key, entity_kwargs_key
        )

        # Reconstruct the boundary geometry from cached WKB bytes (fast).
        geometry: shapely.Geometry = shapely.from_wkb(geom_wkb)

        return geometry

    @classmethod
    def register(cls, entity_cls: type[BaseEntity]) -> None:
        """Register an entity class so it is available on all future AoI instances.

        The entity name is derived from the class name by stripping a trailing
        ``"Entity"`` suffix and lower-casing the result
        (``MWSEntity`` → ``"mws"``, ``ForestEntity`` → ``"forest"``).

        For entities with **absolute** paths, validation (file existence, key cols,
        geometry col) runs immediately at registration time.
        For entities with **relative** paths, validation is deferred until an
        :class:`AoI` is instantiated (when ``data_root`` is known).

        Args:
            entity_cls (type[BaseEntity]): A concrete subclass of
                :class:`~core_lens.base.entity.BaseEntity`.

        Raises:
            :class:`~core_lens.base.EntityValidationError`: If any validation check
                fails (absolute-path entities only at register time).

        """
        import pathlib as _pathlib

        name = _entity_name(entity_cls)
        logger.info("Registering entity class: {}", name)
        # Probe with a no-root instance to check if paths are absolute.
        probe = entity_cls()
        static = probe.static_path
        if _pathlib.Path(static).is_absolute() and not is_cloud_uri(static):
            # Absolute local path entity: validate now.
            _validate_entity(probe, name)
        # Relative path or cloud URI entity: validation deferred to AoI.__init__.
        _REGISTRY[name] = entity_cls

    @classmethod
    def deregister(cls, entity_cls: type[BaseEntity]) -> None:
        """Remove a previously registered entity.

        Primarily useful in tests where a clean registry is needed between runs.

        Args:
            entity_cls (type[BaseEntity]): The entity class to remove.

        """
        name = _entity_name(entity_cls)
        logger.info("Deregistering entity class: {}", name)
        _REGISTRY.pop(name, None)

    @classmethod
    def registered_entities(cls) -> list[str]:
        """Return the names of all currently registered entities.

        Returns:
            list[str]: A sorted list of entity name strings.

        """
        return sorted(_REGISTRY)


_SCOPE_MODES = ("attribute", "centroid", "area")


def _validate_scope(
    scope: "str | dict[str, str] | None", *, named: bool
) -> "str | dict[str, str]":
    """Check an ``AoI(scope=...)`` argument and return it (``{}`` when unset)."""
    if scope is None:
        return {}
    if not named:
        raise ValueError(
            "AoI scope= applies to named places (e.g. tehsil='Banka'); "
            "bbox= and geometry= AoIs always scope by polygon."
        )
    modes = [scope] if isinstance(scope, str) else list(scope.values())
    bad = [m for m in modes if m not in _SCOPE_MODES]
    if bad:
        raise ValueError(
            f"AoI scope: unknown mode {bad[0]!r}. Valid modes: {list(_SCOPE_MODES)}."
        )
    if isinstance(scope, dict):
        unknown = sorted(set(scope) - set(_REGISTRY))
        if unknown:
            raise ValueError(
                f"AoI scope: unknown entity {unknown[0]!r}. "
                f"Registered entities: {sorted(_REGISTRY)}."
            )
    return scope


def _resolve_place_names(
    data_root: str,
    storage_options: dict[str, Any],
    kwargs: dict[str, str | list[str]],
) -> tuple[dict[str, str | list[str]], list[PlaceMatch]]:
    """Map ``basin=`` to the data's basin column and resolve place names.

    Uses the registered entity whose static table has the most of the
    requested columns.  If none has any place column, ``kwargs`` is returned
    unchanged and resolution is left to the boundary lookup.
    """
    best: tuple[int, dict[str, str], str] | None = None
    for name in _REGISTRY:
        inst = _REGISTRY[name](
            data_root=data_root, storage_options=storage_options or None
        )
        try:
            static = inst._resolve(inst.static_path)
            schema = list(cached_read_schema(static, storage_options))
        except Exception as exc:
            logger.debug(
                "Place resolution: skipping entity {} (static unreadable: {})",
                name,
                exc,
            )
            continue
        colmap = place_columns(schema)
        keys = [
            colmap["basin"]
            if (k == "basin" and k not in schema and "basin" in colmap)
            else k
            for k in kwargs
        ]
        n = sum(1 for k in keys if k in colmap.values())
        if n and (best is None or n > best[0]):
            best = (n, colmap, static)

    if best is None:
        return dict(kwargs), []

    _, colmap, static = best
    renamed: dict[str, str | list[str]] = {}
    for k, v in kwargs.items():
        if k == "basin" and "basin" in colmap and colmap["basin"] != "basin":
            renamed[colmap["basin"]] = v
        else:
            renamed[k] = v

    levels = [lv for lv, col in colmap.items() if col in renamed]
    table = place_table(static, storage_options, levels=levels)
    resolved, matches = resolve_place_kwargs(renamed, table, colmap)
    return resolved, matches


def _bbox_to_polygon(
    bbox: tuple[float, float, float, float],
) -> "shapely.Geometry":
    minx, miny, maxx, maxy = bbox
    return sgeom.box(minx, miny, maxx, maxy)


def _validate_entity_paths(entity: BaseEntity, name: str) -> None:
    """Validate an entity's path existence only — no Parquet I/O.

    Checks that ``static_path``, ``annual_path``, and ``sub_annual_path``
    resolve to existing local files.  Schema validation (key columns,
    geometry column, geometry type) is intentionally deferred to first data
    access via :attr:`BaseEntity.schema_profile`, which routes through the
    process-level :func:`~core_lens.base.entity._cached_detect` cache.

    This is the fast variant called from :meth:`AoI._get_entity`.  Use
    :func:`_validate_entity` for the full eager check (e.g. in
    :meth:`AoI.validate` or for absolute-path entities at register time).

    Args:
        entity (BaseEntity): The entity instance to validate.
        name (str): Human-readable entity name for error messages.

    Raises:
        EntityValidationError: If any path does not exist.

    """
    # --- Static path existence check ----------------------------------------
    try:
        static = entity._resolve(entity.static_path)
    except FileNotFoundError:
        raise EntityValidationError(
            f"Entity {name!r}: static_path {entity.static_path!r} does not exist."
        )

    if not is_cloud_uri(static) and not os.path.exists(static):
        raise EntityValidationError(
            f"Entity {name!r}: static_path {static!r} does not exist."
        )

    # --- Temporal path existence checks (no schema read) --------------------
    for attr, label in [("annual_path", "annual"), ("sub_annual_path", "sub_annual")]:
        path = getattr(entity, attr)
        if path is not None:
            try:
                abs_path = entity._resolve(path)
            except FileNotFoundError:
                abs_path = None
            if abs_path is None or (
                not is_cloud_uri(abs_path) and not os.path.exists(abs_path)
            ):
                raise EntityValidationError(
                    f"Entity {name!r}: {label}_path {path!r} does not exist."
                )


def _validate_entity(entity: BaseEntity, name: str) -> None:
    """Validate an entity's paths and schema (full eager check).

    Runs path existence checks via :func:`_validate_entity_paths`, then
    triggers schema detection (Parquet footer reads) by accessing
    :attr:`BaseEntity.schema_profile`.  The result is cached by
    :func:`~core_lens.base.entity._cached_detect`, so the second call for the
    same ``data_root`` pays no I/O.

    Called by :meth:`AoI.validate` and by :meth:`AoI.register` for
    entities with absolute paths.  Normal lazy instantiation via
    :meth:`AoI._get_entity` uses the cheaper :func:`_validate_entity_paths`.

    Args:
        entity (BaseEntity): The entity instance to validate.
        name (str): Human-readable entity name for error messages.

    Raises:
        EntityValidationError: If any validation check fails.

    """
    # Fast path-only check first.
    _validate_entity_paths(entity, name)

    # --- Schema validation (key_cols, geometry_col, geometry_type) -----------
    # Accessing schema_profile triggers _cached_detect, which reads Parquet
    # footer metadata.  Subsequent calls for the same data_root are free.
    try:
        static = entity._resolve(entity.static_path)
        _ = entity.schema_profile
    except EntityValidationError:
        raise
    except Exception as exc:
        static = entity.static_path  # best-effort for the error message
        raise EntityValidationError(
            f"Entity {name!r}: could not read schema from {static!r}: {exc}"
        ) from exc
