"""Spatial helpers for in-memory index construction and geometry filtering."""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import polars as pl
import shapely
from loguru import logger

from core_lens.cache import cache_dir
from core_lens.utils.paths import (
    FileSelector,
    FileType,
    is_cloud_uri,
    path_exists,
    redact_uri,
    resolve_fs_and_path,
)
from core_lens.errors import check_columns
from core_lens.places import basin_partition_filter
from core_lens.utils.polars_utils import (
    SIDECAR_SUFFIX as _SIDECAR_SUFFIX,
    cached_read_schema,
    parquet_scan_path,
    read_parquet,
    scan_parquet,
)

# ---------------------------------------------------------------------------
# Bbox index sidecar helpers
#
# A sidecar Parquet file caches the pre-computed bounding-box index so that
# the expensive WKB-decode loop in build_bbox_index is only paid once per
# dataset (not once per process).  Subsequent runs load the index directly
# from the sidecar — no geometry decoding required.
#
# Local sidecar location:
#   Always stored in the cache directory (default ~/.cache/core_lens/) keyed on a SHA-256 hash of the
#   resolved path.  Writing inside a partitioned static directory would cause
#   directory-glob scans (<dir>/**/*.parquet) to read the sidecar back as a
#   data partition.
#
# Cloud (S3 / GCS / ABFS) sidecar:
#   Always stored in the cache directory (default ~/.cache/core_lens/) keyed on a SHA-256 hash of the URI.
#   A companion <fingerprint>.etag file records the ETag returned by the last
#   HeadObject call.  On cache hit the ETag is re-fetched (one cheap metadata
#   call) and compared; a mismatch triggers a full rebuild.  This approach
#   avoids streaming the entire GeoParquet from S3 on every cold process start.
# ---------------------------------------------------------------------------


def decode_geometries(values: Any, geometry_type: str) -> np.ndarray:
    """Decode WKB or WKT values into Shapely geometries, vectorised.

    Args:
        values (Any): Array-like of WKB bytes or WKT strings; nulls become ``None``.
        geometry_type (str): ``"wkb"`` or ``"wkt"``.

    Returns:
        np.ndarray: Object array of Shapely geometries.

    """
    geoms: np.ndarray = (
        shapely.from_wkb(values) if geometry_type == "wkb" else shapely.from_wkt(values)
    )
    return geoms


_CACHE_DIR: pathlib.Path | None = None


def _sidecar_dir() -> pathlib.Path:
    """Return the sidecar directory: ``_CACHE_DIR`` if set, else the configured cache directory."""

    return _CACHE_DIR if _CACHE_DIR is not None else cache_dir()


def _bbox_sidecar_path(static_path: str) -> pathlib.Path | None:
    """Return the ``~/.cache/core_lens/`` path for the bbox index sidecar, or ``None`` for cloud URIs.

    Always stores the sidecar in ``~/.cache/core_lens/`` (keyed on a SHA-256
    hash of the resolved path) rather than inside or next to ``static_path``,
    so partitioned directory scans (``<dir>/**/*.parquet``) never read the
    sidecar back as data.

    For cloud URIs use :func:`_cloud_sidecar_path` instead.

    Args:
        static_path (str): Local path to the static parquet file/directory.

    Returns:
        pathlib.Path | None: Sidecar path, or ``None`` if ``static_path`` is a cloud URI.

    """
    if is_cloud_uri(static_path):
        return None
    import hashlib

    resolved = str(pathlib.Path(static_path).resolve())
    fingerprint = hashlib.sha256(resolved.encode()).hexdigest()[:16]
    directory = _sidecar_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory / (fingerprint + _SIDECAR_SUFFIX)


def _cloud_sidecar_path(static_path: str) -> pathlib.Path:
    """Return the ``~/.cache/core_lens/`` sidecar path for a cloud URI.

    The path is keyed on a SHA-256 hash of the full URI so different buckets,
    prefixes, or regions never collide.  The companion ``.etag`` file (same
    stem, ``.etag`` suffix) stores the last-seen ETag for staleness detection.

    Args:
        static_path (str): Cloud URI (e.g. ``s3://bucket/prefix/``).

    Returns:
        pathlib.Path: Local cache path for the sidecar Parquet.

    """
    import hashlib

    fingerprint = hashlib.sha256(static_path.encode()).hexdigest()[:24]
    directory = _sidecar_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory / (fingerprint + _SIDECAR_SUFFIX)


def _get_cloud_etag(
    static_path: str,
    storage_options: dict[str, Any],
) -> str | None:
    """Return the ETag (or size-based fingerprint) for a cloud object, or ``None``.

    Performs a single metadata call (``HeadObject`` on S3) — no data is
    transferred.  The ETag is used as the staleness key for the cloud bbox
    sidecar: if the ETag matches the stored value the sidecar is fresh.

    Falls back to the object size when the ETag is not exposed by the
    filesystem implementation, and returns ``None`` on any error so the caller
    can safely skip the cache.

    Args:
        static_path (str): Cloud URI to the static GeoParquet file or directory.
        storage_options (dict[str, Any]): Cloud credential / configuration options.

    Returns:
        str | None: An opaque fingerprint string, or ``None`` on failure.

    """
    try:
        fs, arrow_path = resolve_fs_and_path(static_path)
        # For a directory (partitioned dataset) inspect the first child file.
        info = fs.get_file_info(arrow_path)
        if info.type == FileType.Directory:
            selector = FileSelector(arrow_path, recursive=False)
            children = fs.get_file_info(selector)
            parquet_children = [c for c in children if c.base_name.endswith(".parquet")]
            if not parquet_children:
                return None
            info = parquet_children[0]

        # pyarrow S3FileSystem exposes etag via the metadata dict.
        if hasattr(info, "metadata") and info.metadata:
            etag = info.metadata.get("ETag") or info.metadata.get("etag")
            if etag:
                return str(etag)

        # Fallback: use mtime + size as a combined fingerprint.
        if info.size is not None and info.size > 0:
            mtime = getattr(info, "mtime", None)
            return f"{info.size}-{mtime}"

        return None
    except Exception as exc:
        logger.debug(
            "_get_cloud_etag: could not fetch ETag for {!r}: {}",
            redact_uri(static_path),
            exc,
        )
        return None


def _read_cloud_bbox_sidecar(
    sidecar: pathlib.Path,
    etag: str,
) -> pl.DataFrame | None:
    """Read the cloud bbox sidecar if it exists and its stored ETag matches *etag*.

    Args:
        sidecar (pathlib.Path): Local cache path returned by :func:`_cloud_sidecar_path`.
        etag (str): Current ETag / fingerprint of the remote object.

    Returns:
        pl.DataFrame | None: Cached index DataFrame, or ``None`` if absent or stale.

    """
    etag_file = sidecar.with_suffix(".etag")
    if not sidecar.exists() or not etag_file.exists():
        return None
    try:
        stored_etag = etag_file.read_text(encoding="utf-8").strip()
        if stored_etag != etag:
            logger.debug(
                "Cloud bbox sidecar {} is stale (ETag mismatch), rebuilding.",
                sidecar,
            )
            return None
        logger.debug("Loading cloud bbox index from sidecar: {}", sidecar)
        return pl.read_parquet(str(sidecar))
    except Exception as exc:
        logger.warning("Failed to read cloud bbox sidecar {}: {}", sidecar, exc)
        return None


def _write_cloud_bbox_sidecar(
    df: pl.DataFrame,
    sidecar: pathlib.Path,
    etag: str,
) -> None:
    """Persist ``df`` and ``etag`` to the cloud bbox sidecar, silently ignoring errors.

    Args:
        df (pl.DataFrame): The bbox index DataFrame to persist.
        sidecar (pathlib.Path): Destination path for the Parquet sidecar.
        etag (str): ETag / fingerprint to store alongside the sidecar.

    """
    try:
        sidecar.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        df.write_parquet(str(sidecar))
        sidecar.with_suffix(".etag").write_text(etag, encoding="utf-8")
        logger.debug("Wrote cloud bbox index sidecar: {}", sidecar)
    except Exception as exc:
        logger.debug("Could not write cloud bbox index sidecar {}: {}", sidecar, exc)


def _read_bbox_sidecar(sidecar: pathlib.Path, static_path: str) -> pl.DataFrame | None:
    """Read the sidecar if it exists and is newer than the static data.

    Args:
        sidecar (pathlib.Path): Candidate sidecar path.
        static_path (str): Absolute local path to the static parquet file/directory.

    Returns:
        pl.DataFrame | None: The cached index, or ``None`` if the sidecar is
        absent or stale.

    """
    if not sidecar.exists():
        return None
    try:
        static_mtime = pathlib.Path(static_path).stat().st_mtime
        sidecar_mtime = sidecar.stat().st_mtime
        if sidecar_mtime < static_mtime:
            logger.debug(
                "Bbox sidecar {} is stale (older than {}), rebuilding.",
                sidecar,
                static_path,
            )
            return None
        logger.debug("Loading bbox index from sidecar: {}", sidecar)
        return pl.read_parquet(str(sidecar))
    except Exception as exc:
        logger.warning("Failed to read bbox sidecar {}: {}", sidecar, exc)
        return None


def _write_bbox_sidecar(df: pl.DataFrame, sidecar: pathlib.Path) -> None:
    """Write ``df`` to the sidecar file, silently ignoring any write errors.

    Args:
        df (pl.DataFrame): The bbox index DataFrame to persist.
        sidecar (pathlib.Path): Destination sidecar path.

    """
    try:
        sidecar.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        df.write_parquet(str(sidecar))
        logger.debug("Wrote bbox index sidecar: {}", sidecar)
    except Exception as exc:
        logger.debug("Could not write bbox index sidecar {}: {}", sidecar, exc)


def resolve_path(path: str) -> str:
    """Return an absolute path or cloud URI string, resolving local relative paths against cwd.

    Args:
        path (str): A filesystem path (absolute or relative) or cloud URI.

    Returns:
        str: An absolute path string or cloud URI.

    Raises:
        FileNotFoundError: If the resolved local path does not exist.

    """
    if is_cloud_uri(path):
        return path
    p = pathlib.Path(path)
    if not p.is_absolute():
        p = pathlib.Path.cwd() / p
    resolved = str(p)
    if not path_exists(resolved):
        raise FileNotFoundError(
            f"Entity path {path!r} (resolved to {resolved!r}) does not exist. "
            "Provide an absolute path or ensure the file exists relative to "
            "the current working directory."
        )
    return resolved


def build_bbox_index(
    static_path: str,
    key_cols: list[str],
    bbox_cols: tuple[str, str, str, str] | None,
    geometry_col: str,
    geometry_type: str,
    storage_options: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Build the in-memory ``(key_cols..., minx, miny, maxx, maxy)`` index.

    Reads the static GeoParquet file using only the key and spatial columns —
    no attribute data is pulled into memory.  If pre-computed bbox columns are
    present in the file they are read directly; otherwise the geometry column
    is decoded and bounds are computed via Shapely.

    Args:
        static_path (str): Absolute path or cloud URI to the static GeoParquet file.
        key_cols (list[str]): Column name(s) that form the entity's unique key.
        bbox_cols (tuple[str, str, str, str] | None): Four-column ``(minx, miny, maxx, maxy)`` tuple if the
            static file carries pre-computed bounding boxes, otherwise ``None``.
        geometry_col (str): Name of the geometry column.
        geometry_type (str): One of ``"wkb"``, ``"wkt"``, or ``"latlon"``.
        storage_options (dict[str, Any] | None, optional): Cloud credential / configuration
            options forwarded to ``pyarrow.fs`` and ``polars.read_parquet``.
            ``None`` uses ambient credentials.

    Returns:
        pl.DataFrame: A ``pl.DataFrame`` with columns ``(*key_cols, minx, miny, maxx, maxy)``.

    """
    _so = storage_options or {}
    if bbox_cols is not None:
        logger.debug("Using pre-computed bbox columns: {}", bbox_cols)
        base_bbox_cols = list(dict.fromkeys(c.split(".")[0] for c in bbox_cols))
        cols_to_read = key_cols + base_bbox_cols
        df = read_parquet(
            static_path, columns=cols_to_read, storage_options=_so or None
        )
        minx_col, miny_col, maxx_col, maxy_col = bbox_cols

        for alias, col_path in zip(
            ["minx", "miny", "maxx", "maxy"],
            [minx_col, miny_col, maxx_col, maxy_col],
        ):
            parts = col_path.split(".")
            if len(parts) == 1:
                df = df.rename({col_path: alias})
            else:
                expr = pl.col(parts[0])
                for p in parts[1:]:
                    expr = expr.struct.field(p)
                df = df.with_columns(expr.alias(alias))

        return df.select(key_cols + ["minx", "miny", "maxx", "maxy"])

    cols_to_read = key_cols + [geometry_col]
    if geometry_type == "latlon":
        # For latlon, bbox_cols must be set — this path should not be reached.
        raise ValueError(
            "geometry_type='latlon' requires bbox_cols to be declared on the entity. "
            + "Cannot compute bounds from separate lat/lon columns without bbox hints."
        )

    # --- Sidecar fast path ---------------------------------------------------
    # Check for a pre-built index sidecar before doing the expensive WKB loop.
    # Local paths use mtime-based invalidation; cloud URIs use ETag.
    sidecar: pathlib.Path | None = None
    cloud_etag: str | None = None
    if is_cloud_uri(static_path):
        # One cheap HeadObject call to get the ETag — no data transferred.
        cloud_etag = _get_cloud_etag(static_path, _so)
        if cloud_etag is not None:
            sidecar = _cloud_sidecar_path(static_path)
            cached = _read_cloud_bbox_sidecar(sidecar, cloud_etag)
            if cached is not None:
                return cached
    else:
        sidecar = _bbox_sidecar_path(static_path)
        if sidecar is not None:
            cached = _read_bbox_sidecar(sidecar, static_path)
            if cached is not None:
                return cached

    logger.debug(
        "No pre-computed bbox found in {}; falling back to Shapely decoding",
        static_path,
    )

    # Resolve filesystem for cloud paths so pyarrow.dataset can open the file.
    fs, arrow_path = resolve_fs_and_path(static_path)
    # Imported here, not at module level: pyarrow.dataset loads pandas, about
    # a third of `import core_lens`, and only this function needs it.
    import pyarrow.dataset as ds

    dataset = ds.dataset(arrow_path, filesystem=fs)  # type: ignore[no-untyped-call]
    chunks = []

    for batch in dataset.to_batches(columns=cols_to_read, batch_size=25_000):
        batch_df = pl.from_arrow(batch)
        assert isinstance(batch_df, pl.DataFrame)

        geom_array = batch_df.get_column(geometry_col).to_numpy()

        geoms = decode_geometries(geom_array, geometry_type)

        if len(geoms) > 0:
            bnds = shapely.bounds(geoms)
            chunk = batch_df.select(key_cols).with_columns(
                pl.Series("minx", bnds[:, 0], dtype=pl.Float64),
                pl.Series("miny", bnds[:, 1], dtype=pl.Float64),
                pl.Series("maxx", bnds[:, 2], dtype=pl.Float64),
                pl.Series("maxy", bnds[:, 3], dtype=pl.Float64),
            )
            chunks.append(chunk)

    if chunks:
        result = pl.concat(chunks)
    else:
        empty_df = read_parquet(
            static_path, columns=key_cols, storage_options=_so or None
        )
        result = empty_df.with_columns(
            pl.Series("minx", [], dtype=pl.Float64),
            pl.Series("miny", [], dtype=pl.Float64),
            pl.Series("maxx", [], dtype=pl.Float64),
            pl.Series("maxy", [], dtype=pl.Float64),
        )

    # Persist the sidecar for future runs (errors silenced in both helpers).
    if sidecar is not None:
        if cloud_etag is not None:
            # Cloud path — store alongside the ETag fingerprint.
            _write_cloud_bbox_sidecar(result, sidecar, cloud_etag)
        else:
            # Local path — plain mtime-checked sidecar.
            _write_bbox_sidecar(result, sidecar)

    return result


def bbox_intersects_geometry(
    index_df: pl.DataFrame,
    geometry: "shapely.Geometry",
) -> pl.DataFrame:
    """Return the index rows whose bounding box overlaps ``geometry``'s bounds.

    This is a fast rectangular pre-filter in pure Polars — no STRtree.  It
    returns a superset of the exact result, which is then refined by
    :func:`exact_spatial_filter`.

    Args:
        index_df (pl.DataFrame): The in-memory index DataFrame with ``minx, miny, maxx, maxy``
            columns produced by :func:`build_bbox_index`.
        geometry (shapely.Geometry): Any Shapely geometry representing the area of interest.

    Returns:
        pl.DataFrame: The subset of ``index_df`` whose rows overlap the geometry bounds.

    """
    gminx, gminy, gmaxx, gmaxy = geometry.bounds  # type: ignore[attr-defined]
    return index_df.filter(
        (pl.col("maxx") >= gminx)
        & (pl.col("minx") <= gmaxx)
        & (pl.col("maxy") >= gminy)
        & (pl.col("miny") <= gmaxy)
    )


def exact_spatial_filter(
    candidates: pl.DataFrame,
    static_path: str,
    key_cols: list[str],
    geometry_col: str,
    geometry_type: str,
    aoi_geometry: "shapely.Geometry",
    relationship: str = "centroid",
    threshold: float = 0.5,
    storage_options: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Refine a bbox candidate set to rows that match ``aoi_geometry``.

    Reads only the key and geometry columns for the candidate rows, decodes
    each geometry, and tests for the requested spatial relationship.

    Args:
        candidates (pl.DataFrame): The DataFrame from :func:`bbox_intersects_geometry` —
            only the key columns are used here; the bbox columns are ignored.
        static_path (str): Absolute path or cloud URI to the static GeoParquet file.
        key_cols (list[str]): Column name(s) that form the entity's unique key.
        geometry_col (str): Name of the geometry column in the static file.
        geometry_type (str): One of ``"wkb"`` or ``"wkt"``.
        aoi_geometry (shapely.Geometry): The Area of Interest geometry to test against.
        relationship (str, optional): Spatial relationship mode.

            * ``"centroid"`` (default) — entity centroid must lie **within**
              ``aoi_geometry``.
            * ``"area"`` — fraction of the entity's area covered by the
              intersection must exceed ``threshold``.

        threshold (float, optional): Minimum intersection-to-entity area ratio used in
            ``"area"`` mode.  Ignored in ``"centroid"`` mode.  Default 0.5.
        storage_options (dict[str, Any] | None, optional): Cloud credential /
            configuration options forwarded to ``pl.scan_parquet``.  Required
            when ``static_path`` is a cloud URI; ``None`` uses ambient
            credentials.

    Returns:
        pl.DataFrame: A ``pl.DataFrame`` containing only the key columns for entities that
        satisfy the spatial relationship.

    Raises:
        ValueError: If ``relationship`` is not one of the valid options.

    """
    logger.debug(
        "Refining {} candidates with exact spatial filter (relationship='{}')",
        len(candidates),
        relationship,
    )

    if relationship not in ("centroid", "area"):
        raise ValueError(
            f"exact_spatial_filter: Unknown relationship={relationship!r}. "
            "Valid options: 'centroid', 'area'."
        )

    if candidates.is_empty():
        return candidates.select(key_cols)

    # Build a lazy scan and push down an inner join to load only required geometries.
    _so = storage_options or {}
    full_df = (
        pl.scan_parquet(
            parquet_scan_path(static_path),
            storage_options=_so or None,
        )
        .select(key_cols + [geometry_col])
        .join(
            candidates.select(key_cols).lazy(),
            on=key_cols,
            how="semi",
            maintain_order="left",
        )
        .collect(engine="in-memory")
    )

    geom_array = full_df[geometry_col].to_numpy()
    geoms = decode_geometries(geom_array, geometry_type)

    if relationship == "centroid":
        # Centroid mode: entity centroid must lie within the AoI geometry.
        # STRtree is overkill for a single-query containment test — building
        # the tree costs O(n log n) with no payoff when there is only one query
        # geometry.  Vectorised shapely ops stay in C and avoid the overhead.
        centroids = shapely.centroid(geoms)  # vectorised, C-level
        mask = shapely.contains(aoi_geometry, centroids)  # vectorised bool array
        hit_indices = np.where(mask)[0].tolist()

    else:  # area mode
        # Area mode: intersection area / entity area >= threshold.
        # Vectorise: compute all areas and intersections in C via numpy arrays.
        tree = shapely.STRtree(geoms)
        intersect_idx = np.asarray(
            tree.query(aoi_geometry, predicate="intersects"), dtype=np.intp
        )
        if len(intersect_idx) == 0:
            hit_indices = []
        else:
            candidate_geoms = geoms[intersect_idx]
            entity_areas = shapely.area(candidate_geoms)  # vectorised
            valid = entity_areas > 0
            if not valid.any():
                hit_indices = []
            else:
                inter_geoms = shapely.intersection(
                    candidate_geoms[valid], aoi_geometry
                )  # vectorised
                inter_areas = shapely.area(inter_geoms)  # vectorised
                ratios = inter_areas / entity_areas[valid]
                hit_indices = intersect_idx[valid][ratios >= threshold].tolist()

    del geoms  # free all decoded Shapely geometries before assembling result

    matched: pl.DataFrame = full_df[hit_indices].select(key_cols)
    return matched


def execute_spatial_join(
    primary_df: pl.DataFrame,
    primary_key_cols: list[str],
    primary_geom_col: str,
    primary_geom_type: str,
    other_entity: Any,
    agg: dict[str, str | tuple[str, str]],
    other_entity_name: str,
    other_keys: pl.DataFrame | pl.LazyFrame | None = None,
    time_resolution: str | None = None,
    primary_time_col: str | None = None,
) -> pl.DataFrame:
    """Materialise a cross-entity spatial join and return enriched DataFrame.

    For each entity in ``primary_df``, finds the overlapping entities in
    ``other_entity`` and aggregates the requested columns.  Result columns are
    named ``{other_entity_name}_{column_name}`` to avoid clashes.

    Each entry in ``agg`` can be either:

    * A plain string aggregation (column assumed to be in the static file)::

        agg={"district": "first", "count": "count"}

    * A ``(aggregation, resolution)`` tuple to pull the column from the
      annual or sub_annual file of the other entity::

        agg={"kharif": ("mean", "annual"), "ndvi": ("mean", "sub_annual")}

      Valid resolution strings: ``"static"``, ``"annual"``, ``"sub_annual"``.

    The geometry match is always performed against the static file (geometry
    lives there).  For temporal resolutions the matched keys are used to
    filter the appropriate file before aggregation — no geometry I/O overhead.
    A temporal column is reduced twice with the same function: over each
    other entity's time steps, then across the entities that intersect the
    primary one (``("max", "annual")`` is the largest per-entity maximum).

    When ``primary_df`` is temporal (``time_resolution`` ``"annual"`` or
    ``"sub_annual"``), temporal columns are joined over time.  A column of the
    *same* resolution is matched on the value of ``primary_time_col``.  A
    column of the *other* temporal resolution is matched on the calendar year:
    an annual result gets the aggregate of that year's sub-annual rows, and
    every sub-annual row gets the annual value of its year.  On a static
    result, temporal columns are reduced over all time steps.

    Nulls and NaNs are ignored; an aggregation over no values is null, and a
    primary entity that intersects nothing gets nulls in every column,
    ``count`` included.  ``first`` takes the first non-null value in the
    other entity's file order.

    Args:
        primary_df (pl.DataFrame): The primary entity DataFrame (must contain
            ``primary_geom_col`` unless geometry is in a separate column).
        primary_key_cols (list[str]): Key column(s) of the primary entity.
        primary_geom_col (str): Name of the WKB geometry column in ``primary_df``.
        primary_geom_type (str): Geometry encoding — ``"wkb"`` or ``"wkt"``.
        other_entity (BaseEntity): A :class:`~core_lens.base.entity.BaseEntity` instance
            to join against.
        agg (dict[str, str | tuple[str, str]]): Mapping of column to aggregation.
            Each value is either a plain aggregation string (``"count"``,
            ``"mean"``, ``"sum"``, ``"min"``, ``"max"``, ``"area"``, ``"first"``)
            or a ``(aggregation, resolution)`` tuple when the column lives in a
            temporal file.
        other_entity_name (str): Used to prefix result column names.
        other_keys (pl.DataFrame | pl.LazyFrame | None, optional): Keys of the
            other entity's instances to join against, e.g. an AoI's scoped
            waterbodies.  ``None`` joins against every instance in the
            bounding box of the primary geometries.
        time_resolution (str | None, optional): Resolution of ``primary_df``:
            ``"annual"``, ``"sub_annual"`` or ``None`` for static.
        primary_time_col (str | None, optional): Time column of ``primary_df``
            that temporal columns are joined on.  When ``None``, they are
            reduced over all time steps.

    Returns:
        pl.DataFrame: ``primary_df`` with additional columns
        ``{other_entity_name}_{col}`` appended for each ``agg`` entry.

    """
    logger.info(
        "Starting execute_spatial_join for other_entity_name={}", other_entity_name
    )

    # Decode primary geometries first so we can bound the other entity read.
    if primary_geom_col not in primary_df.columns:
        raise ValueError(
            f"execute_spatial_join: geometry column {primary_geom_col!r} not found "
            "in primary DataFrame.  Materialise static resolution or call "
            "with_geometry() first."
        )

    # Temporal results repeat each entity once per time step. The spatial
    # work is done once per entity and joined back on the key, so the output
    # keeps exactly the rows of primary_df.
    primary_entities = primary_df.select(primary_key_cols + [primary_geom_col]).unique(
        subset=primary_key_cols, keep="first", maintain_order=True
    )

    primary_geom_array = primary_entities[primary_geom_col].to_numpy()
    primary_geoms = decode_geometries(primary_geom_array, primary_geom_type)

    if len(primary_geoms) == 0:
        logger.debug("execute_spatial_join: primary_df is empty; returning early.")
        for col in agg.keys():
            primary_df = primary_df.with_columns(
                pl.lit(None).alias(f"{other_entity_name}_{col}")
            )
        return primary_df

    # Compute bounding box of all primary geometries
    bnds = shapely.bounds(primary_geoms)
    valid_bnds = bnds[~np.isnan(bnds).any(axis=1)]
    if len(valid_bnds) > 0:
        minx, miny, maxx, maxy = (
            valid_bnds[:, 0].min(),
            valid_bnds[:, 1].min(),
            valid_bnds[:, 2].max(),
            valid_bnds[:, 3].max(),
        )
        primary_total_box = shapely.box(minx, miny, maxx, maxy)
    else:
        primary_total_box = None

    other_profile = other_entity.schema_profile
    other_static = other_entity._resolve(other_entity.static_path)
    other_geom_col = other_profile.geometry_col
    other_geom_type = other_profile.geometry_type
    other_key_cols = other_entity.key_cols
    other_so = getattr(other_entity, "_storage_options", None) or {}

    # Normalise agg values: bare strings are treated as (fn, "static").
    # Split by resolution so each file is read at most once.
    _normalised: dict[str, tuple[str, str]] = {
        col: (val if isinstance(val, tuple) else (val, "static"))
        for col, val in agg.items()
    }

    # Columns that need to come from static (geometry + static agg cols).
    static_agg_col_names = [
        c
        for c, (fn, res) in _normalised.items()
        if res == "static" and c not in ("count", "area")
    ]
    # Columns split by temporal resolution.
    annual_agg_col_names = [
        c for c, (fn, res) in _normalised.items() if res == "annual"
    ]
    sub_annual_agg_col_names = [
        c for c, (fn, res) in _normalised.items() if res == "sub_annual"
    ]

    static_cols = list(
        dict.fromkeys(other_key_cols + [other_geom_col] + static_agg_col_names)
    )

    if (
        primary_total_box is not None
        and getattr(other_entity, "_index", None) is not None
    ):
        # Pre-filter other_entity using its in-memory bounding box index
        candidates = bbox_intersects_geometry(other_entity._index, primary_total_box)
        candidates = _restrict_to_keys(candidates, other_keys, other_key_cols)
        if candidates.is_empty():
            other_df = pl.DataFrame(schema={c: pl.String for c in static_cols})
        else:
            other_lf = scan_parquet(other_static, storage_options=other_so or None)
            # Skip row groups away from the candidates (the files are spatially
            # sorted); a key semi-join alone would read every geometry.
            bbox_pred = bbox_predicate(other_profile.bbox_cols, candidates)
            if bbox_pred is not None:
                other_lf = other_lf.filter(bbox_pred)
            other_df = (
                other_lf.select(static_cols)
                .join(
                    candidates.select(other_key_cols).lazy(),
                    on=other_key_cols,
                    how="semi",
                    maintain_order="left",
                )
                .collect(engine="in-memory")
            )
    else:
        other_df = _restrict_to_keys(
            read_parquet(
                other_static,
                columns=static_cols,
                storage_options=other_so or None,
            ),
            other_keys,
            other_key_cols,
        )

    # Temporal agg columns are read only for the candidate keys and reduced
    # before the geometry match: to one row per other entity, or per other
    # entity and time step when the primary rows have a time to match on.
    other_time_cols = {
        "annual": other_profile.annual_time_col,
        "sub_annual": other_profile.sub_annual_time_col,
    }
    primary_is_temporal = (
        time_resolution in other_time_cols
        and primary_time_col is not None
        and primary_time_col in primary_df.columns
    )
    # Both temporal resolutions are matched over time, whichever one the primary
    # has. Mixed joins (sub-annual onto annual, or the reverse) used to be reduced
    # over all years, which gave every year of an entity the same value, so their
    # results differ from those of earlier versions.
    per_time_cols = {
        res: names
        for res, names in (
            ("annual", annual_agg_col_names),
            ("sub_annual", sub_annual_agg_col_names),
        )
        if primary_is_temporal and names and other_time_cols[res] is not None
    }
    per_time_names = {c for names in per_time_cols.values() for c in names}

    def _load_temporal_cols(
        path: str | None,
        col_names: list[str],
        time_col: str | None = None,
        by_year: bool = False,
    ) -> pl.DataFrame | None:
        """Read *col_names* for the candidate keys; None if not requested.

        One row per key, or per key and time step (column ``_t``) when
        ``time_col`` is given; ``by_year`` makes the step a calendar year.
        """
        if not col_names or path is None or other_df.is_empty():
            return None
        resolved = other_entity._resolve(path)
        file_schema = cached_read_schema(resolved, other_so or None)
        check_columns(
            [*col_names, *([time_col] if time_col is not None else [])],
            list(file_schema),
            "spatial_join",
            where=f"{other_entity_name!r} data at {resolved!r}",
        )
        group_cols = list(other_key_cols)
        needed: list[str | pl.Expr] = list(dict.fromkeys(other_key_cols + col_names))
        if time_col is not None:
            group_cols.append("_t")
            step = (
                _calendar_year(time_col, file_schema[time_col])
                if by_year
                else pl.col(time_col)
            )
            needed.append(step.alias("_t"))
        lf = scan_parquet(resolved, storage_options=other_so or None)
        basin_expr = basin_partition_filter(
            other_static,
            resolved,
            other_key_cols,
            other_df.select(other_key_cols),
            other_so or None,
        )
        if basin_expr is not None:
            lf = lf.filter(basin_expr)
        lf = lf.select(needed)
        lf = lf.join(
            other_df.select(other_key_cols).lazy(), on=other_key_cols, how="semi"
        )
        return (
            lf.group_by(group_cols)
            .agg(
                _reduce(
                    pl.col(c),
                    fn if (fn := _normalised[c][0]) in _REDUCERS else "first",
                ).alias(c)
                for c in col_names
            )
            .collect(engine="in-memory")
        )

    temporal_by_time: dict[str, pl.DataFrame | None] = {}
    for res, path, names in (
        ("annual", other_entity.annual_path, annual_agg_col_names),
        ("sub_annual", other_entity.sub_annual_path, sub_annual_agg_col_names),
    ):
        if res in per_time_cols:
            temporal_by_time[res] = _load_temporal_cols(
                path, names, other_time_cols[res], by_year=res != time_resolution
            )
            continue
        temporal = _load_temporal_cols(path, names)
        if temporal is not None:
            other_df = other_df.join(
                temporal, on=other_key_cols, how="left", maintain_order="left"
            )

    if other_df.is_empty():
        other_geoms = np.array([])
        other_tree = shapely.STRtree([])
    else:
        other_geom_array = other_df[other_geom_col].to_numpy()
        other_geoms = decode_geometries(other_geom_array, other_geom_type)
        other_tree = shapely.STRtree(other_geoms)

    # One row per intersecting (primary, other) pair; every aggregation is a
    # group_by over these pairs instead of a Python loop per primary entity.
    p_idx, o_idx = other_tree.query(primary_geoms, predicate="intersects")
    pairs = pl.DataFrame(
        {"_p": p_idx.astype(np.int64), "_o": o_idx.astype(np.int64)}
    ).sort("_p", "_o")
    pair_idx = pairs
    p_idx, o_idx = pairs["_p"].to_numpy(), pairs["_o"].to_numpy()
    if any(_normalised[c][0] == "area" for c in agg):
        pairs = pairs.with_columns(
            pl.Series(
                "_area",
                shapely.area(
                    shapely.intersection(primary_geoms[p_idx], other_geoms[o_idx])
                ),
                dtype=pl.Float64,
            )
        )
    value_cols = [
        c for c in agg if c not in ("count", "area") and c in other_df.columns
    ]
    if value_cols:
        pairs = pairs.join(
            other_df.select(value_cols)
            .with_row_index("_o")
            .with_columns(pl.col("_o").cast(pl.Int64)),
            on="_o",
            how="left",
            maintain_order="left",
        )

    def _outer_expr(col: str, schema: pl.Schema) -> pl.Expr:
        """Aggregate ``col`` across the other entities matched to one primary."""
        fn = _normalised[col][0]
        if fn == "count":
            expr = pl.len().cast(pl.Int64)
        elif fn == "area":
            expr = pl.col("_area").sum()
        elif col in schema and fn in _REDUCERS:
            values = pl.col(col)
            if schema[col].is_float():
                values = values.fill_nan(None)
            expr = _reduce(values, fn)
            if fn != "first" and schema[col].is_numeric():
                expr = expr.cast(pl.Float64)
        else:
            expr = pl.lit(None)
        return expr.alias(f"{other_entity_name}_{col}")

    value_cols = [c for c in value_cols if c not in per_time_names]
    exprs = [_outer_expr(col, pairs.schema) for col in agg if col not in per_time_names]

    grouped = pairs.group_by("_p", maintain_order=True).agg(exprs)
    join_df = (
        primary_entities.select(primary_key_cols)
        .with_row_index("_p")
        .with_columns(pl.col("_p").cast(pl.Int64))
        .join(grouped, on="_p", how="left", maintain_order="left")
        .drop("_p")
    )
    out = primary_df.join(
        join_df.select(
            [c for c in join_df.columns if c not in primary_df.columns]
            + primary_key_cols
        ),
        on=primary_key_cols,
        how="left",
        maintain_order="left",
    )

    for res, names in per_time_cols.items():
        assert primary_time_col is not None  # primary_is_temporal implies it
        join_col = primary_time_col
        if res != time_resolution:
            join_col = "__join_year"
            out = out.with_columns(
                _calendar_year(primary_time_col, out.schema[primary_time_col]).alias(
                    join_col
                )
            )
        out = _join_per_time(
            out,
            pair_idx,
            other_df,
            temporal_by_time[res],
            primary_entities,
            primary_key_cols,
            other_key_cols,
            join_col,
            names,
            _outer_expr,
            other_entity_name,
        )
        if res != time_resolution:
            out = out.drop(join_col)
    return out


_BBOX_PAD = 1e-6  # degrees; covers float32 rounding of stored bbox columns


def bbox_predicate(
    bbox_cols: tuple[str, str, str, str] | None, bounds: pl.DataFrame
) -> pl.Expr | None:
    """Return a filter on the stored bbox columns that keeps rows near ``bounds``.

    Static GeoParquet files are sorted spatially, so a filter on the per-row
    bounding box lets Parquet row-group statistics skip every row group away
    from the area of interest.  A filter on the key column cannot: key ranges
    per row group are wide, so every row group, geometry included, is read.

    Args:
        bbox_cols (tuple[str, str, str, str] | None): ``(minx, miny, maxx, maxy)``
            column paths of the entity; a ``"bbox.xmin"`` path names a struct field.
        bounds (pl.DataFrame): Rows with ``minx, miny, maxx, maxy`` columns, such
            as the bbox index; their envelope is the area to keep.

    Returns:
        pl.Expr | None: The overlap filter, or ``None`` when the entity has no
        bbox columns or the envelope is unknown (no pruning, still correct).

    """
    if bbox_cols is None or bounds.is_empty():
        return None
    env = bounds.select(
        pl.col("minx").min(),
        pl.col("miny").min(),
        pl.col("maxx").max(),
        pl.col("maxy").max(),
    ).row(0)
    if any(v is None or v != v for v in env):
        return None
    lo_x, lo_y, hi_x, hi_y = env

    def col(path: str) -> pl.Expr:
        first, *fields = path.split(".")
        expr = pl.col(first)
        for f in fields:
            expr = expr.struct.field(f)
        return expr

    c_minx, c_miny, c_maxx, c_maxy = (col(c) for c in bbox_cols)
    pred: pl.Expr = (
        (c_maxx >= lo_x - _BBOX_PAD)
        & (c_minx <= hi_x + _BBOX_PAD)
        & (c_maxy >= lo_y - _BBOX_PAD)
        & (c_miny <= hi_y + _BBOX_PAD)
    )
    return pred


def scan_geometry_for_keys(entity: Any, keys: pl.DataFrame) -> pl.LazyFrame:
    """Scan ``entity``'s key and geometry columns for the rows named by ``keys``.

    The scan is first narrowed by the entity's bbox columns, using the
    envelope of ``keys`` from the in-memory index, so only the row groups
    around those entities are read; the key semi-join then picks the rows.

    Args:
        entity (BaseEntity): The entity whose static file is read.
        keys (pl.DataFrame): Key column(s) of the wanted rows.

    Returns:
        pl.LazyFrame: ``(*key_cols, geometry)`` for those keys.

    """
    profile = entity.schema_profile
    key_cols = list(entity.key_cols)
    lf = scan_parquet(
        entity._resolve(entity.static_path),
        storage_options=getattr(entity, "_storage_options", None) or None,
    )
    if profile.bbox_cols is not None and not keys.is_empty():
        wanted = _restrict_to_keys(entity._index, keys, key_cols)
        pred = bbox_predicate(profile.bbox_cols, wanted)
        if pred is not None:
            lf = lf.filter(pred)
    return lf.select(key_cols + [profile.geometry_col]).join(
        keys.select(key_cols).lazy(), on=key_cols, how="semi", maintain_order="left"
    )


def _restrict_to_keys(
    df: pl.DataFrame,
    keys: pl.DataFrame | pl.LazyFrame | None,
    key_cols: list[str],
) -> pl.DataFrame:
    """Keep only the rows of ``df`` whose key is in ``keys`` (all rows if ``None``)."""
    if keys is None:
        return df
    kv = keys.select(key_cols)
    kv = kv.collect(engine="in-memory") if isinstance(kv, pl.LazyFrame) else kv
    kv = kv.with_columns(
        pl.col(c).cast(df.schema[c]) for c in key_cols if c in df.schema
    )
    return df.join(kv, on=key_cols, how="semi", maintain_order="left")


def _calendar_year(col: str, dtype: pl.DataType) -> pl.Expr:
    """Return the calendar year of a time column as ``Int32``.

    Args:
        col (str): Name of the time column.
        dtype (pl.DataType): Its dtype: a date or datetime, an integer year, or
            a string that starts with the four-digit year.

    Returns:
        pl.Expr: The year; null where a string does not start with one.

    """
    if dtype.is_temporal():
        return pl.col(col).dt.year().cast(pl.Int32)
    if dtype == pl.String:
        return pl.col(col).str.head(4).cast(pl.Int32, strict=False)
    return pl.col(col).cast(pl.Int32, strict=False)


def _join_per_time(
    out: pl.DataFrame,
    pair_idx: pl.DataFrame,
    other_df: pl.DataFrame,
    temporal: pl.DataFrame | None,
    primary_entities: pl.DataFrame,
    primary_key_cols: list[str],
    other_key_cols: list[str],
    time_col: str,
    names: list[str],
    outer_expr: Any,
    other_entity_name: str,
) -> pl.DataFrame:
    """Join temporal columns onto ``out`` per time step.

    Each (primary, other) intersecting pair is expanded with the other
    entity's rows for every time step, then aggregated per primary entity and
    time step and joined on ``(primary key, time_col)``.  A primary entity
    with no value for a time step gets null.
    """
    out_cols = [f"{other_entity_name}_{c}" for c in names]
    if temporal is None or temporal.is_empty() or pair_idx.is_empty():
        return out.with_columns(
            pl.lit(None).alias(c) for c in out_cols if c not in out.columns
        )
    other_idx = other_df.select(other_key_cols).with_row_index("_o")
    other_idx = other_idx.with_columns(pl.col("_o").cast(pl.Int64))
    pt = (
        pair_idx.select("_p", "_o")
        .join(other_idx, on="_o")
        .join(
            temporal.with_columns(
                pl.col("_t").cast(out.schema[time_col], strict=False)
            ),
            on=other_key_cols,
        )
    )
    grouped = pt.group_by("_p", "_t").agg(outer_expr(c, pt.schema) for c in names)
    keys = primary_entities.select(primary_key_cols).with_row_index("_p")
    keys = keys.with_columns(pl.col("_p").cast(pl.Int64))
    per_time = keys.join(grouped, on="_p").drop("_p").rename({"_t": time_col})
    return out.join(
        per_time,
        on=[*primary_key_cols, time_col],
        how="left",
        maintain_order="left",
    )


_REDUCERS = ("mean", "sum", "min", "max", "first")


def _reduce(values: pl.Expr, fn: str) -> pl.Expr:
    """Aggregate ``values`` with ``fn``, giving null when there are no values.

    Args:
        values (pl.Expr): The column to aggregate.
        fn (str): One of ``mean``, ``sum``, ``min``, ``max``, ``first``.

    Returns:
        pl.Expr: The aggregation; ``sum`` of no values is null, not 0.

    """
    if fn == "first":
        return values.drop_nulls().first()
    reduced: pl.Expr = getattr(values, fn)()
    if fn == "sum":
        return pl.when(values.count() > 0).then(reduced)
    return reduced


def point_in_entities(
    latlon: dict[str, float],
    entities: list[Any],
) -> dict[str, Any | None]:
    """Return the entity-id in which a lat/lon point falls, per entity.

    For each entity, performs a two-phase lookup:

    1. **Bbox pre-filter** — eliminates entities whose bounding box doesn't
       contain the point using the in-memory ``_index`` (no I/O).
    2. **Exact containment** — loads geometry only for bbox candidates and
       runs a vectorised Shapely ``contains`` test.

    The function is designed for repeated hot-path calls; it relies on
    ``entity._index`` and ``entity.geometry_lazy`` which are both
    process-level cached after first access.

    Args:
        latlon (dict[str, float]): Point coordinates with keys ``"lat"`` and
            ``"lon"`` (or ``"lng"`` as an alias for longitude).
        entities (list[BaseEntity]): List of entity instances to test against.
            Each must expose ``_index``, ``key_cols``, ``schema_profile``,
            ``_resolve``, and ``static_path``.

    Returns:
        dict[str, Any | None]: Mapping of ``entity_class_name → entity_id``
        (the value of the first ``key_col``). ``None`` if the point doesn't
        fall inside any geometry of that entity.

    Raises:
        KeyError: If neither ``"lon"`` nor ``"lng"`` key exists in ``latlon``.

    Example::

        result = point_in_entities(
            {"lat": 28.6139, "lon": 77.2090},
            [district_entity, block_entity],
        )
        # {"DistrictEntity": "DEL_001", "BlockEntity": None}

    """
    lat: float = latlon["lat"]
    lon: float = latlon.get("lon", latlon.get("lng"))  # type: ignore[assignment]

    # Shapely Point — created once, reused across all entities.
    pt = shapely.Point(lon, lat)

    result: dict[str, Any | None] = {}

    for entity in entities:
        entity_name = type(entity).__name__

        # Phase 1: bbox pre-filter (pure in-memory, no I/O) ---------------
        index_df = (
            entity._index
        )  # pl.DataFrame with (key_cols…, minx, miny, maxx, maxy)
        candidates = index_df.filter(
            (pl.col("minx") <= lon)
            & (pl.col("maxx") >= lon)
            & (pl.col("miny") <= lat)
            & (pl.col("maxy") >= lat)
        )

        if candidates.is_empty():
            result[entity_name] = None
            continue

        # Phase 2: exact containment (load only candidate geometries) ------
        profile = entity.schema_profile
        geom_col = profile.geometry_col
        geom_type = profile.geometry_type
        key_cols: list[str] = entity.key_cols
        static_path: str = entity._resolve(entity.static_path)

        so = getattr(entity, "_storage_options", None) or {}
        geom_df = (
            pl.scan_parquet(
                parquet_scan_path(static_path),
                storage_options=so or None,
            )
            .select(key_cols + [geom_col])
            .join(
                candidates.select(key_cols).lazy(),
                on=key_cols,
                how="semi",
                maintain_order="left",
            )
            .collect(engine="in-memory")
        )

        if geom_df.is_empty():
            result[entity_name] = None
            continue

        raw = geom_df[geom_col].to_numpy()
        geoms = decode_geometries(raw, geom_type)

        # Vectorised contains — after bbox pre-filter candidates are O(1~10),
        # so tree construction would cost more than the query itself.
        mask = shapely.contains(geoms, pt)  # C-level, no Python loop
        hit_indices = np.where(mask)[0]

        if len(hit_indices) == 0:
            result[entity_name] = None
        else:
            # Return first key_col value of the first match.
            primary_key = key_cols[0]
            result[entity_name] = geom_df[primary_key][int(hit_indices[0])]

    return result
