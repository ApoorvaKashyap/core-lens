"""Polars scan helpers with predicate pushdown for entity materialisation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import functools
import glob
import threading
import warnings

import polars as pl
from loguru import logger

import os

_GPU_AVAILABLE: bool | None = None  # None = not yet probed
# Guards probing and the runtime fallback, so each happens once per process.
_GPU_LOCK = threading.Lock()

#: Suffix of the bbox index sidecar written by :mod:`core_lens.utils.spatial`.
SIDECAR_SUFFIX = ".bbox_index.parquet"


def _so_key(storage_options: dict[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    """Turn ``storage_options`` into a hashable, order-stable cache-key part.

    Different credentials for the same path give different keys.
    """
    if not storage_options:
        return ()
    return tuple(sorted(storage_options.items()))


@functools.cache
def _stale_sidecars(path: str) -> tuple[str, ...]:
    """Return bbox index sidecars that older versions left inside a data directory.

    Versions before sidecars moved to ``~/.cache/core_lens/`` wrote them inside
    writable static directories, where directory scans read them as data.
    Found sidecars are reported once per process with a ``UserWarning``.

    Args:
        path (str): Filesystem path or cloud URI.

    Returns:
        tuple[str, ...]: Sorted sidecar paths; empty for files, cloud URIs and
        clean directories.

    """
    if not os.path.isdir(path):
        return ()
    found = tuple(
        sorted(
            glob.glob(os.path.join(path, "**", "*" + SIDECAR_SUFFIX), recursive=True)
        )
    )
    if found:
        warnings.warn(
            f"core_lens: ignoring {len(found)} bbox index file(s) left inside {path!r} "
            f"by an older core-lens version (e.g. {found[0]!r}). They are not data "
            "and are safe to delete.",
            UserWarning,
            stacklevel=2,
        )
    return found


def _data_files(path: str) -> list[str]:
    """Return the Parquet files under directory ``path``, without bbox sidecars."""
    return sorted(
        f
        for f in glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)
        if not f.endswith(SIDECAR_SUFFIX)
    )


def parquet_scan_path(path: str) -> str | list[str]:
    """Return a glob-safe source for ``pl.scan_parquet``.

    When *path* is a directory polars will reject it if the directory contains
    files with mixed extensions (e.g. a ``data_dictionary.csv`` sitting
    alongside Hive-partitioned ``.parquet`` files).  This helper coerces a bare
    directory to ``<path>/**/*.parquet`` so only Parquet files are matched.
    If the directory holds bbox index sidecars left by an older version, the
    Parquet files are listed explicitly instead, without the sidecars.

    Args:
        path (str): Filesystem path or cloud URI to a Parquet file or directory.

    Returns:
        str | list[str]: The original path if it already points to a file,
        ``<path>/**/*.parquet`` for a clean directory, or the list of data
        files for a directory holding stale sidecars.  Like the glob, the list
        does not enable Hive partitioning unless the caller asks for it.
    """
    if os.path.isdir(path):
        if _stale_sidecars(path):
            return _data_files(path)
        return os.path.join(path, "**", "*.parquet")
    return path


def _dataset_source(path: str, kwargs: dict[str, Any]) -> str | list[str]:
    """Return a scan source for ``path``, skipping stale sidecars.

    A bare directory enables Hive partitioning in Polars by default but an
    explicit file list does not, so when a list replaces a directory
    ``hive_partitioning`` is set to ``True`` unless the caller chose a value.
    """
    if not _stale_sidecars(path):
        return path
    if kwargs.get("hive_partitioning") is None:
        kwargs["hive_partitioning"] = True
    return _data_files(path)


def scan_parquet(path: str, **kwargs: Any) -> pl.LazyFrame:
    """Drop-in for ``pl.scan_parquet`` on a file or directory that skips stale sidecars.

    Args:
        path (str): Filesystem path or cloud URI to a Parquet file or directory.
        **kwargs (Any): Forwarded to ``pl.scan_parquet``.

    Returns:
        pl.LazyFrame: The scan, identical to ``pl.scan_parquet(path, **kwargs)``
        unless ``path`` holds bbox index sidecars from an older version.
    """
    return pl.scan_parquet(_dataset_source(path, kwargs), **kwargs)


def read_parquet(path: str, **kwargs: Any) -> pl.DataFrame:
    """Drop-in for ``pl.read_parquet`` on a file or directory that skips stale sidecars.

    Args:
        path (str): Filesystem path or cloud URI to a Parquet file or directory.
        **kwargs (Any): Forwarded to ``pl.read_parquet``.

    Returns:
        pl.DataFrame: The data, identical to ``pl.read_parquet(path, **kwargs)``
        unless ``path`` holds bbox index sidecars from an older version.
    """
    return pl.read_parquet(_dataset_source(path, kwargs), **kwargs)


@functools.cache
def _cached_schema_internal(path: str, so_key: tuple[tuple[str, Any], ...]) -> Any:
    # Coerce bare directory paths to a *.parquet glob so polars doesn't raise
    # InvalidOperationError when the directory contains mixed-extension files
    # (e.g. data_dictionary.csv alongside Hive-partitioned .parquet files).
    return pl.scan_parquet(
        parquet_scan_path(path), storage_options=dict(so_key) or None
    ).collect_schema()


def cached_read_schema(path: str, storage_options: dict[str, Any] | None = None) -> Any:
    """Wrap pl.read_parquet_schema with caching.

    Avoids repeated Parquet footer reads for schema resolution in hot paths.
    """
    return _cached_schema_internal(path, _so_key(storage_options))


def _gpu_available() -> bool:
    """Return ``True`` if ``cudf_polars`` is importable (RAPIDS GPU backend).

    The result is cached after the first call so subsequent invocations are
    effectively free.

    Returns:
        bool: True if GPU is available.

    """
    global _GPU_AVAILABLE
    if _GPU_AVAILABLE is None:
        with _GPU_LOCK:
            if _GPU_AVAILABLE is None:
                try:
                    import cudf_polars  # type: ignore[import-not-found]  # noqa: F401

                    _GPU_AVAILABLE = True
                    logger.info(
                        "GPU backend cudf_polars (RAPIDS) found; collecting on GPU."
                    )
                except ModuleNotFoundError:
                    _GPU_AVAILABLE = False
                    logger.debug("No GPU backend found; collecting on CPU.")
    return _GPU_AVAILABLE


def _disable_gpu(error: Exception) -> None:
    """Switch the rest of the process to CPU after a GPU runtime error, warning once.

    Several threads can hit the same GPU failure at once; only the first one
    to get here warns.

    Args:
        error (Exception): The GPU error that triggered the fallback.

    """
    global _GPU_AVAILABLE
    with _GPU_LOCK:
        if _GPU_AVAILABLE is False:
            return
        _GPU_AVAILABLE = False
    # A warning, not only a log line: the core_lens logger is disabled by
    # default and this changes how every later query runs.
    warnings.warn(
        f"GPU runtime error ({error}); falling back to CPU for the rest of this process.",
        RuntimeWarning,
        stacklevel=3,
    )


def collect_lf(lf: pl.LazyFrame) -> pl.DataFrame:
    """Collect a ``LazyFrame`` using the best available backend.

    * **GPU present** — executes via the RAPIDS ``cudf_polars`` streaming
      engine (``GPUEngine(executor="streaming")``).  Handles datasets larger
      than VRAM through data partitioning.
    * **No GPU** — falls back to Polars' built-in CPU streaming executor
      (``collect(streaming=True)``), which keeps memory usage low for large
      Parquet scans.

    Use this function for all *data* scans (materialisation, geometry joins,
    similarity fetches).  Tiny *index* scans that feed into subsequent
    in-process joins should stay as bare ``.collect(engine="in-memory")`` calls — the streaming
    path can occasionally change row ordering in ways that break those joins.

    Args:
        lf (pl.LazyFrame): The lazy frame to collect.

    Returns:
        pl.DataFrame: A materialised ``pl.DataFrame``.

    """
    if _gpu_available():
        engine = pl.GPUEngine(executor="streaming")
        try:
            result = lf.collect(engine=engine)
            assert isinstance(result, pl.DataFrame)
            return result
        except pl.exceptions.ComputeError as e:
            if "cuda" in str(e).lower() or "nvml" in str(e).lower():
                _disable_gpu(e)
            else:
                raise
    return lf.collect(engine="in-memory")


def scan_with_key_filter(
    path: str,
    key_cols: list[str],
    key_values: pl.DataFrame | pl.LazyFrame,
    time_expr: pl.Expr | None = None,
    storage_options: dict[str, Any] | None = None,
) -> pl.LazyFrame:
    """Return a ``pl.LazyFrame`` filtered to the given keys and optional time range.

    Uses ``pl.scan_parquet`` with two predicate-pushdown layers:

    1. **Key filter** — restricts to entity instances whose key column(s) are
       in ``key_values``.  For a single-column key this is an ``is_in``
       predicate; for composite keys each column is filtered independently
       (slight over-select, pruned by the semi-join at collect time).

       **S3 / cloud note:** ``is_in`` pushdown skips row groups only when the
       Parquet file was written with Bloom filters on the key column (e.g.
       ``pyarrow.parquet.write_table(..., bloom_filter_columns=[key])``).  Without
       Bloom filters the Parquet reader downloads all row groups and filters
       in-memory regardless.  Use the semi-join path (> 50 000 keys) or add
       Bloom filters at write time to avoid full-file S3 reads.

       The key filter is preceded by a ``min <= key <= max`` range filter,
       which skips row groups by their statistics when the file is sorted by
       key (``is_in`` and a semi-join cannot).

    2. **Time filter** — an optional Polars expression appended with ``&``,
       pushed down when the Parquet file carries min/max column statistics.

    ``use_statistics=True`` is set explicitly on the underlying ``pl.scan_parquet`` call so that row-group skipping via Parquet min/max statistics is always active.

    Args:
        path (str): Absolute path or cloud URI to a Parquet file.
        key_cols (list[str]): Column name(s) that form the entity's unique key.
        key_values (pl.DataFrame | pl.LazyFrame): A narrow frame containing only the key
            column(s) with the exact values to retain.
        time_expr (pl.Expr | None, optional): An optional Polars filter expression for the time column,
            as produced by :func:`~core_lens.utils.season.resolve_time_filter`.
        storage_options (dict[str, Any] | None, optional): Cloud credential / configuration
            options forwarded to ``pl.scan_parquet``.  ``None`` uses ambient credentials.

    Returns:
        pl.LazyFrame: A ``pl.LazyFrame`` ready to be ``.collect(engine="in-memory")``-ed.

    """
    _so = storage_options or {}
    lf = scan_parquet(
        path,
        hive_partitioning=True,
        use_statistics=True,
        storage_options=_so or None,
    )

    # Use an inner join to filter the parquet file down to the exact requested keys.
    # This avoids building a massive literal expression tree (which consumes gigabytes
    # of RAM) that occurs when passing large lists to pl.col().is_in().
    if time_expr is not None:
        lf = lf.filter(time_expr)

    kv_df = (
        key_values.collect(engine="in-memory")
        if isinstance(key_values, pl.LazyFrame)
        else key_values
    )
    lf_schema = cached_read_schema(path, storage_options)
    cast_exprs = [
        pl.col(k).cast(lf_schema[k])
        for k in key_cols
        if k in lf_schema and kv_df[k].dtype != lf_schema[k]
    ]
    if cast_exprs:
        kv_df = kv_df.with_columns(cast_exprs)

    # Bound each key column to the range of the wanted values.  A range filter
    # is checked against Parquet row-group min/max statistics, so when the file
    # is sorted (or clustered) by key every row group outside the range is
    # skipped; `is_in` and a semi-join cannot do this.  The range only ever
    # keeps a superset of the wanted keys, so it never changes the result.
    for k in key_cols:
        if kv_df.height and kv_df[k].null_count() == 0:
            lo, hi = kv_df[k].min(), kv_df[k].max()
            if lo is not None and hi is not None:
                lf = lf.filter(pl.col(k).is_between(pl.lit(lo), pl.lit(hi)))

    if len(key_cols) == 1 and kv_df.height < 50000:
        # Fast path: `is_in` keeps the plan simple and enables row-group skipping
        # via Parquet Bloom filters when the key column was written with them.
        # Without Bloom filters on S3, all row groups are downloaded regardless;
        # see docstring note above.
        key = key_cols[0]
        lf = lf.filter(pl.col(key).is_in(kv_df[key].implode()))
    else:
        # Fallback to semi-join for massive key arrays (e.g. state-wide scopes)
        lf = lf.join(kv_df.lazy(), on=key_cols, how="semi", maintain_order="left")

    return lf


def cast_filter_values(
    val: Any,
    target_dtype: pl.DataType | type[pl.DataType] | None,
    column: str | None = None,
) -> Any:
    """Explicitly cast query filter value(s) to match the target column dtype.

    In Polars 2.0, filtering expressions (such as ``is_in()``) require strict
    type matching and no longer perform lossy auto-coercion.

    Args:
        val (Any): A value, or a list, tuple or set of values.
        target_dtype (pl.DataType | type[pl.DataType] | None): The column dtype;
            for a list column, values are cast to its element type. ``None``
            returns ``val`` unchanged.
        column (str | None): Column name, used in the error message.

    Returns:
        Any: The cast value, or a list of cast values.

    Raises:
        ValueError: If a value cannot be cast to the column dtype, e.g.
            ``"abc"`` for an integer column.

    """
    if target_dtype is None or val is None:
        return val

    # If the column is a List type, extract the inner element type
    dtype = (
        target_dtype.inner
        if isinstance(target_dtype, pl.List) and target_dtype.inner is not None
        else target_dtype
    )

    try:
        if isinstance(val, (list, tuple, set)):
            return pl.Series(list(val)).cast(dtype).to_list()
        return pl.Series([val]).cast(dtype)[0]
    except (pl.exceptions.PolarsError, TypeError, ValueError) as exc:
        name = f"column {column!r}" if column else "a column"
        raise ValueError(
            f"Cannot filter {name} of type {target_dtype} by {val!r}: "
            "the value does not convert to that type."
        ) from exc


def build_filter_expr(filters: Mapping[str, Any], schema: Mapping[str, Any]) -> pl.Expr:
    """Combine column filters into one expression, ANDed together.

    A scalar value matches by equality; a list, tuple or set matches any of
    its values. On a list column, a row matches if the list contains the
    value (or any of the values). Values are cast to the column dtype first,
    as Polars 2 no longer coerces them.

    Args:
        filters (Mapping[str, Any]): Column name to value or values.
        schema (Mapping[str, Any]): Column dtypes, e.g. from
            :func:`cached_read_schema`; a missing column casts nothing.

    Returns:
        pl.Expr: The combined predicate; ``pl.lit(True)`` for no filters.

    """
    expr = pl.lit(True)
    for col, val in filters.items():
        dtype = schema.get(col)
        several = isinstance(val, (list, tuple, set))
        cast_val = cast_filter_values(val, dtype, column=col)
        if isinstance(dtype, pl.List) or dtype == pl.List:
            cond = (
                pl.col(col).list.eval(pl.element().is_in(list(cast_val))).list.any()
                if several
                else pl.col(col).list.contains(cast_val)
            )
        else:
            cond = (
                pl.col(col).is_in(list(cast_val))
                if several
                else pl.col(col) == cast_val
            )
        expr = expr & cond
    return expr
