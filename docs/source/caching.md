# Caching Policy

## Overview

`core-lens` uses `functools.cache` (i.e. `lru_cache(maxsize=None)`) throughout — unbounded memoisation with no TTL, no size limit, and no eviction. All cache entries live for the lifetime of the Python process.

Caching operates at three levels: **process**, **instance**, and **result**.

---

## Process-level caches

Shared across all `AoI` instances in the process. Two `AoI` objects pointing at the same data directory pay each I/O cost only once.

### `_cached_detect` — Schema profiles

Wraps `detect()`, which reads Parquet file metadata to build a `SchemaProfile`.

- **Cache key:** `(static_path, key_cols, geometry_col, annual_path, sub_annual_path, storage_options_key)`
- **Invalidation:** Never (process lifetime).

### `_cached_build_index` — Bounding-box indexes

Wraps `build_bbox_index()`, which scans the static Parquet file to build an in-memory spatial pre-filter index.

- **Cache key:** `(static_path, key_cols, bbox_cols, geometry_col, geometry_type, storage_options_key)`
- **Invalidation:** Never (process lifetime).

### `_cached_schema_internal` — Parquet column schemas

Wraps `pl.scan_parquet(...).collect_schema()` to avoid repeated Parquet footer reads.

- **Cache key:** `(path, storage_options_key)`
- **Invalidation:** Never (process lifetime).

### `_cached_resolve_boundary` — Boundary geometries

Wraps the full boundary resolution pipeline: Parquet scan → filter → WKB encode → `unary_union`. Returns `(geometry_wkb, entity_name, key_rows)`.

- **Cache key:** `(data_root, storage_options_key, entity_kwargs_key)`
- **Invalidation:** Never (process lifetime).

### `_cached_place_table` — Place listings

Distinct combinations of place columns (state, district, tehsil, basin, ...) in a static table, with entity counts. Backs `AoI.places()` and lenient place-name matching in `AoI(...)`.

- **Cache key:** `(static_path, storage_options_key, place_columns, count_name)`
- **Invalidation:** Never (process lifetime).

---

## Cache key design

### Storage options are part of every key

Different cloud credentials for the same path produce different cache keys, preventing cross-credential data leakage.

### Entity kwargs determine boundary granularity

The boundary cache key is whatever kwargs were passed to `AoI()`. So:

- `AoI(tehsil="Pangi")` → one boundary cache entry shared by all farms in Pangi.
- `AoI(farm_id="F123")` → one boundary cache entry per farm; no tehsil-level sharing.

### Different entities coexist without conflict

Lower-level caches (schema, index) are keyed on file path. A `TehsilEntity` and an `MWSEntity` point at different static Parquet files and therefore get separate cache entries. If two entities share the same file, they share the cached result.

---

## On-disk sidecars

To avoid re-decoding WKB/WKT geometries on every cold process start, `build_bbox_index()` persists a `<hash>.bbox_index.parquet` sidecar under `~/.cache/core_lens/`:

- **Local paths:** Keyed on a SHA-256 hash of the resolved path, and invalidated when the static path's `mtime` is newer than the sidecar. Sidecars are never written inside data directories so partitioned directory globs (`<dir>/**/*.parquet`) never read them back as data.
- **Cloud URIs:** Keyed on a SHA-256 hash of the full URI with a companion `.etag` file for staleness detection.
- **Sidecars from older versions:** versions before this change wrote the sidecar inside writable static directories. If one is still there, every scan skips it and a `UserWarning` names it once per process. It is safe to delete.

---

## Instance-level caches

A plain attribute is set on the `BaseEntity` instance as a fast short-circuit before the process-level lookup:

| Attribute | What it holds |
| :--- | :--- |
| `_schema_profile` | The `SchemaProfile` returned by `_cached_detect` |
| `_cached_index` | The bbox index `pl.DataFrame` returned by `_cached_build_index` |
| `_geometry_lazy` | A `pl.LazyFrame` of key + geometry columns from the static file |

On first access the attribute is absent and the process-level cache is consulted. On subsequent accesses within the same instance it is a bare attribute lookup with no overhead.

---

## Result-level cache

`Result.materialise()` evaluates the lazy Polars computation graph once and replaces it with an in-memory `LazyFrame`, so repeated operations (e.g. multiple `.plot()` calls or chained `.with_geometry()`) do not re-execute the query.

`with_geometry()` calls `materialise()` after the geometry join for the same reason.

---

## First-access cost

The first time a unique `(entity, path, kwargs)` combination is accessed, the full pipeline runs:

1. Parquet footer read → schema detection
2. Static file scan → bbox index build
3. Boundary scan + filter + WKB encode + `unary_union`

Subsequent accesses — including from other `AoI` instances in the same process — are served from cache and are effectively free.

---

## Diagnostics and reset

Each process-level cache exposes standard `functools` introspection:

```python
from core_lens.base.entity import _cached_detect, _cached_build_index
from core_lens.aoi import _cached_resolve_boundary
from core_lens.utils.polars_utils import _cached_schema_internal
from core_lens.places import _cached_place_table

# Inspect hit/miss counts and current size
_cached_detect.cache_info()
_cached_build_index.cache_info()
_cached_resolve_boundary.cache_info()
_cached_schema_internal.cache_info()
_cached_place_table.cache_info()

# Clear (e.g. in tests or to force a reload)
_cached_detect.cache_clear()
_cached_build_index.cache_clear()
_cached_resolve_boundary.cache_clear()
_cached_schema_internal.cache_clear()
_cached_place_table.cache_clear()
```

These controls can also be used to fine-tune cache behaviour to suit the requirements of a specific application — for example, selectively clearing the boundary cache between requests in a multi-user server, or resetting the index cache after a data update.
