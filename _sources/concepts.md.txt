# Core Concepts

CoreLens is built on three main layers:

1. **AoI (Area of Interest)**: The primary entry point. It represents a spatial boundary and acts as a gateway to all registered entities that intersect that boundary.
2. **View**: A lazy, immutable query definition. Filtering by attributes (`where`), space (`spatial_filter`), or time (`between`), or joining across entities (`spatial_join`), returns a new `View` without reading data rows from Parquet.
3. **Result**: The resolved query result returned by accessing `.static`, `.annual`, or `.sub_annual` on a `View`. It wraps a Polars `LazyFrame` and retains enough entity metadata to re-attach static geometries via `.with_geometry()`. Data is not collected into memory until you call `.df()`, `.gdf()`, or `.materialise()` (or invoke a `.stats` / `.plot` / `export` operation). This defers execution, reduces memory footprint, and allows Polars to push predicates and column projections down to the Parquet scanner.

```{note}
GPU routing via NVIDIA RAPIDS `cudf-polars` is temporarily paused pending upstream support for Polars 2.0+. Lazy frames currently execute on Polars' CPU engine.
```
