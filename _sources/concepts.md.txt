# Core Concepts

CoreLens is built on three main layers:

1. **AoI (Area of Interest)**: The primary entry point. It represents a spatial boundary and acts as a gateway to all registered entities that intersect that boundary.
2. **View**: A lazy, immutable query definition. Filtering by attributes (`where`), space (`spatial_filter`), or time (`between`), or joining across entities (`spatial_join`), returns a new `View` without reading data rows from Parquet.
3. **Result**: The resolved query result returned by accessing `.static`, `.annual`, or `.sub_annual` on a `View`. It wraps a Polars `LazyFrame` and retains enough entity metadata to re-attach static geometries via `.with_geometry()`. Data is not collected into memory until you call `.df()`, `.gdf()`, or `.materialise()` (or invoke a `.stats` / `.plot` / `export` operation). This defers execution, reduces memory footprint, and allows Polars to push predicates and column projections down to the Parquet scanner.

## Data layout for fast reads

core-lens skips data it does not need, but only when the Parquet files are laid out for it:

- **Static files** are read through their bounding-box columns (`bbox.xmin`, ...). Spatially sorted files let a join or geometry fetch skip every row group away from the area of interest.
- **Time-series files** (annual, sub-annual) are partitioned by basin, in a folder named after the same basin column the static file has (`ba_name=...` or `basin_name=...`). A read touches only the basins that hold the requested entities. Without a matching basin column in both, every partition is scanned.
- **Within a basin**, a key lookup adds a `min <= key <= max` range filter, which skips row groups only if the file is sorted by the key (with row groups of roughly 50,000 to 100,000 rows). On unsorted files it has no effect, and results are the same either way.

None of this changes results, only how much is read.

```{note}
GPU routing via NVIDIA RAPIDS `cudf-polars` is temporarily paused pending upstream support for Polars 2.0+. Lazy frames currently execute on Polars' CPU engine.
```
