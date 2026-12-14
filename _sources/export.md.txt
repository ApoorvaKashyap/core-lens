# Data Export

CoreLens provides a unified `core_lens.export` module for saving `Result` objects to various file formats. Standard tabular formats use Polars for high-speed writes, while geospatial formats leverage DuckDB's `spatial` extension (for GeoParquet) or a streaming Polars/Shapely writer (for GeoJSON).

## Standard Formats

Export non-spatial results to standard formats. Note that these formats cannot encode geometry columns; if your `Result` has geometry (`has_geometry=True`), these functions raise a `TypeError`. For `csv()`, any `pl.List` columns are automatically joined into comma-separated strings.

```python
from core_lens.export import csv, json, parquet

res = aoi.mws.annual

# Export to Parquet with ZSTD compression
parquet(res, "output.parquet", compression="zstd")

# Export to CSV
csv(res, "output.csv", separator=",")

# Export to JSON
json(res, "output.json", pretty=True)
```

## Geospatial Formats

Export spatial data to GeoParquet and GeoJSON. The `Result` must have geometry attached (`has_geometry=True`, either from `.static` or by calling `.with_geometry()` on a temporal result).

```python
from core_lens.export import geojson, geoparquet

# Make sure geometry is attached for annual / sub_annual results!
spatial_res = aoi.mws.annual.with_geometry()

# Export to GeoParquet with DuckDB COPY options (e.g., partitioning)
geoparquet(spatial_res, "output.geoparquet", compression="ZSTD", partition_by="year")

# Export to GeoJSON
geojson(spatial_res, "output.geojson")

# Export to newline-delimited GeoJSON (GeoJSONSeq)
geojson(spatial_res, "output.ndjson", driver="GeoJSONSeq")
```

```{note}
Exporting to **GeoParquet** uses DuckDB to cast WKB geometries to native spatial types via the `spatial` extension. CoreLens handles installing and loading the extension automatically under the hood.

Exporting to **GeoJSON** streams directly from Polars and Shapely without invoking GDAL or DuckDB, making it fast for large datasets. Driver-specific kwargs other than `driver="GeoJSONSeq"` are ignored.
```
