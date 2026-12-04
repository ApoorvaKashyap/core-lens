# Introduction

A Python library for querying, analysing, and visualising geospatial Earth science data built on CoreStack.

CoreLens provides a unified interface over microwatersheds, administrative boundaries, and pluggable domain entities — with lazy Parquet I/O (powered by Polars), seasonal time-series support, and spatial statistical analysis.

## Key Features

- **Area of Interest (AoI) First**: Define your spatial boundary once and instantly access all underlying entities (microwatersheds, tehsils, waterbodies, farms, and custom plugin entities) scoped to that boundary.
- **Lazy Evaluation**: Uses Polars for lazy evaluation and predicate pushdown. Data is only read from Parquet files when explicitly materialised.
- **High-Performance Execution**: Runs on Polars' CPU engine with predicate pushdown and zero-copy GeoArrow transfers. *(GPU routing via NVIDIA RAPIDS `cudf-polars` is temporarily paused pending upstream support for Polars 2.0+.)*
- **Pluggable Entities**: Built-in support for standard units (`MWSEntity`, `TehsilEntity`, `WaterbodyEntity`, `FarmEntity`) with a simple plugin architecture for adding new domain entities.
- **Temporal & Seasonal Awareness**: Native support for agronomic seasons (`Kharif`, `Rabi`, `Zaid`) and time-range filtering.
- **Spatial Statistics & Analysis**: Built-in methods for descriptive stats, anomaly detection, change detection, spatial similarity, correlation, and hypothesis testing.
- **Interactive Visualisation**: Generate interactive maps using Lonboard with zero-copy GeoArrow rendering directly from Polars, and timeseries, scatter, distribution, and heatmap charts using Bokeh.
- **Cloud & Local Data**: Native support for reading Parquet data from local filesystems or directly from cloud storage (e.g., `s3://`, `gs://`, `abfs://`).
- **High-Performance Exports**: Export results directly to Parquet, JSON, CSV, or spatially-enabled GeoParquet and GeoJSON (with a fast streaming writer).
- **Multi-Level Caching**: Transparently caches schemas, boundaries, and bounding-box spatial indices (with on-disk `.bbox_index.parquet` sidecars) to achieve sub-second query initialisation times.
