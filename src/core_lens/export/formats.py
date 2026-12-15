"""Module for Core Lens."""

import math
import pathlib
import re
import threading
from typing import TYPE_CHECKING, Any
import polars as pl
import shapely

if TYPE_CHECKING:
    from core_lens.base.result import Result

_DUCKDB_LOCAL = threading.local()
_EXPORT_VIEW = "_core_lens_export"
_GEOJSON_BATCH_ROWS = 10_000
_OPTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _configure_duckdb_proxy(conn: Any) -> None:
    """Split a URL-style proxy setting into the parts DuckDB expects.

    DuckDB picks up ``HTTP_PROXY`` from the environment but accepts only
    ``host:port`` there; a URL such as ``http://user:pass@host:port`` makes
    every download fail with "Failed to parse http_proxy".  When the setting
    is a URL, set ``http_proxy`` to ``host:port`` and pass the credentials
    through DuckDB's own ``http_proxy_username`` / ``http_proxy_password``.

    Args:
        conn: An open DuckDB connection.

    """
    from urllib.parse import unquote, urlsplit

    (proxy,) = conn.execute("SELECT current_setting('http_proxy')").fetchone()
    if not proxy or ("://" not in proxy and "@" not in proxy):
        return
    parts = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
    if not parts.hostname:
        return
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    conn.execute("SET http_proxy = ?", [f"{host}:{parts.port or 80}"])
    if parts.username:
        conn.execute("SET http_proxy_username = ?", [unquote(parts.username)])
    if parts.password:
        conn.execute("SET http_proxy_password = ?", [unquote(parts.password)])


def _get_duckdb_conn() -> Any:
    """Return this thread's DuckDB connection, with the spatial extension loaded.

    A DuckDB connection is not safe to share between threads, and each export
    registers its frame under one view name, so every thread gets its own.

    Returns:
        duckdb.DuckDBPyConnection: The connection.

    """
    conn = getattr(_DUCKDB_LOCAL, "conn", None)
    if conn is None:
        import duckdb

        conn = duckdb.connect()
        try:
            conn.execute("LOAD spatial")
        except duckdb.Error:
            # Download only when it is not installed yet; DuckDB checks the
            # extension's signature.  A URL-style proxy is split into the
            # parts DuckDB accepts first, so the download can go through it.
            _configure_duckdb_proxy(conn)
            conn.execute("INSTALL spatial")
            conn.execute("LOAD spatial")
        _DUCKDB_LOCAL.conn = conn
    return conn


def _quote_ident(name: str) -> str:
    """Quote ``name`` as a SQL identifier, escaping embedded double quotes."""
    return '"' + name.replace('"', '""') + '"'


def _quote_str(value: str) -> str:
    """Quote ``value`` as a SQL string literal, escaping embedded single quotes."""
    return "'" + value.replace("'", "''") + "'"


def _copy_option(key: str, value: Any, columns: list[str]) -> str:
    """Render one ``COPY ... TO`` option, refusing anything that is not plain data.

    Args:
        key (str): Option name, e.g. ``compression`` or ``partition_by``.
        value (Any): A bool, finite number, string, a ``dict`` (for
            ``kv_metadata``), or for ``partition_by`` a column name or list of them.
        columns (list[str]): Columns of the exported frame.

    Returns:
        str: The option as SQL, e.g. ``COMPRESSION 'zstd'``.

    Raises:
        ValueError: If the name is not a plain identifier, a number is not
            finite, or ``partition_by`` names a column the frame lacks.
        TypeError: If the value has an unsupported type.

    """
    if not _OPTION_NAME.fullmatch(key):
        raise ValueError(f"geoparquet: invalid option name {key!r}.")
    name = key.upper()
    if name == "PARTITION_BY":
        cols = [value] if isinstance(value, str) else list(value)
        unknown = [c for c in cols if c not in columns]
        if unknown:
            raise ValueError(
                f"geoparquet: partition_by column(s) {unknown} are not in the data."
            )
        return f"PARTITION_BY ({', '.join(_quote_ident(c) for c in cols)})"
    if isinstance(value, bool):
        return f"{name} {'TRUE' if value else 'FALSE'}"
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"geoparquet: option {key!r} must be finite.")
        return f"{name} {value!r}"
    if isinstance(value, str):
        return f"{name} {_quote_str(value)}"
    if isinstance(value, dict):
        items = ", ".join(
            f"{_quote_str(str(k))}: {_quote_str(str(v))}" for k, v in value.items()
        )
        return f"{name} {{{items}}}"
    raise TypeError(
        f"geoparquet: option {key!r} has unsupported type {type(value).__name__}."
    )


def parquet(result: "Result", path: str | pathlib.Path, **kwargs: Any) -> None:
    """Export the result data to a standard Parquet file.

    This function uses Polars to write the underlying data frame.

    Args:
        result (Result): The Result object to export.
        path (str | pathlib.Path): Destination path for the Parquet file.
        **kwargs (Any): Additional options to pass to Polars `write_parquet`.

    Raises:
        TypeError: If the Result object has geometry.

    Example:
        >>> from core_lens.export import parquet
        >>> parquet(result, "output.parquet", compression="zstd", compression_level=3)

    """
    if result.has_geometry:
        raise TypeError(
            "This Result has geometry. Use geoparquet() to export geospatial data."
        )
    result.df().write_parquet(path, **kwargs)


def json(result: "Result", path: str | pathlib.Path, **kwargs: Any) -> None:
    """Export the result data to a standard JSON file.

    This function uses Polars to write the underlying data frame.

    Args:
        result (Result): The Result object to export.
        path (str | pathlib.Path): Destination path for the JSON file.
        **kwargs (Any): Additional options to pass to Polars `write_json`.

    Raises:
        TypeError: If the Result object has geometry.

    Example:
        >>> from core_lens.export import json
        >>> json(result, "output.json", pretty=True)

    """
    if result.has_geometry:
        raise TypeError(
            "This Result has geometry. Use geojson() to export geospatial data."
        )
    result.df().write_json(path, **kwargs)


def csv(result: "Result", path: str | pathlib.Path, **kwargs: Any) -> None:
    """Export the result data to a standard CSV file.

    This function uses Polars to write the underlying data frame.

    Args:
        result (Result): The Result object to export.
        path (str | pathlib.Path): Destination path for the CSV file.
        **kwargs (Any): Additional options to pass to Polars `write_csv`.

    Raises:
        TypeError: If the Result object has geometry.

    Example:
        >>> from core_lens.export import csv
        >>> csv(result, "output.csv", separator=",")

    """
    if result.has_geometry:
        raise TypeError(
            "This Result has geometry. Exporting geospatial data to CSV is not supported."
        )

    df = result.df()

    # Cast any list columns to string (joined by comma) to support CSV export
    list_cols = [
        name for name, dtype in zip(df.columns, df.dtypes) if isinstance(dtype, pl.List)
    ]
    if list_cols:
        df = df.with_columns(
            [
                pl.col(c).list.eval(pl.element().cast(pl.String)).list.join(", ")
                for c in list_cols
            ]
        )

    df.write_csv(path, **kwargs)


def geoparquet(result: "Result", path: str | pathlib.Path, **kwargs: Any) -> None:
    """Export the result data to a GeoParquet file.

    This function uses DuckDB to write the data frame with spatial extensions.

    Args:
        result (Result): The Result object to export.
        path (str | pathlib.Path): Destination path for the GeoParquet file.
        **kwargs (Any): Options for DuckDB's ``COPY ... TO`` statement. Values
            must be a bool, finite number, string, or a ``dict`` (``kv_metadata``);
            ``partition_by`` takes a column name or a list of them.

    Example:
        >>> from core_lens.export import geoparquet
        >>> geoparquet(
        ...     result.with_geometry(),
        ...     "output.geoparquet",
        ...     compression="ZSTD",
        ...     partition_by="year"
        ... )

    Raises:
        TypeError: If the Result object does not have geometry, or an option
            value has an unsupported type.
        ValueError: If an option name is not a plain identifier, a number is
            not finite, or ``partition_by`` names a column the data lacks.

    """
    if not result.has_geometry:
        raise TypeError(
            "This Result has no geometry. "
            "Call .with_geometry() first to join the static geometry column before exporting to geoparquet."
        )

    df = result.df()
    geom_col = result.entity.geometry_col

    select_clause = ", ".join(
        f"ST_GeomFromWKB({_quote_ident(c)}) AS {_quote_ident(c)}"
        if c == geom_col
        else _quote_ident(c)
        for c in df.columns
    )
    options = ["FORMAT PARQUET"] + [
        _copy_option(k, v, df.columns) for k, v in kwargs.items()
    ]
    # Every piece is quoted by _quote_ident/_quote_str or built by
    # _copy_option, which accepts only plain values.
    query = (
        f"COPY (SELECT {select_clause} FROM {_EXPORT_VIEW}) "  # noqa: S608
        f"TO {_quote_str(str(path))} ({', '.join(options)})"
    )

    conn = _get_duckdb_conn()
    conn.register(_EXPORT_VIEW, df.to_arrow())
    try:
        conn.execute(query)
    finally:
        conn.unregister(_EXPORT_VIEW)


def geojson(result: "Result", path: str | pathlib.Path, **kwargs: Any) -> None:
    """Export the result data to a GeoJSON file.

    Rows are collected and written in batches of ``_GEOJSON_BATCH_ROWS``, so
    memory use stays bounded however large the result is. Geometries are
    serialised by Shapely and properties by Polars, without GDAL or DuckDB.

    Args:
        result (Result): The Result object to export.
        path (str | pathlib.Path): Destination path for the GeoJSON file.
        **kwargs (Any): ``driver="GeoJSONSeq"`` writes newline-delimited
            GeoJSON (one Feature per line); other kwargs are ignored.

    Example:
        >>> from core_lens.export import geojson
        >>> geojson(result.with_geometry(), "output.json")

    Raises:
        TypeError: If the Result object does not have geometry, or a column
            other than the geometry holds binary data, which JSON cannot hold.

    """
    if not result.has_geometry:
        raise TypeError(
            "This Result has no geometry. "
            "Call .with_geometry() first to join the static geometry column before exporting to geojson."
        )

    geom_col = result.entity.geometry_col
    lf = result.data.lazy()
    # Checked before opening the file: Polars cannot write binary values to
    # JSON and would fail part-way, leaving a truncated file behind.
    binary = [
        c
        for c, dtype in lf.collect_schema().items()
        if c != geom_col and dtype == pl.Binary
    ]
    if binary:
        raise TypeError(
            f"geojson: binary column(s) {binary} cannot be written as JSON "
            "properties; drop or convert them first."
        )
    driver = kwargs.pop("driver", "GeoJSON")
    is_seq = driver == "GeoJSONSeq"

    if kwargs:
        from loguru import logger

        logger.warning(
            "geojson() uses its own streaming writer; driver-specific kwargs ({}) are ignored.",
            list(kwargs.keys()),
        )

    separator = "\n" if is_seq else ",\n"
    pending = ""
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        if not is_seq:
            out.write('{"type": "FeatureCollection", "features": [\n')
        for batch in lf.collect_batches(chunk_size=_GEOJSON_BATCH_ROWS):
            geometries = shapely.to_geojson(
                shapely.from_wkb(batch[geom_col].to_numpy())
            )
            # Split on "\n" only: str.splitlines() would also break on U+2028,
            # which JSON allows unescaped inside strings.
            properties = batch.drop(geom_col).write_ndjson().split("\n")[:-1]
            for geometry, props in zip(geometries, properties, strict=True):
                # A missing geometry is JSON null, not Python's None.
                out.write(
                    f'{pending}{{"type": "Feature", "geometry": {geometry or "null"}, '
                    f'"properties": {props}}}'
                )
                pending = separator
        if not is_seq:
            out.write("\n]}\n")
        elif pending:
            out.write("\n")
