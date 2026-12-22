import json
import pathlib
from typing import Any

import pytest
import polars as pl
import geopandas as gpd
import shapely

from core_lens.export import parquet, geoparquet, geojson, csv
from core_lens.export import formats
from core_lens.export import json as export_json
from core_lens.base.result import Result


def test_parquet(sample_result: Result, tmp_path: pathlib.Path) -> None:
    out_path = tmp_path / "out.parquet"
    parquet(sample_result, out_path)

    assert out_path.exists()
    df = pl.read_parquet(out_path)
    assert df.columns == ["mws_id", "ndvi_mean"]
    assert df.height == 2


def test_parquet_with_options(sample_result: Result, tmp_path: pathlib.Path) -> None:
    out_path = tmp_path / "out_options.parquet"
    parquet(sample_result, out_path, compression="uncompressed")

    assert out_path.exists()
    df = pl.read_parquet(out_path)
    assert df.columns == ["mws_id", "ndvi_mean"]
    assert df.height == 2


def test_parquet_with_geometry(sample_result: Result, tmp_path: pathlib.Path) -> None:
    result_with_geom = sample_result.with_geometry()
    out_path = tmp_path / "out.parquet"
    with pytest.raises(TypeError, match="has geometry"):
        parquet(result_with_geom, out_path)


def test_json(sample_result: Result, tmp_path: pathlib.Path) -> None:
    out_path = tmp_path / "out.json"
    export_json(sample_result, out_path)

    assert out_path.exists()
    df = pl.read_json(out_path)
    assert df.columns == ["mws_id", "ndvi_mean"]
    assert df.height == 2


def test_json_with_geometry(sample_result: Result, tmp_path: pathlib.Path) -> None:
    result_with_geom = sample_result.with_geometry()
    out_path = tmp_path / "out.json"
    with pytest.raises(TypeError, match="has geometry"):
        export_json(result_with_geom, out_path)


def test_csv(sample_result: Result, tmp_path: pathlib.Path) -> None:
    out_path = tmp_path / "out.csv"
    csv(sample_result, out_path)

    assert out_path.exists()
    df = pl.read_csv(out_path)
    assert df.columns == ["mws_id", "ndvi_mean"]
    assert df.height == 2


def test_csv_with_geometry(sample_result: Result, tmp_path: pathlib.Path) -> None:
    result_with_geom = sample_result.with_geometry()
    out_path = tmp_path / "out.csv"
    with pytest.raises(TypeError, match="has geometry"):
        csv(result_with_geom, out_path)


def test_geoparquet_no_geometry(sample_result: Result, tmp_path: pathlib.Path) -> None:
    out_path = tmp_path / "out.geoparquet"
    with pytest.raises(TypeError, match="no geometry"):
        geoparquet(sample_result, out_path)


def test_geojson_no_geometry(sample_result: Result, tmp_path: pathlib.Path) -> None:
    out_path = tmp_path / "out.geojson"
    with pytest.raises(TypeError, match="no geometry"):
        geojson(sample_result, out_path)


def test_geoparquet_with_geometry(
    sample_result: Result, tmp_path: pathlib.Path
) -> None:
    result_with_geom = sample_result.with_geometry()

    out_path = tmp_path / "out.geoparquet"
    geoparquet(result_with_geom, out_path)

    assert out_path.exists()
    gdf = gpd.read_parquet(out_path)

    # Check that geometry column is appropriately mapped
    assert "geometry" in gdf.columns
    assert gdf.geometry.name == "geometry"
    assert len(gdf) == 2


def test_geoparquet_with_options(sample_result: Result, tmp_path: pathlib.Path) -> None:
    result_with_geom = sample_result.with_geometry()

    out_path = tmp_path / "out_options.geoparquet"
    geoparquet(
        result_with_geom,
        out_path,
        compression="ZSTD",
        row_group_size=1000,
    )

    assert out_path.exists()
    gdf = gpd.read_parquet(out_path)

    assert "geometry" in gdf.columns
    assert len(gdf) == 2


def test_geojson_with_geometry(sample_result: Result, tmp_path: pathlib.Path) -> None:
    result_with_geom = sample_result.with_geometry()

    out_path = tmp_path / "out.json"
    geojson(result_with_geom, out_path)

    assert out_path.exists()
    gdf = gpd.read_file(out_path)

    assert "geometry" in gdf.columns
    assert gdf.geometry.name == "geometry"
    assert len(gdf) == 2


def test_geoparquet_options_partition(
    sample_result: Result, tmp_path: pathlib.Path
) -> None:
    result_with_geom = sample_result.with_geometry()
    import duckdb

    out_path = tmp_path / "out_partition1.geoparquet"
    geoparquet(result_with_geom, out_path, partition_by="mws_id")
    assert out_path.exists()

    out_path2 = tmp_path / "out_partition2.geoparquet"
    try:
        geoparquet(
            result_with_geom,
            out_path2,
            partition_by=["mws_id", "ndvi_mean"],
            unknown_bool=True,
        )
    except (duckdb.BinderException, duckdb.NotImplementedException):
        pass


def test_geojson_options(sample_result: Result, tmp_path: pathlib.Path) -> None:
    """Unknown kwargs are forwarded to the write engine; unrecognised ones raise
    ValueError (pyogrio) rather than silently being ignored.  The test simply
    verifies the call path is exercised without an unexpected exception type.
    """
    result_with_geom = sample_result.with_geometry()

    out_path = tmp_path / "out_opts.json"
    try:
        geojson(
            result_with_geom,
            out_path,
            overwrite=True,
            some_option="test_val",
            flag=False,
            number=10,
        )
    except ValueError:
        # pyogrio rejects unrecognised driver options — that's expected.
        pass


class TestGeojsonStreaming:
    @staticmethod
    def _result(sample_result: Result, rows: list[dict[str, Any]]) -> Result:
        res = sample_result.with_geometry()
        geom_col = res.entity.geometry_col
        data = pl.DataFrame(
            [
                {k: v for k, v in r.items() if k != "geom"} | {geom_col: r["geom"]}
                for r in rows
            ],
            schema_overrides={geom_col: pl.Binary},
        )
        return res._replace(data=data)

    def test_null_geometry_is_json_null(
        self, sample_result: Result, tmp_path: pathlib.Path
    ) -> None:
        res = self._result(
            sample_result,
            [
                {"mws_id": "a", "geom": shapely.Point(1, 2).wkb},
                {"mws_id": "b", "geom": None},
            ],
        )
        out = tmp_path / "out.geojson"
        geojson(res, out)
        features = json.loads(out.read_text(encoding="utf-8"))["features"]
        assert [f["geometry"] for f in features] == [
            {"type": "Point", "coordinates": [1.0, 2.0]},
            None,
        ]

    def test_many_batches_keep_every_row_in_order(
        self,
        sample_result: Result,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(formats, "_GEOJSON_BATCH_ROWS", 2)
        rows = [{"mws_id": str(i), "geom": shapely.Point(i, i).wkb} for i in range(7)]
        out = tmp_path / "out.geojson"
        geojson(self._result(sample_result, rows), out)
        features = json.loads(out.read_text(encoding="utf-8"))["features"]
        assert [f["properties"]["mws_id"] for f in features] == [
            str(i) for i in range(7)
        ]

    def test_seq_is_one_valid_feature_per_line(
        self,
        sample_result: Result,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(formats, "_GEOJSON_BATCH_ROWS", 2)
        rows = [{"mws_id": str(i), "geom": shapely.Point(i, 0).wkb} for i in range(5)]
        out = tmp_path / "out.geojsonl"
        geojson(self._result(sample_result, rows), out, driver="GeoJSONSeq")
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 5
        assert all(json.loads(line)["type"] == "Feature" for line in lines)

    def test_unicode_properties_survive(
        self, sample_result: Result, tmp_path: pathlib.Path
    ) -> None:
        name = "Pāngi\u2028line"
        res = self._result(
            sample_result, [{"mws_id": name, "geom": shapely.Point(0, 0).wkb}]
        )
        out = tmp_path / "out.geojson"
        geojson(res, out)
        features = json.loads(out.read_text(encoding="utf-8"))["features"]
        assert features[0]["properties"]["mws_id"] == name

    def test_empty_result_is_valid(
        self, sample_result: Result, tmp_path: pathlib.Path
    ) -> None:
        res = sample_result.with_geometry()
        res = res._replace(data=res.df().head(0))
        out = tmp_path / "out.geojson"
        geojson(res, out)
        assert json.loads(out.read_text(encoding="utf-8")) == {
            "type": "FeatureCollection",
            "features": [],
        }

    def test_binary_property_raises_before_writing(
        self, sample_result: Result, tmp_path: pathlib.Path
    ) -> None:
        res = self._result(
            sample_result,
            [{"mws_id": "a", "blob": b"\x00", "geom": shapely.Point(0, 0).wkb}],
        )
        out = tmp_path / "out.geojson"
        with pytest.raises(TypeError, match="blob"):
            geojson(res, out)
        assert not out.exists()


class TestDuckdbProxy:
    """``_configure_duckdb_proxy`` with fake proxy values; no network use."""

    def _settings(self, proxy: str) -> tuple[str, str, str]:
        import duckdb

        from core_lens.export.formats import _configure_duckdb_proxy

        conn = duckdb.connect()
        conn.execute("SET http_proxy = ?", [proxy])
        _configure_duckdb_proxy(conn)
        row = conn.execute(
            "SELECT current_setting('http_proxy'), "
            "current_setting('http_proxy_username'), "
            "current_setting('http_proxy_password')"
        ).fetchone()
        assert row is not None
        return (row[0], row[1], row[2])

    def test_url_with_credentials_is_split(self) -> None:
        got = self._settings("http://first.last:s3cret@10.0.0.1:3128")
        assert got == ("10.0.0.1:3128", "first.last", "s3cret")

    def test_percent_encoded_credentials_are_decoded(self) -> None:
        got = self._settings("http://user%40corp:p%3Ass@proxy.local:8080")
        assert got == ("proxy.local:8080", "user@corp", "p:ss")

    def test_url_without_credentials(self) -> None:
        assert self._settings("http://proxy.local:8080")[0] == "proxy.local:8080"

    def test_host_port_left_alone(self) -> None:
        assert self._settings("proxy.local:8080") == ("proxy.local:8080", "", "")

    def test_no_proxy_left_alone(self) -> None:
        assert self._settings("")[0] == ""
