"""Tests for the security fixes: SQL quoting, cache trust and URI redaction."""

import os
import pathlib
import pickle
from collections.abc import Iterator

import geopandas as gpd
import polars as pl
import pytest

from core_lens import cache
from core_lens.base.result import Result
from core_lens.schema.detection import SchemaDetectionError
from core_lens.export import geoparquet
from core_lens.export.formats import _copy_option, _quote_ident
from core_lens.schema.detection import _require_cols
from core_lens.utils.paths import redact_uri

posix_only = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX ownership")


class TestGeoparquetSql:
    def test_hostile_column_name_is_data(
        self, sample_result: Result, tmp_path: pathlib.Path
    ) -> None:
        evil = "x\" FROM range(1)) TO '/tmp/pwned.parquet'; --"
        res = sample_result.with_geometry()
        res = res._replace(data=res.df().rename({"ndvi_mean": evil}))
        out = tmp_path / "it's here.geoparquet"
        geoparquet(res, out)
        gdf = gpd.read_parquet(out)
        assert evil in gdf.columns
        assert len(gdf) == 2

    def test_partition_by_and_kv_metadata(
        self, sample_result: Result, tmp_path: pathlib.Path
    ) -> None:
        res = sample_result.with_geometry()
        out = tmp_path / "parts"
        geoparquet(res, out, partition_by="mws_id", kv_metadata={"src": "a'b"})
        assert sorted(p.name for p in out.iterdir()) == [
            "mws_id=13_001",
            "mws_id=13_002",
        ]

    def test_quote_ident(self) -> None:
        assert _quote_ident('a"b') == '"a""b"'

    @pytest.mark.parametrize(
        ("key", "value", "exc"),
        [
            ("compression; DROP", "zstd", ValueError),
            ("row_group_size", float("inf"), ValueError),
            ("partition_by", ["nope"], ValueError),
            ("compression", object(), TypeError),
        ],
    )
    def test_copy_option_rejects(self, key: str, value: object, exc: type) -> None:
        with pytest.raises(exc):
            _copy_option(key, value, ["mws_id"])

    def test_copy_option_renders(self) -> None:
        cols = ["a b"]
        assert _copy_option("compression", "it's", cols) == "COMPRESSION 'it''s'"
        assert _copy_option("overwrite", True, cols) == "OVERWRITE TRUE"
        assert _copy_option("row_group_size", 10, cols) == "ROW_GROUP_SIZE 10"
        assert _copy_option("partition_by", "a b", cols) == 'PARTITION_BY ("a b")'


@posix_only
class TestCacheTrust:
    @pytest.fixture
    def entry(self, tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
        d = tmp_path / "schema"
        d.mkdir(mode=0o700)
        f = d / "k.pkl"
        f.write_bytes(pickle.dumps({"ok": 1}))
        f.chmod(0o600)
        yield f

    def test_private_entry_loads(self, entry: pathlib.Path) -> None:
        assert cache._load(entry) == {"ok": 1}

    def test_group_writable_entry_refused(self, entry: pathlib.Path) -> None:
        entry.chmod(0o620)
        with pytest.raises(PermissionError):
            cache._load(entry)

    def test_shared_directory_refused(self, entry: pathlib.Path) -> None:
        entry.parent.chmod(0o777)
        with pytest.raises(PermissionError):
            cache._load(entry)

    def test_symlinked_entry_refused(self, entry: pathlib.Path) -> None:
        link = entry.parent / "link.pkl"
        link.symlink_to(entry)
        with pytest.raises(OSError):
            cache._load(link)

    def test_planted_entry_is_recomputed_not_loaded(
        self, tmp_path: pathlib.Path
    ) -> None:
        calls: list[int] = []

        @cache.persistent("schema", lambda x: [])
        def compute(x: int) -> int:
            calls.append(x)
            return x * 2

        cache.configure_cache(enabled=True, directory=tmp_path, data_version="t")
        try:
            assert compute(3) == 6
            (entry,) = (tmp_path / "schema").glob("*.pkl")
            (tmp_path / "schema").chmod(0o777)
            entry.write_bytes(pickle.dumps(999))
            assert compute(3) == 6
            assert calls == [3, 3]
        finally:
            (tmp_path / "schema").chmod(0o700)
            cache.configure_cache(enabled=False)


class TestRedactUri:
    @pytest.mark.parametrize(
        ("uri", "expected"),
        [
            ("s3://AKIA:se/cret@bucket/d", "s3://bucket/d"),
            (
                "s3://bucket/d?access_key=K&secret_key=S",
                "s3://bucket/d?access_key=***&secret_key=***",
            ),
            ("gs://bucket/d", "gs://bucket/d"),
            ("/home/u/data", "/home/u/data"),
        ],
    )
    def test_redact(self, uri: str, expected: str) -> None:
        assert redact_uri(uri) == expected

    def test_accepts_path(self) -> None:
        assert redact_uri(pathlib.Path("/home/u/data")) == "/home/u/data"

    def test_error_message_hides_credentials(self) -> None:
        with pytest.raises(SchemaDetectionError) as info:
            _require_cols(pl.Schema({"a": pl.Int64}), ["b"], "s3://K:SECRET@b/x")
        assert "SECRET" not in str(info.value)
