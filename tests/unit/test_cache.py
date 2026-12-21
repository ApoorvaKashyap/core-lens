"""Tests for the optional persistent on-disk cache (core_lens.cache)."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import polars as pl
import pytest
import shapely

import core_lens
from core_lens import cache
from core_lens.aoi import AoI, _cached_resolve_boundary
from core_lens.base.entity import _cached_detect
from core_lens.places import _cached_place_table
from core_lens.utils import spatial


def _detect(static: pathlib.Path) -> Any:
    return _cached_detect(str(static), ("mws_id",), "geometry", None, None, ())


def _forbid(monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    def boom(*_: Any, **__: Any) -> Any:
        raise AssertionError(f"{target} should not run on a disk hit")

    monkeypatch.setattr(target, boom)


def _bump_mtime(path: pathlib.Path) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


class TestConfig:
    def test_off_by_default_writes_nothing(
        self, static_parquet: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        cache.configure_cache(enabled=False, directory=tmp_path / "c")
        _detect(static_parquet)
        assert not (tmp_path / "c" / "schema").exists()

    def test_env(self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
        monkeypatch.setenv("CORE_LENS_PERSISTENT_CACHE", "1")
        monkeypatch.setenv("CORE_LENS_CACHE_DIR", str(tmp_path / "envc"))
        monkeypatch.setenv("CORE_LENS_DATA_VERSION", "v7")
        cfg = cache._from_env()
        assert cfg.enabled and cfg.directory == tmp_path / "envc"
        assert cfg.data_version == "v7"
        monkeypatch.setenv("CORE_LENS_PERSISTENT_CACHE", "0")
        assert not cache._from_env().enabled

    def test_exported(self) -> None:
        assert core_lens.configure_cache is cache.configure_cache
        assert core_lens.cache_info is cache.cache_info
        assert core_lens.clear_cache is cache.clear_cache

    def test_sidecars_follow_directory(self, tmp_path: pathlib.Path) -> None:
        cache.configure_cache(enabled=False, directory=tmp_path / "side")
        sidecar = spatial._bbox_sidecar_path(str(tmp_path / "static.parquet"))
        assert sidecar is not None and sidecar.parent == tmp_path / "side"


class TestSchema:
    def test_disk_hit_skips_detection(
        self,
        static_parquet: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c")
        first = _detect(static_parquet)
        assert cache.cache_info()["kinds"]["schema"]["entries"] == 1

        cache.clear_cache(disk=False)
        _forbid(monkeypatch, "core_lens.schema.detection.detect")
        assert _detect(static_parquet) == first

    def test_data_change_invalidates(
        self,
        static_parquet: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c")
        _detect(static_parquet)
        cache.clear_cache(disk=False)
        _bump_mtime(static_parquet)
        _forbid(monkeypatch, "core_lens.schema.detection.detect")
        with pytest.raises(AssertionError, match="should not run"):
            _detect(static_parquet)

    def test_data_version_tag(
        self,
        static_parquet: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c", data_version="2025.1")
        _detect(static_parquet)
        cache.clear_cache(disk=False)
        _bump_mtime(static_parquet)
        _forbid(monkeypatch, "core_lens.schema.detection.detect")
        _detect(static_parquet)

        cache.clear_cache(disk=False)
        cache.configure_cache(directory=tmp_path / "c", data_version="2025.2")
        with pytest.raises(AssertionError, match="should not run"):
            _detect(static_parquet)

    def test_unreadable_entry_recomputed(
        self, static_parquet: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c")
        first = _detect(static_parquet)
        for f in (tmp_path / "c" / "schema").glob("*.pkl"):
            f.write_bytes(b"not a pickle")
        cache.clear_cache(disk=False)
        assert _detect(static_parquet) == first

    def test_partitioned_directory_fingerprint(self, tmp_path: pathlib.Path) -> None:
        d = tmp_path / "ds"
        (d / "year=2020").mkdir(parents=True)
        part = d / "year=2020" / "part.parquet"
        pl.DataFrame({"a": [1]}).write_parquet(part)
        before = cache.data_fingerprint(str(d))
        assert cache.data_fingerprint(str(d)) == before
        _bump_mtime(part)
        assert cache.data_fingerprint(str(d)) != before
        assert cache.data_fingerprint(str(tmp_path / "nope")) == "missing"


class TestBoundaryAndPlaces:
    def test_boundary_disk_hit(
        self,
        registered_entity_cls: Any,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c")
        args = (str(tmp_path), (), (("district", "TestDistrict"),))
        first = _cached_resolve_boundary(*args)
        assert cache.cache_info()["kinds"]["boundary"]["entries"] == 1

        cache.clear_cache(disk=False)
        _forbid(monkeypatch, "core_lens.aoi.pl.scan_parquet")
        assert _cached_resolve_boundary(*args) == first

    def test_aoi_end_to_end(
        self, registered_entity_cls: Any, tmp_path: pathlib.Path
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c")
        a = AoI(str(tmp_path), district="TestDistrict")
        cache.clear_cache(disk=False)
        b = AoI(str(tmp_path), district="TestDistrict")
        assert shapely.equals(a.geometry, b.geometry)
        kinds = cache.cache_info()["kinds"]
        assert kinds["boundary"]["entries"] >= 1
        assert kinds["places"]["entries"] >= 1

    def test_place_table_disk_hit(
        self,
        static_parquet: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c")
        first = _cached_place_table(str(static_parquet), (), ("district",), "n")
        cache.clear_cache(disk=False)
        _forbid(monkeypatch, "core_lens.places.pl.scan_parquet")
        again = _cached_place_table(str(static_parquet), (), ("district",), "n")
        assert again.equals(first)


class TestClear:
    def test_clear_disk(
        self, static_parquet: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        cache.configure_cache(directory=tmp_path / "c")
        _detect(static_parquet)
        (tmp_path / "c" / "abc.bbox_index.parquet").write_bytes(b"x")
        (tmp_path / "c" / "keep.txt").write_text("x")
        cache.clear_cache()
        info = cache.cache_info()
        assert all(k["entries"] == 0 for k in info["kinds"].values())
        assert not (tmp_path / "c" / "abc.bbox_index.parquet").exists()
        assert (tmp_path / "c" / "keep.txt").exists()
        assert _cached_detect.cache_info().currsize == 0
