import polars as pl
import pytest
from core_lens.utils.polars_utils import scan_with_key_filter
from typing import Any


def test_scan_with_key_filter_composite_key(tmp_path: Any) -> None:
    p = tmp_path / "test.parquet"
    pl.DataFrame({"id1": [1, 2], "id2": [3, 4], "val": ["A", "B"]}).write_parquet(p)

    key_values = pl.DataFrame({"id1": [2], "id2": [4]})
    lf = scan_with_key_filter(str(p), ["id1", "id2"], key_values)
    res = lf.collect(engine="in-memory")
    assert res.height == 1
    assert res["val"][0] == "B"


def test_collect_lf(tmp_path: Any, monkeypatch: Any) -> None:
    from core_lens.utils.polars_utils import collect_lf, _gpu_available
    import sys

    monkeypatch.setitem(sys.modules, "cudf_polars", None)

    # reset cache
    from core_lens.utils import polars_utils

    polars_utils._GPU_AVAILABLE = None

    p = tmp_path / "test.parquet"
    pl.DataFrame({"val": [1, 2, 3]}).write_parquet(p)
    lf = pl.scan_parquet(str(p))
    df = collect_lf(lf)
    assert df.height == 3
    assert not _gpu_available()


def test_gpu_available_caching(monkeypatch: Any) -> None:
    from core_lens.utils import polars_utils
    import sys

    monkeypatch.setitem(sys.modules, "cudf_polars", None)

    polars_utils._GPU_AVAILABLE = None
    assert not polars_utils._gpu_available()
    assert polars_utils._GPU_AVAILABLE is False


def test_gpu_probe_prints_nothing(monkeypatch: Any, capsys: Any) -> None:
    from core_lens.utils import polars_utils

    monkeypatch.setattr(polars_utils, "_GPU_AVAILABLE", None)
    polars_utils._gpu_available()
    assert capsys.readouterr().out == ""


def test_gpu_compute_error(monkeypatch: Any) -> None:
    from core_lens.utils import polars_utils
    import polars as pl

    monkeypatch.setattr(polars_utils, "_GPU_AVAILABLE", True)

    original_collect = pl.LazyFrame.collect

    def mock_collect(self: Any, **kwargs: Any) -> Any:
        if isinstance(kwargs.get("engine"), pl.GPUEngine):
            raise pl.exceptions.ComputeError("CUDA out of memory")
        return original_collect(self, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", mock_collect)

    lf = pl.LazyFrame({"a": [1, 2, 3]})
    with pytest.warns(RuntimeWarning, match="falling back to CPU"):
        df = polars_utils.collect_lf(lf)
    assert df.height == 3
    assert polars_utils._GPU_AVAILABLE is False


def test_gpu_compute_error_other(monkeypatch: Any) -> None:
    from core_lens.utils import polars_utils
    import polars as pl

    monkeypatch.setattr(polars_utils, "_GPU_AVAILABLE", True)

    original_collect = pl.LazyFrame.collect

    def mock_collect(self: Any, **kwargs: Any) -> Any:
        if isinstance(kwargs.get("engine"), pl.GPUEngine):
            raise pl.exceptions.ComputeError("Other error")
        return original_collect(self, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", mock_collect)

    lf = pl.LazyFrame({"a": [1, 2, 3]})
    with pytest.raises(pl.exceptions.ComputeError, match="Other error"):
        polars_utils.collect_lf(lf)


def test_cast_filter_values() -> None:
    from core_lens.utils.polars_utils import cast_filter_values

    # Scalar casting
    assert cast_filter_values("42", pl.Int64) == 42
    assert isinstance(cast_filter_values("42", pl.Int64), int)
    assert cast_filter_values(123, pl.String) == "123"

    # List casting
    res_list = cast_filter_values(["1", "2", "3"], pl.Int64)
    assert res_list == [1, 2, 3]
    assert all(isinstance(x, int) for x in res_list)

    # List column inner dtype casting
    res_inner = cast_filter_values(["10", "20"], pl.List(pl.Int32))
    assert res_inner == [10, 20]

    # None and empty
    assert cast_filter_values(None, pl.Int64) is None
    assert cast_filter_values([1, 2], None) == [1, 2]
    assert cast_filter_values([], pl.Int64) == []


def test_scan_with_key_filter_type_alignment(tmp_path: Any) -> None:
    p = tmp_path / "typed.parquet"
    # Column 'id' stored as Int64
    pl.DataFrame(
        {"id": pl.Series([10, 20, 30], dtype=pl.Int64), "val": ["x", "y", "z"]}
    ).write_parquet(p)

    # Query with Int32 keys
    key_values = pl.DataFrame({"id": pl.Series([20], dtype=pl.Int32)})
    lf = scan_with_key_filter(str(p), ["id"], key_values)
    res = lf.collect(engine="in-memory")
    assert res.height == 1
    assert res["val"][0] == "y"


class TestStaleSidecars:
    """B1 cleanup: sidecars left inside data dirs by older versions are skipped."""

    @staticmethod
    def _dataset(root: Any, with_sidecar: bool = True) -> str:
        for b in (1, 2):
            part = root / f"basin={b}"
            part.mkdir(parents=True)
            pl.DataFrame(
                {"mws_id": [f"{b}_1", f"{b}_2"], "v": [1.0, 2.0]}
            ).write_parquet(part / "part-0.parquet")
        if with_sidecar:
            pl.DataFrame({"mws_id": ["x"], "minx": [0.0]}).write_parquet(
                root / "static.bbox_index.parquet"
            )
        return str(root)

    def test_plain_scan_fails_on_stale_sidecar(self, tmp_path: Any) -> None:
        path = self._dataset(tmp_path / "d")
        with pytest.raises(Exception):
            pl.scan_parquet(path).collect()

    def test_scan_parquet_skips_sidecar_and_keeps_hive(self, tmp_path: Any) -> None:
        from core_lens.utils.polars_utils import scan_parquet

        path = self._dataset(tmp_path / "d")
        with pytest.warns(UserWarning, match="safe to delete"):
            df = scan_parquet(path).collect()
        assert sorted(df.columns) == ["basin", "mws_id", "v"]
        assert df.height == 4

    def test_scan_parquet_respects_explicit_hive_false(self, tmp_path: Any) -> None:
        from core_lens.utils.polars_utils import scan_parquet

        path = self._dataset(tmp_path / "d")
        with pytest.warns(UserWarning):
            df = scan_parquet(path, hive_partitioning=False).collect()
        assert df.columns == ["mws_id", "v"]

    def test_read_parquet_skips_sidecar(self, tmp_path: Any) -> None:
        from core_lens.utils.polars_utils import read_parquet

        path = self._dataset(tmp_path / "d")
        with pytest.warns(UserWarning):
            df = read_parquet(path, columns=["mws_id"])
        assert df.height == 4

    def test_parquet_scan_path_lists_files_without_sidecar(self, tmp_path: Any) -> None:
        from core_lens.utils.polars_utils import parquet_scan_path

        path = self._dataset(tmp_path / "d")
        with pytest.warns(UserWarning):
            src = parquet_scan_path(path)
        assert isinstance(src, list)
        assert len(src) == 2
        assert not any(f.endswith(".bbox_index.parquet") for f in src)
        assert pl.scan_parquet(src).collect().height == 4

    def test_clean_dir_unchanged_and_silent(self, tmp_path: Any) -> None:
        import warnings

        from core_lens.utils.polars_utils import parquet_scan_path, scan_parquet

        path = self._dataset(tmp_path / "d", with_sidecar=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert parquet_scan_path(path) == f"{path}/**/*.parquet"
            assert sorted(scan_parquet(path).collect().columns) == [
                "basin",
                "mws_id",
                "v",
            ]

    def test_warns_once_per_path(self, tmp_path: Any) -> None:
        import warnings

        from core_lens.utils.polars_utils import scan_parquet

        path = self._dataset(tmp_path / "d")
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            scan_parquet(path)
            scan_parquet(path)
        assert sum("safe to delete" in str(w.message) for w in rec) == 1

    def test_schema_detection_and_key_scan(self, tmp_path: Any) -> None:
        from core_lens.utils.polars_utils import cached_read_schema

        path = self._dataset(tmp_path / "d")
        with pytest.warns(UserWarning):
            assert "minx" not in cached_read_schema(path)
        keys = pl.DataFrame({"mws_id": ["2_1"]})
        assert scan_with_key_filter(path, ["mws_id"], keys).collect().height == 1


def test_cast_filter_values_rejects_unconvertible() -> None:
    from core_lens.utils.polars_utils import build_filter_expr, cast_filter_values

    with pytest.raises(
        ValueError, match="Cannot filter column 'n' of type Int64 by 'abc'"
    ):
        cast_filter_values("abc", pl.Int64, column="n")
    with pytest.raises(ValueError, match="column 'n'"):
        build_filter_expr({"n": ["1", "x"]}, {"n": pl.Int64})
