"""Thread-safety of the process-wide settings: cache config, GPU flag, seasons."""

import pathlib
import threading
import warnings
from typing import Any

import polars as pl
import pytest

from core_lens import cache
from core_lens.utils import polars_utils, season


def test_gpu_failure_in_many_threads_warns_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 8
    barrier = threading.Barrier(n)
    original_collect = pl.LazyFrame.collect

    def mock_collect(self: Any, **kwargs: Any) -> Any:
        if isinstance(kwargs.get("engine"), pl.GPUEngine):
            barrier.wait(timeout=10)
            raise pl.exceptions.ComputeError("CUDA error: device lost")
        return original_collect(self, **kwargs)

    warned: list[str] = []
    monkeypatch.setattr(pl.LazyFrame, "collect", mock_collect)
    monkeypatch.setattr(polars_utils, "_GPU_AVAILABLE", True)
    monkeypatch.setattr(warnings, "warn", lambda msg, *a, **k: warned.append(str(msg)))

    heights: list[int] = []

    def run() -> None:
        heights.append(polars_utils.collect_lf(pl.LazyFrame({"a": [1, 2]})).height)

    threads = [threading.Thread(target=run) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert heights == [2] * n
    assert len(warned) == 1
    assert polars_utils._GPU_AVAILABLE is False


def test_gpu_probe_runs_once_across_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(polars_utils, "_GPU_AVAILABLE", None)
    results: list[bool] = []
    threads = [
        threading.Thread(target=lambda: results.append(polars_utils._gpu_available()))
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(results)) == 1


def test_cache_call_uses_one_config_snapshot(tmp_path: pathlib.Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"

    def sources(x: int) -> list[tuple[str, str]]:
        # Another thread reconfiguring in the middle of this call.
        cache.configure_cache(enabled=True, directory=second)
        return []

    @cache.persistent("schema", sources)
    def compute(x: int) -> int:
        return x + 1

    cache.configure_cache(enabled=True, directory=first)
    try:
        assert compute(1) == 2
        assert list((first / "schema").glob("*.pkl"))
        assert not (second / "schema").exists()
    finally:
        cache.configure_cache(enabled=False)


def test_cache_config_is_immutable() -> None:
    with pytest.raises(AttributeError):
        cache._config.enabled = True  # type: ignore[misc]


def test_default_season_config_is_shared() -> None:
    a = season._default_season_config()
    assert a is season._default_season_config()
    assert a is season._DEFAULT_SEASON_CONFIG
