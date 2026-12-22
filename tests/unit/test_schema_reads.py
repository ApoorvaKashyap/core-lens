"""Parquet schemas are read once per file or result, not on every call."""

import pathlib
from typing import Any

import polars as pl
import pytest

from core_lens.base.result import Result
from core_lens.schema.profile import Resolution
from core_lens.utils.polars_utils import (
    _cached_schema_internal,
    scan_with_key_filter,
)


@pytest.fixture()
def schema_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = pl.LazyFrame.collect_schema

    def counting(self: pl.LazyFrame, *a: Any, **kw: Any) -> pl.Schema:
        calls.append(1)
        return original(self, *a, **kw)

    monkeypatch.setattr(pl.LazyFrame, "collect_schema", counting)
    return calls


def test_result_schema_is_computed_once(
    entity_cls: Any, annual_parquet: pathlib.Path, schema_calls: list[int]
) -> None:
    res = Result(
        data=pl.scan_parquet(annual_parquet),
        resolution=Resolution.ANNUAL,
        has_geometry=False,
        key_cols=["mws_id"],
        entity_name="mws",
        entity=entity_cls(),
    )
    for _ in range(3):
        assert "year" in res.columns
        assert res.schema["year"] == pl.Int64
    assert len(schema_calls) == 1


def test_key_scan_reuses_the_cached_file_schema(
    annual_parquet: pathlib.Path, schema_calls: list[int]
) -> None:
    _cached_schema_internal.cache_clear()
    keys = pl.DataFrame({"mws_id": ["13_001"]})
    for _ in range(3):
        scan_with_key_filter(str(annual_parquet), ["mws_id"], keys).collect()
    assert len(schema_calls) == 1
