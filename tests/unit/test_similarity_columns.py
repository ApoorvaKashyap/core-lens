"""similarity() collects only the key and the feature columns, never geometry."""

from typing import Any

import polars as pl
import pytest

from core_lens.utils.polars_utils import collect_lf
from core_lens.base.result import Result
from core_lens.schema.profile import Resolution

from conftest import _make_entity_cls


def test_static_similarity_projects_only_feature_columns(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    static = tmp_path / "static.parquet"
    pl.DataFrame(
        {
            "mws_id": ["a", "b", "c"],
            "district": ["d"] * 3,
            "geometry": [b"\x00"] * 3,
            "te_x": [1.0, 2.0, 4.0],
            "te_y": [3.0, 1.0, 2.0],
            "unused": [0, 0, 0],
        }
    ).write_parquet(static)
    entity = _make_entity_cls(static)()
    result = Result(
        data=pl.scan_parquet(static),
        resolution=Resolution.STATIC,
        has_geometry=True,
        key_cols=["mws_id"],
        entity_name="mws",
        entity=entity,
    )
    plans: list[str] = []
    original = collect_lf

    def spy(lf: pl.LazyFrame, *a: Any, **kw: Any) -> pl.DataFrame:
        plans.append(lf.explain())
        return original(lf, *a, **kw)

    monkeypatch.setattr("core_lens.base.namespaces.stats._common.collect_lf", spy)
    out = result.stats.similarity(target="a", columns={"te_x": None, "te_y": None})
    assert "similarity_score" in out.df().columns
    assert any("PROJECT 3/6 COLUMNS" in p for p in plans), plans
