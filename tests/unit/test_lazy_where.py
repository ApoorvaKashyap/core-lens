"""View.where() reads nothing until materialised, and a static result scans once."""

import warnings
from typing import Any

import polars as pl
import pytest

from core_lens.base.view import View


@pytest.fixture()
def view(entity_cls_full: Any) -> View:
    entity = entity_cls_full()
    return View(
        keys=entity._index.select(entity.key_cols),
        entity=entity,
        entity_name="minimalmws",
    )


@pytest.fixture()
def scans(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    original = pl.scan_parquet

    def counting(source: Any, *a: Any, **kw: Any) -> pl.LazyFrame:
        seen.append(str(source))
        return original(source, *a, **kw)

    monkeypatch.setattr(pl, "scan_parquet", counting)
    return seen


def test_chained_where_collects_nothing(
    view: View, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = view.where(district="TestDistrict")

    def boom(self: pl.LazyFrame, *a: Any, **kw: Any) -> pl.DataFrame:
        raise AssertionError("where() collected a lazy frame")

    monkeypatch.setattr(pl.LazyFrame, "collect", boom)
    first.where(mws_id="13_001")


def test_static_result_matches_the_eager_keys(view: View) -> None:
    got = view.where(mws_id="13_001").static.df()
    assert got["mws_id"].to_list() == ["13_001"]
    assert view.where(district="TestDistrict").static.df().height == 2


def test_static_result_scans_the_file_once(view: View, scans: list[str]) -> None:
    res = view.where(mws_id="13_001").static
    scans.clear()
    res.df()
    assert len(scans) <= 1


def test_chained_where_narrows(view: View) -> None:
    out = view.where(district="TestDistrict").where(mws_id="13_002").static.df()
    assert out["mws_id"].to_list() == ["13_002"]


def test_keys_follow_the_filter_for_temporal_results(view: View) -> None:
    out = view.where(mws_id="13_001").annual.df()
    assert set(out["mws_id"]) == {"13_001"}
    assert out.height == 2


def test_between_and_spatial_join_keep_the_scope(view: View) -> None:
    scoped = view.where(mws_id="13_001")
    assert scoped.between("2021-01-01", "2021-12-31").static.df().height == 1
    assert scoped.spatial_join(view.entity, {"count": "count"}).static.df().height == 1


def test_empty_view_warns_once_when_collected(view: View) -> None:
    res = view.where(mws_id="nope").static
    with pytest.warns(UserWarning, match="the view is empty"):
        assert res.df().is_empty()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res.df()


def test_empty_view_warns_for_temporal_results(view: View) -> None:
    with pytest.warns(UserWarning, match="the view is empty"):
        view.where(mws_id="nope").annual.df()


def test_non_empty_view_does_not_warn(view: View) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        view.where(mws_id="13_001").static.df()
