"""Tests for errors that suggest alternatives (``core_lens.errors``)."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from core_lens.base.result import Result
from core_lens.errors import UnknownColumnError, check_columns, expr_columns, suggest
from core_lens.schema.profile import Resolution


def _result(entity: Any) -> Result:
    df = pl.DataFrame(
        {
            "mws_id": ["a", "a", "b", "b"],
            "year": [2021, 2022, 2021, 2022],
            "dw_precipitation": [1.0, 2.0, 3.0, 4.0],
            "ndvi_mean": [0.1, 0.2, 0.3, 0.4],
        }
    )
    return Result(
        data=df,
        resolution=Resolution.ANNUAL,
        has_geometry=False,
        key_cols=["mws_id"],
        entity_name="mws",
        entity=entity,
    )


class TestSuggest:
    def test_case_insensitive_first(self) -> None:
        assert suggest("NDVI_MEAN", ["ndvi_max", "ndvi_mean"])[0] == "ndvi_mean"

    def test_substring(self) -> None:
        assert suggest("precipitation", ["dw_precipitation", "year"]) == [
            "dw_precipitation"
        ]

    def test_spelling(self) -> None:
        assert suggest("ndvi_maen", ["ndvi_mean", "year"]) == ["ndvi_mean"]

    def test_short_names_no_substring_noise(self) -> None:
        assert suggest("n", ["ndvi_mean", "year"]) == []


class TestUnknownColumnError:
    def test_is_value_error_and_polars_error(self) -> None:
        with pytest.raises(ValueError):
            check_columns(["x"], ["y"], "ctx")
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            check_columns(["x"], ["y"], "ctx")

    def test_attributes_and_message(self) -> None:
        with pytest.raises(UnknownColumnError) as exc:
            check_columns(["ndvi", "year"], ["ndvi_mean", "year"], "Ctx.m")
        err = exc.value
        assert err.missing == ["ndvi"]
        assert err.suggestions == {"ndvi": ["ndvi_mean"]}
        assert "Ctx.m: unknown column" in str(err)
        assert "did you mean ['ndvi_mean']" in str(err)
        assert "Available columns: [ndvi_mean, year]" in str(err)

    def test_long_available_list_truncated(self) -> None:
        cols = [f"c{i:03d}" for i in range(100)]
        with pytest.raises(UnknownColumnError, match=r"\(60 more\)"):
            check_columns(["zzz"], cols, "ctx")


def test_expr_columns_ignores_selectors() -> None:
    assert expr_columns(pl.col("a") + pl.col("b"), pl.col("a")) == ["a", "b"]
    assert expr_columns(pl.all(), pl.col("^nd.*$"), pl.len()) == []


class TestResultChecks:
    def test_derive_unknown_column(self, entity_cls: Any) -> None:
        with pytest.raises(UnknownColumnError, match="Result.derive") as exc:
            _result(entity_cls()).derive("x", pl.col("precipitation") * 2)
        assert exc.value.suggestions["precipitation"] == ["dw_precipitation"]

    def test_derive_known_and_regex_ok(self, entity_cls: Any) -> None:
        out = _result(entity_cls()).derive("x", pl.col("ndvi_mean") * 2)
        assert "x" in out.columns
        _result(entity_cls()).derive("y", pl.sum_horizontal(pl.col("^ndvi_.*$")))

    def test_derive_chained_column_visible(self, entity_cls: Any) -> None:
        r = _result(entity_cls()).derive("x", pl.col("ndvi_mean") * 2)
        assert "z" in r.derive("z", pl.col("x") + 1).columns

    def test_aggregate_unknown_column(self, entity_cls: Any) -> None:
        with pytest.raises(UnknownColumnError, match="Result.aggregate"):
            _result(entity_cls()).aggregate(pl.mean("ndvi"), by="year")


class TestStatsChecks:
    @pytest.mark.parametrize(
        ("call", "method"),
        [
            (lambda s: s.describe(columns=["ndvi"]), "describe"),
            (lambda s: s.correlate(["ndvi_mean", "rain"]), "correlate"),
            (lambda s: s.test(column="ndvi", against=0.0), "test"),
            (lambda s: s.test(column="ndvi_mean", groups="zone"), "test"),
            (lambda s: s.change("ndvi", 2021, 2022), "change"),
            (
                lambda s: s.anomaly("ndvi", mode="cross_sectional", method=None),
                "anomaly",
            ),
            (lambda s: s.similarity(target="a", columns={"ndvi": None}), "similarity"),
        ],
    )
    def test_unknown_column_raises(
        self, entity_cls: Any, call: Any, method: str
    ) -> None:
        with pytest.raises(UnknownColumnError, match=f"StatsNamespace.{method}"):
            call(_result(entity_cls()).stats)


def test_entity_where_unknown_key_suggests(entity_cls: Any) -> None:
    with pytest.raises(UnknownColumnError, match="not a registered entity name") as exc:
        entity_cls().where(distrct="TestDistrict")
    assert exc.value.suggestions["distrct"] == ["district"]
