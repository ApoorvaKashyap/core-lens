"""Tests for the R7 accessors, A1 (from_frame/filter/join) and A2 (period change)."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from core_lens.base.namespaces.stats import AnomalyCrossMethod, ChangeMethod, TestMethod
from core_lens.base.result import Result
from core_lens.base.view import View
from core_lens.errors import UnknownColumnError
from core_lens.schema.profile import Resolution


def _annual(entity: Any, **cols: list[Any]) -> Result:
    data = {
        "mws_id": ["a", "a", "b", "b"],
        "year": [2021, 2022, 2021, 2022],
        "ndvi": [0.1, 0.2, 0.3, 0.4],
    }
    data.update(cols)
    return Result(
        data=pl.DataFrame(data),
        resolution=Resolution.ANNUAL,
        has_geometry=False,
        key_cols=["mws_id"],
        entity_name="mws",
        entity=entity,
    )


class TestAccessors:
    def test_collect_is_df(self, entity_cls: Any) -> None:
        r = _annual(entity_cls())
        assert r.collect().equals(r.df())

    def test_schema_property(self, entity_cls: Any) -> None:
        schema = _annual(entity_cls()).schema
        assert isinstance(schema, pl.Schema)
        assert schema["ndvi"] == pl.Float64

    @pytest.mark.parametrize("name", ["stats", "df", "collect", "derive", "schema"])
    def test_result_attribute_on_view_explains(
        self, entity_cls_full: Any, name: str
    ) -> None:
        view = View(
            keys=pl.DataFrame({"mws_id": ["a"]}),
            entity=entity_cls_full(),
            entity_name="mws",
        )
        with pytest.raises(AttributeError, match=rf"view\.annual\.{name}"):
            getattr(view, name)

    def test_view_unknown_attribute_is_plain(self, entity_cls: Any) -> None:
        view = View(
            keys=pl.DataFrame({"mws_id": ["a"]}), entity=entity_cls(), entity_name="mws"
        )
        assert not hasattr(view, "no_such_thing")
        assert not hasattr(view, "stats")


class TestFromFrame:
    def test_wraps_frame_like_result(self, entity_cls: Any) -> None:
        r = _annual(entity_cls())
        sub = Result.from_frame(r.df().filter(pl.col("ndvi") > 0.15), like=r)
        assert sub.df().height == 3
        assert (sub.resolution, sub.key_cols, sub.entity_name) == (
            Resolution.ANNUAL,
            ["mws_id"],
            "mws",
        )
        assert sub.has_geometry is False
        assert sub.stats.describe(["ndvi"]).df()["count"][0] == 3

    def test_missing_key_raises(self, entity_cls: Any) -> None:
        r = _annual(entity_cls())
        with pytest.raises(UnknownColumnError, match="Result.from_frame"):
            Result.from_frame(pl.DataFrame({"id": ["a"]}), like=r)

    def test_overrides(self, entity_cls: Any) -> None:
        r = _annual(entity_cls())
        out = Result.from_frame(
            pl.DataFrame({"year": [2021]}),
            like=r,
            key_cols=["year"],
            resolution=Resolution.STATIC,
            metadata={"x": 1},
        )
        assert (out.key_cols, out.resolution, out.metadata) == (
            ["year"],
            Resolution.STATIC,
            {"x": 1},
        )


class TestFilter:
    def test_expressions_and_constraints(self, entity_cls: Any) -> None:
        out = _annual(entity_cls()).filter(pl.col("ndvi") > 0.15, year=2022)
        assert out.df()["mws_id"].to_list() == ["a", "b"]

    def test_unknown_column(self, entity_cls: Any) -> None:
        with pytest.raises(UnknownColumnError, match="Result.filter"):
            _annual(entity_cls()).filter(pl.col("ndvii") > 0)
        with pytest.raises(UnknownColumnError, match="'yr'"):
            _annual(entity_cls()).filter(yr=2022)


class TestJoin:
    def test_default_on_keys_and_year(self, entity_cls: Any) -> None:
        left = _annual(entity_cls())
        right = _annual(entity_cls(), ndvi=[1.0, 2.0, 3.0, 4.0]).derive(
            "rain", pl.col("ndvi")
        )
        out = left.join(right.filter(year=2022))
        df = out.df()
        assert df.height == 4
        assert df.filter(pl.col("year") == 2021)["rain"].null_count() == 2
        assert "ndvi_right" in df.columns
        assert out.key_cols == ["mws_id"]

    def test_join_frame_on_key_with_dtype_alignment(self, entity_cls: Any) -> None:
        labels = pl.DataFrame({"mws_id": ["b"], "label": ["recovered"]})
        out = _annual(entity_cls()).join(labels, on="mws_id", how="inner")
        assert out.df()["label"].to_list() == ["recovered", "recovered"]

    def test_full_join_coalesces_keys(self, entity_cls: Any) -> None:
        other = pl.DataFrame({"mws_id": ["c"], "year": [2021], "x": [1]})
        df = _annual(entity_cls()).join(other, how="full").df()
        assert "mws_id_right" not in df.columns
        assert set(df["mws_id"].to_list()) == {"a", "b", "c"}

    def test_missing_join_column(self, entity_cls: Any) -> None:
        with pytest.raises(UnknownColumnError, match="the other frame"):
            _annual(entity_cls()).join(pl.DataFrame({"id": ["a"]}))

    def test_no_keys_requires_on(self, entity_cls: Any) -> None:
        total = _annual(entity_cls()).aggregate(pl.mean("ndvi"), by="all")
        with pytest.raises(ValueError, match="pass on="):
            total.join(pl.DataFrame({"x": [1]}))


class TestChangePeriods:
    @staticmethod
    def _series(entity: Any) -> Result:
        return Result(
            data=pl.DataFrame(
                {
                    "mws_id": ["a"] * 6 + ["b"] * 6,
                    "year": list(range(2015, 2021)) * 2,
                    "ndvi": [
                        1.0,
                        2.0,
                        3.0,
                        4.0,
                        5.0,
                        9.0,
                        2.0,
                        2.0,
                        2.0,
                        2.0,
                        None,
                        3.0,
                    ],
                }
            ),
            resolution=Resolution.ANNUAL,
            has_geometry=False,
            key_cols=["mws_id"],
            entity_name="mws",
            entity=entity,
        )

    def test_period_against_year(self, entity_cls: Any) -> None:
        out = self._series(entity_cls()).stats.change(
            "ndvi", from_period=(2015, 2019), to_period=2020
        )
        df = out.df().sort("mws_id")
        assert df.columns == [
            "mws_id",
            "period_from",
            "period_to",
            "value_from",
            "value_to",
            "n_from",
            "n_to",
            "change",
            "pct_change",
        ]
        assert df["period_from"].to_list() == ["2015-2019"] * 2
        assert df["period_to"].to_list() == ["2020"] * 2
        assert df["value_from"].to_list() == pytest.approx([3.0, 2.0])
        assert df["n_from"].to_list() == [5, 4]
        assert df["change"].to_list() == pytest.approx([6.0, 1.0])
        assert out.metadata["from_period"] == (2015, 2019)

    def test_two_periods_percentage(self, entity_cls: Any) -> None:
        df = (
            self._series(entity_cls())
            .stats.change(
                "ndvi", (2015, 2016), (2019, 2020), method=ChangeMethod.PERCENTAGE
            )
            .df()
            .sort("mws_id")
        )
        assert df["value_to"].to_list() == pytest.approx([7.0, 3.0])
        assert df["pct_change"].to_list() == pytest.approx([366.666666, 50.0])

    def test_single_years_keep_old_schema(self, entity_cls: Any) -> None:
        df = self._series(entity_cls()).stats.change("ndvi", 2015, 2020).df()
        assert df.columns == [
            "mws_id",
            "year_from",
            "year_to",
            "value_from",
            "value_to",
            "change",
            "pct_change",
        ]

    def test_trend_rejects_periods(self, entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="TREND takes single years"):
            self._series(entity_cls()).stats.change(
                "ndvi", (2015, 2016), 2020, method=ChangeMethod.TREND
            )

    @pytest.mark.parametrize(
        "bad", [(2020, 2015), (2015,), "2015", (2015.0, 2016), True]
    )
    def test_malformed_period(self, entity_cls: Any, bad: Any) -> None:
        with pytest.raises(ValueError, match="from_period must be"):
            self._series(entity_cls()).stats.change("ndvi", bad, 2020)


class TestStatsExpressions:
    """A5: Polars expressions wherever a stats method takes a column."""

    @staticmethod
    def _res(entity: Any) -> Result:
        return _annual(entity, rain=[1.0, 2.0, 4.0, 8.0], store=[0.5, 1.0, 1.0, 4.0])

    def test_describe_expression(self, entity_cls: Any) -> None:
        ratio = (pl.col("store") / pl.col("rain")).alias("store_per_rain")
        out = self._res(entity_cls()).stats.describe([ratio, "ndvi"])
        df = out.df()
        assert df["column"].to_list() == ["store_per_rain", "ndvi"]
        assert df["mean"][0] == pytest.approx((0.5 + 0.5 + 0.25 + 0.5) / 4)
        assert "store_per_rain" in out.metadata["expressions"]

    def test_correlate_expression_and_control(self, entity_cls: Any) -> None:
        r = self._res(entity_cls())
        expr_out = r.stats.correlate(
            [(pl.col("store") * 2).alias("store2"), "rain"],
            controls=[(pl.col("ndvi") + 0).alias("ndvi0")],
        )
        name_out = (
            r.derive("store2", pl.col("store") * 2)
            .derive("ndvi0", pl.col("ndvi") + 0)
            .stats.correlate(["store2", "rain"], controls=["ndvi0"])
        )
        assert expr_out.df()["correlation"][0] == pytest.approx(
            name_out.df()["correlation"][0]
        )
        assert set(expr_out.metadata["expressions"]) == {"store2", "ndvi0"}
        assert expr_out.metadata["controls"] == ["ndvi0"]

    def test_change_test_anomaly_accept_expressions(self, entity_cls: Any) -> None:
        r = self._res(entity_cls())
        ratio = (pl.col("store") / pl.col("rain")).alias("ratio")
        ch = r.stats.change(ratio, 2021, 2022).df().sort("mws_id")
        assert ch["change"].to_list() == pytest.approx([0.0, 0.25])
        t = r.stats.test(ratio, against=0.0, method=TestMethod.T_TEST)
        assert t.metadata["expressions"] == {"ratio": str(ratio)}
        a = r.stats.anomaly(
            ratio, mode="cross_sectional", method=AnomalyCrossMethod.ZSCORE, min_obs=2
        )
        assert "anomaly_score" in a.df().columns

    def test_bare_column_expression_is_plain_name(self, entity_cls: Any) -> None:
        out = self._res(entity_cls()).stats.describe([pl.col("ndvi")])
        assert out.df()["column"].to_list() == ["ndvi"]
        assert "expressions" not in out.metadata

    def test_unaliased_expression_rejected(self, entity_cls: Any) -> None:
        with pytest.raises(ValueError, match=r"\.alias"):
            self._res(entity_cls()).stats.describe([pl.col("store") / pl.col("rain")])

    def test_duplicate_alias_rejected(self, entity_cls: Any) -> None:
        e = (pl.col("store") + 1).alias("x")
        with pytest.raises(ValueError, match="already used"):
            self._res(entity_cls()).stats.correlate([e, e])

    def test_unknown_column_in_expression(self, entity_cls: Any) -> None:
        with pytest.raises(UnknownColumnError, match="'storage'"):
            self._res(entity_cls()).stats.change(
                (pl.col("storage") * 2).alias("s2"), 2021, 2022
            )

    def test_non_expression_rejected(self, entity_cls: Any) -> None:
        with pytest.raises(TypeError, match="Polars expression"):
            self._res(entity_cls()).stats.describe([42])  # type: ignore[list-item]


class TestSimilarityMultiTarget:
    """A4: several targets, exact matching, candidate pool, standardisation."""

    @staticmethod
    def _res(entity: Any) -> Result:
        return Result(
            data=pl.DataFrame(
                {
                    "mws_id": ["t1", "t2", "a1", "a2", "a3", "a4"],
                    "aquifer": [
                        "hard",
                        "alluvial",
                        "hard",
                        "hard",
                        "alluvial",
                        "alluvial",
                    ],
                    "x": [0.0, 10.0, 0.1, 5.0, 10.2, 0.05],
                    "y": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    "recovered": [False, False, True, True, True, True],
                }
            ),
            resolution=Resolution.STATIC,
            has_geometry=False,
            key_cols=["mws_id"],
            entity_name="mws",
            entity=entity,
        )

    def test_targets_match_on_candidates(self, entity_cls: Any) -> None:
        out = self._res(entity_cls()).stats.similarity(
            targets=["t1", "t2"],
            columns=["x"],
            match_on=["aquifer"],
            candidates=pl.col("recovered"),
            standardise=False,
            top_n=1,
        )
        df = out.df()
        assert df.columns == ["target", "match", "similarity_score", "distance", "rank"]
        assert dict(zip(df["target"], df["match"])) == {"t1": "a1", "t2": "a3"}
        assert df["distance"].to_list() == pytest.approx([0.1, 0.2])
        assert out.metadata["match_on"] == ["aquifer"]
        assert out.metadata["targets"] == ["t1", "t2"]

    def test_without_match_on_nearest_wins(self, entity_cls: Any) -> None:
        df = (
            self._res(entity_cls())
            .stats.similarity(targets=["t1"], columns=["x"], standardise=False, top_n=2)
            .df()
        )
        assert df["match"].to_list() == ["a4", "a1"]
        assert df["rank"].to_list() == [1, 2]

    def test_candidate_list_and_short_pool(self, entity_cls: Any) -> None:
        df = (
            self._res(entity_cls())
            .stats.similarity(
                targets=["t1"], columns=["x"], candidates=["a2", "t1"], top_n=5
            )
            .df()
        )
        assert df["match"].to_list() == ["a2"]

    def test_single_target_keeps_layout(self, entity_cls: Any) -> None:
        df = (
            self._res(entity_cls())
            .stats.similarity(target="t1", columns={"x": None}, top_n=10)
            .df()
        )
        assert df.columns == ["mws_id", "similarity_score", "rank"]
        assert "t1" not in df["mws_id"].to_list()
        assert df.height == 5

    def test_expression_feature(self, entity_cls: Any) -> None:
        out = self._res(entity_cls()).stats.similarity(
            targets=["t1"], columns=[(pl.col("x") * 2).alias("x2")], top_n=1
        )
        assert out.df()["match"].to_list() == ["a4"]
        assert "x2" in out.metadata["expressions"]

    def test_missing_targets_skipped_or_raise(self, entity_cls: Any) -> None:
        r = self._res(entity_cls())
        with pytest.warns(UserWarning, match="skipped 1 target"):
            out = r.stats.similarity(targets=["t1", "ghost"], columns=["x"], top_n=1)
        assert out.metadata["targets_skipped"] == ["ghost"]
        with pytest.raises(ValueError, match="none of the targets"):
            r.stats.similarity(targets=["ghost"], columns=["x"])

    def test_target_and_targets_exclusive(self, entity_cls: Any) -> None:
        r = self._res(entity_cls())
        with pytest.raises(ValueError, match="exactly one of target"):
            r.stats.similarity(columns=["x"])
        with pytest.raises(ValueError, match="exactly one of target"):
            r.stats.similarity("t1", ["x"], targets=["t2"])

    def test_time_varying_match_on_rejected(self, entity_cls: Any) -> None:
        r = _annual(entity_cls(), cls=["p", "q", "p", "p"])
        with pytest.raises(ValueError, match="vary within an entity"):
            r.stats.similarity(targets=["a"], columns=["ndvi"], match_on=["cls"])

    def test_annual_rows_averaged_per_entity(self, entity_cls: Any) -> None:
        df = (
            _annual(entity_cls())
            .stats.similarity(target="a", columns=["ndvi"], top_n=5)
            .df()
        )
        assert df["mws_id"].to_list() == ["b"]

    def test_unknown_match_column(self, entity_cls: Any) -> None:
        with pytest.raises(UnknownColumnError, match="'aquifr'"):
            self._res(entity_cls()).stats.similarity(
                targets=["t1"], columns=["x"], match_on=["aquifr"]
            )
