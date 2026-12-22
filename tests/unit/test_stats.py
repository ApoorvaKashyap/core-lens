"""Tests for ``core_lens.base.namespaces.stats.StatsNamespace``."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from core_lens.base.result import Result
from core_lens.errors import UnknownColumnError
from core_lens.base.namespaces.stats import (
    CorrelationError,
    CorrelateMethod,
    TestMethod,
    ChangeMethod,
    AnomalyCrossMethod,
    AnomalyTsMethod,
    SimilarityMethod,
    _sf,
)
from core_lens.schema.profile import Resolution


class TestStatsUtils:
    def test_sf_none(self) -> None:
        import math

        assert math.isnan(_sf(None))

    def test_year_col_from_profile(self, entity_cls_full: Any) -> None:
        r = _make(entity_cls_full(), pl.DataFrame({"mws_id": ["1"], "year": [2020]}))
        assert r.stats._year_col() == "year"

    def test_year_col_absent_from_data(self, entity_cls_full: Any) -> None:
        r = _make(entity_cls_full(), pl.DataFrame({"mws_id": ["1"]}))
        assert r.stats._year_col() is None
        with pytest.raises(ValueError, match="Requires an integer 'year' column"):
            r.stats.change("mws_id", 2020, 2021)

    def test_year_col_reads_no_data(
        self, entity_cls_full: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        r = _make(entity_cls_full(), pl.DataFrame({"mws_id": ["1"], "year": [2020]}))
        monkeypatch.setattr(
            "core_lens.base.namespaces.stats._common.collect_lf",
            lambda *_: pytest.fail("_year_col should not collect"),
        )
        monkeypatch.setattr(Result, "df", lambda *_: pytest.fail("no df()"))
        assert r.stats._year_col() == "year"


def _make(
    entity: Any,
    data: pl.DataFrame,
    resolution: Resolution = Resolution.ANNUAL,
) -> Result:
    return Result(
        data=data,
        resolution=resolution,
        has_geometry=False,
        key_cols=["mws_id"],
        entity_name="mws",
        entity=entity,
    )


def _big_df(n: int = 20) -> pl.DataFrame:
    """20-row frame with two numeric cols for stats tests."""
    import numpy as np

    rng = np.random.default_rng(42)
    return pl.DataFrame(
        {
            "mws_id": [f"id_{i}" for i in range(n)],
            "ndvi": rng.uniform(0.2, 0.9, n).tolist(),
            "rainfall": rng.uniform(400, 1200, n).tolist(),
            "zone": (["high"] * (n // 2) + ["low"] * (n // 2)),
            "year": ([2021] * (n // 2) + [2022] * (n // 2)),
        }
    )


class TestDescribeByColumn:
    def test_returns_result(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.describe()
        assert isinstance(out, Result)

    def test_schema(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.describe().df()
        for col in (
            "column",
            "count",
            "mean",
            "std",
            "min",
            "p25",
            "median",
            "p75",
            "max",
        ):
            assert col in df.columns

    def test_row_per_numeric_col(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.describe().df()
        # ndvi, rainfall, year are numeric
        assert len(df) >= 2

    def test_column_subset(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.describe(columns=["ndvi"]).df()
        assert list(df["column"]) == ["ndvi"]

    def test_count_correct(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df(20))
        df = r.stats.describe(columns=["ndvi"]).df()
        assert df["count"][0] == 20

    def test_metadata_empty(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.describe()
        assert out.metadata == {}


class TestDescribeByEntity:
    def test_by_entity_returns_result(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.describe(columns=["ndvi", "rainfall"], by="entity")
        assert isinstance(out, Result)

    def test_by_entity_has_key_col(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.describe(columns=["ndvi"], by="entity").df()
        assert "mws_id" in df.columns

    def test_by_unknown_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        with pytest.raises(ValueError, match="Unknown by"):
            r.stats.describe(by="time")


class TestCorrelate:
    def test_pearson_returns_result(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.correlate(["ndvi", "rainfall"], method=CorrelateMethod.PEARSON)
        assert isinstance(out, Result)

    def test_output_schema(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.correlate(["ndvi", "rainfall"]).df()
        for col in ("column_a", "column_b", "correlation", "p_value"):
            assert col in df.columns

    def test_pair_count(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.correlate(["ndvi", "rainfall", "year"]).df()
        assert len(df) == 3  # C(3,2)

    def test_correlation_in_range(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.correlate(["ndvi", "rainfall"]).df()
        corr = df["correlation"][0]
        assert -1.0 <= corr <= 1.0

    def test_metadata_populated(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.correlate(
            ["ndvi", "rainfall"], method=CorrelateMethod.SPEARMAN, across="time"
        )
        assert out.metadata["method"] == "spearman"
        assert out.metadata["across"] == "time"
        assert "n_observations" in out.metadata

    def test_single_col_raises_correlation_error(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        with pytest.raises(CorrelationError):
            r.stats.correlate(["ndvi"])

    def test_invalid_method_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        with pytest.raises(ValueError, match="must be a "):
            r.stats.correlate(["ndvi", "rainfall"], method="bad")  # type: ignore[arg-type]

    def test_spearman_accepted(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.correlate(["ndvi", "rainfall"], method=CorrelateMethod.SPEARMAN)
        assert out.metadata["method"] == "spearman"

    def test_kendall_accepted(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.correlate(["ndvi", "rainfall"], method=CorrelateMethod.KENDALL)
        assert out.metadata["method"] == "kendall"


class TestStatisticalTest:
    def test_group_based_returns_result(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test(column="ndvi", groups="zone", method=TestMethod.MANN_WHITNEY)
        assert isinstance(out, Result)

    def test_group_data_schema(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.test(column="ndvi", groups="zone").df()
        for col in ("group", "n", "mean", "std", "median"):
            assert col in df.columns

    def test_group_metadata(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test(column="ndvi", groups="zone", method=TestMethod.T_TEST)
        for key in (
            "method",
            "statistic",
            "p_value",
            "significant",
            "significance_level",
        ):
            assert key in out.metadata

    def test_period_based(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test(
            column="ndvi",
            periods=[(2021, 2021), (2022, 2022)],
            method=TestMethod.T_TEST,
        )
        df = out.df()
        assert len(df) == 2
        assert "group" in df.columns

    def test_single_sample(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test(column="ndvi", against=0.5, method=TestMethod.T_TEST)
        assert "p_value" in out.metadata
        assert out.df()["group"][0] == "all"

    def test_autoselect_method(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test(column="ndvi", groups="zone")
        assert out.metadata["method"] in {"t-test", "mann-whitney"}

    def test_autoselect_method_few_samples(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {"mws_id": ["1", "2"], "ndvi": [0.5, 0.6], "zone": ["A", "B"]}
        )
        r = _make(entity_cls(), df)
        out = r.stats.test(column="ndvi", groups="zone")
        assert out.metadata["method"] == "mann-whitney"

    def test_autoselect_single_sample_non_normal(self, entity_cls: Any) -> None:
        skewed = [float(i**4) for i in range(60)]
        df = pl.DataFrame({"mws_id": [str(i) for i in range(60)], "ndvi": skewed})
        out = _make(entity_cls(), df).stats.test(column="ndvi", against=0.0)
        assert out.metadata["method"] == "wilcoxon"
        assert out.metadata["method_auto_selected"] is True
        assert out.metadata["p_value"] < 0.05

    def test_autoselect_single_sample_normal(self, entity_cls: Any) -> None:
        vals = np.random.default_rng(0).normal(1.0, 0.1, 200).tolist()
        df = pl.DataFrame({"mws_id": [str(i) for i in range(200)], "ndvi": vals})
        out = _make(entity_cls(), df).stats.test(column="ndvi", against=0.0)
        assert out.metadata["method"] == "t-test"

    def test_autoselect_single_sample_few(self, entity_cls: Any) -> None:
        df = pl.DataFrame({"mws_id": ["1", "2"], "ndvi": [0.5, 0.6]})
        out = _make(entity_cls(), df).stats.test(column="ndvi", against=0.0)
        assert out.metadata["method"] == "wilcoxon"

    def test_explicit_method_not_auto(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test(column="ndvi", against=0.5, method=TestMethod.T_TEST)
        assert out.metadata["method_auto_selected"] is False

    def test_wilcoxon_single_sample(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test(column="ndvi", against=0.5, method=TestMethod.WILCOXON)
        assert out.metadata["method"] == "wilcoxon"
        assert "p_value" in out.metadata

    def test_invalid_against_method(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        with pytest.raises(ValueError, match="not valid for single-sample"):
            r.stats.test(column="ndvi", against=0.5, method=TestMethod.CHI_SQUARE)

    def test_periods_no_year_col_raises(self, entity_cls: Any) -> None:
        df = pl.DataFrame({"mws_id": ["1"], "ndvi": [0.5]})
        r = _make(entity_cls(), df)
        with pytest.raises(ValueError, match="requires an integer .year. column"):
            r.stats.test(column="ndvi", periods=[(2021, 2021)])

    def test_run_test_kruskal(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["1", "2", "3"],
                "ndvi": [0.5, 0.6, 0.7],
                "zone": ["A", "B", "C"],
            }
        )
        r = _make(entity_cls(), df)
        with pytest.warns(UserWarning, match="Kruskal-Wallis is used instead"):
            out = r.stats.test(column="ndvi", groups="zone", method=TestMethod.T_TEST)
        assert len(out.df()) == 3
        assert out.metadata["method"] == "kruskal"

    @staticmethod
    def _groups(*samples: list[float]) -> pl.DataFrame:
        vals = [v for s in samples for v in s]
        zones = [f"z{i}" for i, s in enumerate(samples) for _ in s]
        return pl.DataFrame(
            {"mws_id": [str(i) for i in range(len(vals))], "ndvi": vals, "zone": zones}
        )

    def test_autoselect_checks_each_group(self, entity_cls: Any) -> None:
        import scipy.stats as sp

        rng = np.random.default_rng(1)
        a, b = rng.normal(0, 1, 100).tolist(), rng.normal(10, 1, 100).tolist()
        assert sp.shapiro(a + b).pvalue < 0.05
        out = _make(entity_cls(), self._groups(a, b)).stats.test(
            column="ndvi", groups="zone"
        )
        assert out.metadata["method"] == "t-test"

    def test_autoselect_one_group_non_normal(self, entity_cls: Any) -> None:
        rng = np.random.default_rng(2)
        a = rng.normal(0, 1, 100).tolist()
        b = [float(i**4) for i in range(100)]
        out = _make(entity_cls(), self._groups(a, b)).stats.test(
            column="ndvi", groups="zone"
        )
        assert out.metadata["method"] == "mann-whitney"

    def test_autoselect_three_groups_kruskal(self, entity_cls: Any) -> None:
        import warnings

        rng = np.random.default_rng(3)
        df = self._groups(*(rng.normal(m, 1, 30).tolist() for m in (0, 1, 2)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = _make(entity_cls(), df).stats.test(column="ndvi", groups="zone")
        assert out.metadata["method"] == "kruskal"
        assert out.metadata["method_auto_selected"] is True

    def test_explicit_kruskal_two_groups(self, entity_cls: Any) -> None:
        out = _make(entity_cls(), _big_df()).stats.test(
            column="ndvi", groups="zone", method=TestMethod.KRUSKAL
        )
        assert out.metadata["method"] == "kruskal"

    def test_single_group_raises(self, entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="at least two"):
            _make(entity_cls(), self._groups([0.1, 0.2, 0.3])).stats.test(
                column="ndvi", groups="zone"
            )

    def test_run_test_wilcoxon_groups(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {"mws_id": ["1", "2"], "ndvi": [0.5, 0.6], "zone": ["A", "B"]}
        )
        r = _make(entity_cls(), df)
        out = r.stats.test(column="ndvi", groups="zone", method=TestMethod.WILCOXON)
        assert out.metadata["method"] == "wilcoxon"

    def test_run_test_ks(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {"mws_id": ["1", "2"], "ndvi": [0.5, 0.6], "zone": ["A", "B"]}
        )
        r = _make(entity_cls(), df)
        out = r.stats.test(column="ndvi", groups="zone", method=TestMethod.KS)
        assert out.metadata["method"] == "ks"

    def test_run_test_chisquare(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {"mws_id": ["1", "2"], "ndvi": [0.5, 0.6], "zone": ["A", "B"]}
        )
        r = _make(entity_cls(), df)
        out = r.stats.test(column="ndvi", groups="zone", method=TestMethod.CHI_SQUARE)
        assert out.metadata["method"] == "chi-square"

    def test_no_mode_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        import pytest

        with pytest.raises(ValueError, match="Provide exactly one of"):
            r.stats.test(column="ndvi")


class TestChange:
    def test_sub_annual_rows_are_averaged_per_year(self, entity_cls: Any) -> None:
        # Two observations per entity-year: without aggregation the join would
        # produce 2 x 2 = 4 rows for entity "a".
        df = pl.DataFrame(
            {
                "mws_id": ["a"] * 4 + ["b"] * 4,
                "year": [2021, 2021, 2022, 2022] * 2,
                "ndvi": [0.2, 0.4, 0.5, 0.7, 1.0, 1.0, 2.0, 4.0],
            }
        )
        r = _make(entity_cls(), df, resolution=Resolution.SUB_ANNUAL)
        out = r.stats.change("ndvi", 2021, 2022)
        res = out.df().sort("mws_id")

        assert res.height == 2
        assert res["value_from"].to_list() == pytest.approx([0.3, 1.0])
        assert res["value_to"].to_list() == pytest.approx([0.6, 3.0])
        assert res["change"].to_list() == pytest.approx([0.3, 2.0])
        assert out.metadata["aggregated_to_year"] is True

    def test_sub_annual_keeps_season_split(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["a"] * 4,
                "year": [2021, 2021, 2022, 2022],
                "season": ["kharif", "rabi", "kharif", "rabi"],
                "ndvi": [0.2, 0.4, 0.5, 0.9],
            }
        )
        r = _make(entity_cls(), df, resolution=Resolution.SUB_ANNUAL)
        res = r.stats.change("ndvi", 2021, 2022).df().sort("season")

        assert res["season"].to_list() == ["kharif", "rabi"]
        assert res["change"].to_list() == pytest.approx([0.3, 0.5])

    def test_trend_uses_yearly_means(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["a"] * 5,
                "year": [2020, 2021, 2021, 2021, 2022],
                "ndvi": [1.0, 0.0, 2.0, 4.0, 3.0],
            }
        )
        r = _make(entity_cls(), df, resolution=Resolution.SUB_ANNUAL)
        out = r.stats.change("ndvi", 2020, 2022, method=ChangeMethod.TREND)
        # Yearly means 1, 2, 3 -> slope exactly 1.
        assert out.df()["slope"][0] == pytest.approx(1.0)
        assert out.metadata["aggregated_to_year"] is True

    def test_annual_unique_rows_not_flagged(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.change("ndvi", 2021, 2022)
        assert out.metadata["aggregated_to_year"] is False

    def test_absolute_returns_result(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.change("ndvi", from_period=2021, to_period=2022)
        assert isinstance(out, Result)

    def test_absolute_schema(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        df = r.stats.change("ndvi", from_period=2021, to_period=2022).df()
        for col in ("mws_id", "value_from", "value_to", "change", "pct_change"):
            assert col in df.columns

    def test_percentage_metadata(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.change("ndvi", 2021, 2022, method=ChangeMethod.PERCENTAGE)
        assert out.metadata["method"] == "percentage"
        assert out.metadata["column"] == "ndvi"

    def test_trend_schema(self, entity_cls: Any) -> None:
        # need entities with multiple years — use a frame with 3 years per entity
        df = pl.DataFrame(
            {
                "mws_id": ["a", "a", "a", "b", "b", "b"],
                "year": [2020, 2021, 2022, 2020, 2021, 2022],
                "ndvi": [0.3, 0.4, 0.5, 0.6, 0.55, 0.5],
            }
        )
        r = _make(entity_cls(), df)
        out = r.stats.change("ndvi", 2020, 2022, method=ChangeMethod.TREND)
        result_df = out.df()
        for col in ("mws_id", "slope", "r_squared", "direction"):
            assert col in result_df.columns

    def test_trend_direction(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["a", "a", "a"],
                "year": [2020, 2021, 2022],
                "ndvi": [0.3, 0.4, 0.5],
            }
        )
        r = _make(entity_cls(), df)
        out = r.stats.change("ndvi", 2020, 2022, method=ChangeMethod.TREND)
        assert out.df()["direction"][0] == "increasing"

    def test_trend_len_less_than_2(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {
                "mws_id": ["a", "b", "b"],
                "year": [2020, 2021, 2022],
                "ndvi": [0.3, 0.4, 0.5],
            }
        )
        r = _make(entity_cls(), df)
        out = r.stats.change("ndvi", 2020, 2022, method=ChangeMethod.TREND)
        # 'a' has only 1 data point so it will be skipped
        assert len(out.df()) == 1

    def test_change_no_year_col_raises(self, entity_cls: Any) -> None:
        df = pl.DataFrame({"mws_id": ["1"], "ndvi": [0.5]})
        r = _make(entity_cls(), df)
        with pytest.raises(ValueError, match="Requires an integer .year. column"):
            r.stats.change("ndvi", 2020, 2022)

    def test_invalid_method_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        with pytest.raises(ValueError, match="must be a "):
            r.stats.change("ndvi", 2021, 2022, method="bad")  # type: ignore[arg-type]


class TestAnomalyCrossSectional:
    def _big_cs(self, entity: Any) -> Result:
        import numpy as np

        rng = np.random.default_rng(0)
        return _make(
            entity,
            pl.DataFrame(
                {
                    "mws_id": [f"id_{i}" for i in range(20)],
                    "ndvi": rng.normal(0.6, 0.1, 20).tolist(),
                }
            ),
        )

    def test_zscore_schema(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        df = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.ZSCORE
        ).df()
        assert "anomaly_score" in df.columns
        assert "is_anomaly" in df.columns

    def test_zscore_metadata(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        meta = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.ZSCORE
        ).metadata
        assert meta["mode"] == "cross_sectional"
        assert meta["method"] == "zscore"
        assert "baseline_mean" in meta

    def test_iqr_metadata(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        meta = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.IQR
        ).metadata
        assert "baseline_mean" in meta

    def test_percentile_metadata(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        meta = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.PERCENTILE
        ).metadata
        assert "baseline_mean" in meta

    def test_iqr_accepted(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        out = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.IQR
        )
        assert out.metadata["method"] == "iqr"

    def test_percentile_accepted(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        out = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.PERCENTILE
        )
        assert out.metadata["method"] == "percentile"

    def test_threshold_accepted(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        out = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.THRESHOLD
        )
        assert out.metadata["method"] == "threshold"

    def test_too_few_obs_raises(self, entity_cls: Any) -> None:
        r = _make(
            entity_cls(),
            pl.DataFrame(
                {
                    "mws_id": ["a", "b"],
                    "ndvi": [0.5, 0.6],
                }
            ),
        )
        with pytest.raises(ValueError, match="observations"):
            r.stats.anomaly(
                "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.ZSCORE
            )

    def test_invalid_method_raises(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        with pytest.raises(ValueError, match="does not support method"):
            r.stats.anomaly(
                column="ndvi", mode="cross_sectional", method=AnomalyTsMethod.STL
            )

    def test_is_anomaly_boolean(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        df = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.ZSCORE
        ).df()
        assert df["is_anomaly"].dtype == pl.Boolean

    def test_row_count_matches_input(self, entity_cls: Any) -> None:
        r = self._big_cs(entity_cls())
        df = r.stats.anomaly(
            "ndvi", mode="cross_sectional", method=AnomalyCrossMethod.ZSCORE
        ).df()
        assert len(df) == 20

    def test_baseline_without_year_col(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {"mws_id": [f"id_{i}" for i in range(20)], "ndvi": [0.5] * 20}
        )
        r = _make(entity_cls(), df)
        out = r.stats.anomaly(
            "ndvi",
            mode="cross_sectional",
            method=AnomalyCrossMethod.ZSCORE,
            baseline=(2020, 2022),
        )
        assert len(out.df()) == 20


class TestAnomalyTimeseries:
    def _ts_df(self) -> pl.DataFrame:
        """Two entities × 16 annual rows (baseline 8 + eval 8)."""
        import numpy as np

        rng = np.random.default_rng(7)
        years = list(range(2010, 2050))
        rows = []
        for eid in ["a", "b"]:
            vals = rng.normal(0.6, 0.05, len(years)).tolist()
            for yr, v in zip(years, vals):
                rows.append({"mws_id": eid, "year": yr, "ndvi": v})
        return pl.DataFrame(rows)

    def test_mad_schema(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        df = r.stats.anomaly(
            "ndvi", mode="timeseries", method=AnomalyTsMethod.MAD, baseline=(2010, 2017)
        ).df()
        for col in ("mws_id", "year", "anomaly_score", "is_anomaly"):
            assert col in df.columns

    def test_mad_baseline_excluded(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        df = r.stats.anomaly(
            "ndvi", mode="timeseries", method=AnomalyTsMethod.MAD, baseline=(2010, 2017)
        ).df()
        assert all(yr > 2017 for yr in df["year"].to_list())

    def test_cusum_accepted(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        out = r.stats.anomaly(
            "ndvi",
            mode="timeseries",
            method=AnomalyTsMethod.CUSUM,
            baseline=(2010, 2017),
        )
        assert out.metadata["method"] == "cusum"

    def test_stl_accepted(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        out = r.stats.anomaly(
            "ndvi", mode="timeseries", method=AnomalyTsMethod.STL, baseline=(2010, 2035)
        )
        assert out.metadata["method"] == "stl"

    def test_timeseries_metadata(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        meta = r.stats.anomaly(
            "ndvi", mode="timeseries", method=AnomalyTsMethod.MAD, baseline=(2010, 2017)
        ).metadata
        assert meta["mode"] == "timeseries"
        assert meta["baseline"] == (2010, 2017)
        assert meta["baseline_fitted"] is True

    def test_stl_exception_handling(self, entity_cls: Any, monkeypatch: Any) -> None:
        def mock_stl_init(*args: Any, **kwargs: Any) -> Any:
            raise Exception("Forced STL error")

        import statsmodels.tsa.seasonal  # type: ignore

        monkeypatch.setattr(statsmodels.tsa.seasonal, "STL", mock_stl_init)
        r = _make(entity_cls(), self._ts_df())
        # One warning per entity whose fit failed, naming the entity and cause.
        with pytest.warns(UserWarning, match="STL fit failed") as caught:
            out = r.stats.anomaly(
                "ndvi",
                mode="timeseries",
                method=AnomalyTsMethod.STL,
                baseline=(2010, 2035),
            )
        messages = sorted(str(w.message) for w in caught)
        assert len(messages) == 2
        assert "entity 'a': Forced STL error" in messages[0]
        assert "entity 'b': Forced STL error" in messages[1]
        # Fallback will create NaN scores and False flags
        import math

        assert math.isnan(out.df()["anomaly_score"][0])
        assert not out.df()["is_anomaly"][0]

    def test_timeseries_no_year_col_raises(self, entity_cls: Any) -> None:
        df = pl.DataFrame({"mws_id": ["1", "1"], "ndvi": [0.5, 0.6]})
        r = _make(entity_cls(), df)
        with pytest.raises(ValueError, match="requires a year/time column"):
            r.stats.anomaly(
                "ndvi",
                mode="timeseries",
                method=AnomalyTsMethod.MAD,
                baseline=(2010, 2017),
            )

    def test_no_baseline_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        with pytest.raises(ValueError, match="baseline"):
            r.stats.anomaly("ndvi", mode="timeseries", method=AnomalyTsMethod.MAD)

    def test_invalid_mode_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        with pytest.raises(ValueError, match="Unknown mode"):
            r.stats.anomaly("ndvi", mode="spatial", method=AnomalyTsMethod.MAD)

    def test_invalid_ts_method_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._ts_df())
        with pytest.raises(ValueError, match="does not support method"):
            r.stats.anomaly(
                column="ndvi",
                mode="timeseries",
                method=AnomalyCrossMethod.ZSCORE,
                baseline=(2010, 2017),
            )

    def test_short_annual_series_min_obs_override(self, entity_cls: Any) -> None:
        """B2: explicit min_obs allows short annual baselines (e.g. 6 years)."""
        rows = [
            {"mws_id": eid, "year": yr, "ndvi": 0.5 + 0.01 * (yr - 2015)}
            for eid in ("a", "b")
            for yr in range(2015, 2023)
        ]
        r = _make(entity_cls(), pl.DataFrame(rows))
        for method in (AnomalyTsMethod.MAD, AnomalyTsMethod.CUSUM):
            out = r.stats.anomaly(
                "ndvi",
                mode="timeseries",
                method=method,
                baseline=(2015, 2020),
                min_obs=6,
            )
            assert out.metadata["n_entities_dropped"] == 0
            assert out.df().height == 4

    def test_partial_drop_emits_single_warning(self, entity_cls: Any) -> None:
        """B2: dropping some entities emits a summary warning with the count."""
        rows = [
            {"mws_id": "a", "year": yr, "ndvi": 0.5} for yr in range(2010, 2020)
        ] + [{"mws_id": "b", "year": yr, "ndvi": 0.5} for yr in range(2015, 2020)]
        r = _make(entity_cls(), pl.DataFrame(rows))
        for method in (AnomalyTsMethod.MAD, AnomalyTsMethod.CUSUM):
            with pytest.warns(UserWarning, match="dropped 1 entity"):
                out = r.stats.anomaly(
                    "ndvi",
                    mode="timeseries",
                    method=method,
                    baseline=(2010, 2017),
                )
            assert out.metadata["n_entities_dropped"] == 1
            assert set(out.df()["mws_id"].to_list()) == {"a"}

    def test_all_entities_dropped_raises(self, entity_cls: Any) -> None:
        """B2: dropping all entities due to min_obs raises ValueError."""
        rows = [
            {"mws_id": eid, "year": yr, "ndvi": 0.5}
            for eid in ("a", "b")
            for yr in range(2015, 2023)
        ]
        r = _make(entity_cls(), pl.DataFrame(rows))
        for method in (AnomalyTsMethod.MAD, AnomalyTsMethod.CUSUM):
            with pytest.raises(ValueError, match="all 2 entities were dropped"):
                r.stats.anomaly(
                    "ndvi",
                    mode="timeseries",
                    method=method,
                    baseline=(2015, 2020),
                )

    def test_stl_short_series_drop_names_reason(self, entity_cls: Any) -> None:
        """Entities too short for STL are counted once, with their own reason."""
        rows = [
            {"mws_id": "a", "year": yr, "ndvi": 0.5 + 0.1 * (yr % 2)}
            for yr in range(2010, 2020)
        ] + [{"mws_id": "b", "year": yr, "ndvi": 0.5} for yr in (2010, 2011, 2012)]
        r = _make(entity_cls(), pl.DataFrame(rows))
        with pytest.warns(UserWarning, match="dropped 1 entity: 1 with fewer than 4"):
            out = r.stats.anomaly(
                "ndvi",
                mode="timeseries",
                method=AnomalyTsMethod.STL,
                baseline=(2010, 2015),
                min_obs=2,
            )
        assert out.metadata["n_entities_dropped"] == 1
        assert set(out.df()["mws_id"].to_list()) == {"a"}

    def test_stl_all_short_raises_with_reason(self, entity_cls: Any) -> None:
        """All entities too short for STL raises, naming the STL reason."""
        rows = [
            {"mws_id": eid, "year": yr, "ndvi": 0.5}
            for eid in ("a", "b")
            for yr in (2010, 2011, 2012)
        ]
        r = _make(entity_cls(), pl.DataFrame(rows))
        with pytest.raises(
            ValueError,
            match="all 2 entities were dropped: 2 with fewer than 4 non-null observations, too few for an STL fit",
        ):
            r.stats.anomaly(
                "ndvi",
                mode="timeseries",
                method=AnomalyTsMethod.STL,
                baseline=(2010, 2011),
                min_obs=1,
            )


class TestSimilarity:
    def _sim_df(self, n: int = 15) -> pl.DataFrame:
        import numpy as np

        rng = np.random.default_rng(99)
        return pl.DataFrame(
            {
                "mws_id": [f"id_{i}" for i in range(n)],
                "ndvi": rng.uniform(0.2, 0.9, n).tolist(),
                "rainfall": rng.uniform(400, 1200, n).tolist(),
            }
        )

    def test_euclidean_returns_result(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        out = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None, "rainfall": None},
        )
        assert isinstance(out, Result)

    def test_output_schema(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        df = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None, "rainfall": None},
        ).df()
        for col in ("mws_id", "similarity_score", "rank"):
            assert col in df.columns

    def test_option3_columns(self, entity_cls: Any) -> None:
        df = pl.DataFrame({"mws_id": ["MW_1", "MW_2", "MW_3"], "ndvi": [0.5, 0.6, 0.7]})
        r = _make(entity_cls(), df)
        # The static fixture has no "state" column: this used to be skipped
        # silently; it now raises with the available static columns.
        with pytest.raises(UnknownColumnError, match="'state'") as exc:
            r.stats.similarity(
                target="MW_1", columns={"ndvi": None, "state": ("static", None)}
            )
        assert exc.value.missing == ["state"]
        assert "district" in exc.value.available

    def test_option3_exhaustive(self, entity_cls_full: Any) -> None:
        df = pl.DataFrame(
            {"mws_id": ["13_001", "13_002", "13_003"], "ndvi": [0.5, 0.6, 0.7]}
        )
        r = _make(entity_cls_full(), df)

        # 1. Valid resolution + filter_dict
        out = r.stats.similarity(
            target="13_001",
            columns={"ndvi": None, "ndvi_mean": ("annual", {"year": 2021})},
        )
        assert "similarity_score" in out.df().columns

        # 2. Invalid spec tuple
        with pytest.raises(
            ValueError, match="must be None or a \\(resolution, filter_dict\\)"
        ):
            r.stats.similarity(target="13_001", columns={"state": "static"})

        # 3. Invalid resolution
        with pytest.raises(ValueError, match="Unknown resolution"):
            r.stats.similarity(target="13_001", columns={"state": ("bad", None)})

        # 4. Missing column in the static schema raises, naming the column
        with pytest.raises(UnknownColumnError, match="'ghost_col'"):
            r.stats.similarity(target="13_001", columns={"ghost_col": ("static", None)})

    def test_option3_sub_annual_and_filters(self, entity_cls_full: Any) -> None:
        import sys
        import os

        conftest_dir = os.path.dirname(__file__)
        if conftest_dir not in sys.path:
            sys.path.insert(0, conftest_dir)
        from conftest import (
            _make_static_parquet,
            _make_annual_parquet,
            _make_sub_annual_parquet,
            _make_entity_cls,
        )
        import tempfile
        import pathlib

        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "static.parquet"
            ap = pathlib.Path(td) / "annual.parquet"
            fp = pathlib.Path(td) / "sub_annual.parquet"
            _make_static_parquet(sp)
            _make_annual_parquet(ap)
            _make_sub_annual_parquet(fp)
            full_cls = _make_entity_cls(sp, annual=ap, sub_annual=fp)

            df = pl.DataFrame({"mws_id": ["13_001", "13_002"], "ndvi": [0.5, 0.6]})
            r = _make(full_cls(), df)

            out = r.stats.similarity(
                target="13_001",
                columns={
                    "ndvi_mean": ("annual", {"year": 2021, "agg": "max"}),
                    "ndvi": ("sub_annual", {"agg": "mean"}),
                },
            )
            assert "similarity_score" in out.df().columns

    def test_similarity_file_not_found(
        self, entity_cls_full: Any, monkeypatch: Any
    ) -> None:
        df = pl.DataFrame({"mws_id": ["13_001", "13_002"], "ndvi": [0.5, 0.6]})
        r = _make(entity_cls_full(), df)

        def mock_resolve(path: str) -> str:
            raise FileNotFoundError("Mocked file not found")

        monkeypatch.setattr(r.entity, "_resolve", mock_resolve)

        import pytest

        with pytest.raises(ValueError, match="None of the specified columns"):
            r.stats.similarity(
                target="13_001",
                columns={"ndvi": ("static", None)},
            )

    def test_similarity_mahalanobis(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df(20))
        out = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None, "rainfall": None},
            method=SimilarityMethod.MAHALANOBIS,
        )
        assert "similarity_score" in out.df().columns

    def test_similarity_mahalanobis_exception(
        self, entity_cls: Any, monkeypatch: Any
    ) -> None:
        def mock_pinv(*args: Any, **kwargs: Any) -> Any:
            raise np.linalg.LinAlgError("SVD did not converge")

        import numpy.linalg

        monkeypatch.setattr(numpy.linalg, "pinv", mock_pinv)

        r = _make(entity_cls(), self._sim_df(20))
        with pytest.warns(UserWarning, match="using Euclidean distance"):
            out = r.stats.similarity(
                target="id_0",
                columns={"ndvi": None, "rainfall": None},
                method=SimilarityMethod.MAHALANOBIS,
            )
        assert "similarity_score" in out.df().columns
        assert out.metadata["mahalanobis_fallback"] is True

    def test_top_n_respected(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df(15))
        df = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None, "rainfall": None},
            top_n=5,
        ).df()
        assert len(df) == 5

    def test_rank_starts_at_1(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        df = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None, "rainfall": None},
            top_n=3,
        ).df()
        assert df["rank"].to_list() == [1, 2, 3]

    def test_target_excluded_from_output(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        df = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None},
        ).df()
        assert "id_0" not in df["mws_id"].to_list()

    def test_similarity_score_positive(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        df = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None, "rainfall": None},
        ).df()
        assert all(s > 0 for s in df["similarity_score"].to_list())

    def test_metadata_populated(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        out = r.stats.similarity(
            target="id_0",
            columns={"ndvi": None},
            method=SimilarityMethod.MANHATTAN,
            top_n=3,
        )
        assert out.metadata["method"] == "manhattan"
        assert out.metadata["target"] == "id_0"
        assert out.metadata["top_n"] == 3

    def test_target_not_found_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        with pytest.raises(ValueError, match="not found"):
            r.stats.similarity(target="ghost", columns={"ndvi": None})

    def test_no_matching_columns_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        with pytest.raises(UnknownColumnError, match="'missing_col'"):
            r.stats.similarity(target="id_0", columns={"missing_col": None})

    def test_cosine_accepted(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        out = r.stats.similarity(
            target="id_0", columns={"ndvi": None}, method=SimilarityMethod.COSINE
        )
        assert out.metadata["method"] == "cosine"

    def test_invalid_method_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._sim_df())
        with pytest.raises(ValueError, match="must be a "):
            r.stats.similarity(target="id_0", columns={"ndvi": None}, method="bad")  # type: ignore[arg-type]


class TestPartialCorrelation:
    """A3: correlate(..., controls=[...])."""

    @staticmethod
    def _confounded(n: int = 200, seed: int = 0) -> pl.DataFrame:
        import numpy as np

        rng = np.random.default_rng(seed)
        z = rng.normal(size=n)
        w = rng.normal(size=n)
        return pl.DataFrame(
            {
                "mws_id": [f"m{i % 4}" for i in range(n)],
                "a": z + 0.3 * rng.normal(size=n),
                "b": z + 0.3 * rng.normal(size=n) + 0.2 * w,
                "z": z,
                "w": w,
            }
        )

    def test_confounder_removed(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), self._confounded())
        raw = r.stats.correlate(["a", "b"]).df()["correlation"][0]
        part = r.stats.correlate(["a", "b"], controls=["z"]).df()["correlation"][0]
        assert raw > 0.8
        assert abs(part) < 0.2

    def test_matches_textbook_formula(self, entity_cls: Any) -> None:
        import numpy as np

        df = self._confounded()
        c = np.corrcoef(df.select("a", "b", "z").to_numpy().T)
        r_ab, r_az, r_bz = c[0, 1], c[0, 2], c[1, 2]
        expected = (r_ab - r_az * r_bz) / np.sqrt((1 - r_az**2) * (1 - r_bz**2))
        out = _make(entity_cls(), df).stats.correlate(["a", "b"], controls=["z"]).df()
        assert out["correlation"][0] == pytest.approx(expected, abs=1e-10)

    def test_p_value_matches_ols(self, entity_cls: Any) -> None:
        import numpy as np
        import statsmodels.api as sm  # type: ignore[import-untyped]

        df = self._confounded(n=40, seed=3)
        x = sm.add_constant(df.select("b", "z", "w").to_numpy())
        ols_p = sm.OLS(df["a"].to_numpy(), x).fit().pvalues[1]
        out = (
            _make(entity_cls(), df)
            .stats.correlate(["a", "b"], controls=["z", "w"])
            .df()
        )
        assert out["p_value"][0] == pytest.approx(ols_p, rel=1e-6)
        assert out["n_obs"][0] == 40
        assert np.isfinite(out["correlation"][0])

    def test_spearman_and_metadata(self, entity_cls: Any) -> None:
        out = _make(entity_cls(), self._confounded()).stats.correlate(
            ["a", "b"], method=CorrelateMethod.SPEARMAN, controls=["z"]
        )
        assert abs(out.df()["correlation"][0]) < 0.25
        assert out.metadata["controls"] == ["z"]
        assert out.metadata["method"] == "spearman"

    def test_per_entity(self, entity_cls: Any) -> None:
        out = _make(entity_cls(), self._confounded()).stats.correlate(
            ["a", "b"], group_by="mws_id", controls=["z"]
        )
        df = out.df()
        assert df.columns == ["mws_id", "correlation", "p_value", "n_obs"]
        assert df.height == 4
        assert out.metadata["n_entities_computed"] == 4

    def test_too_few_rows_skipped(self, entity_cls: Any) -> None:
        df = self._confounded().head(4)
        out = _make(entity_cls(), df).stats.correlate(["a", "b"], controls=["z", "w"])
        assert out.df().height == 0

    def test_kendall_rejected(self, entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="not supported for KENDALL"):
            _make(entity_cls(), self._confounded()).stats.correlate(
                ["a", "b"], method=CorrelateMethod.KENDALL, controls=["z"]
            )

    def test_overlap_rejected(self, entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="both columns and controls"):
            _make(entity_cls(), self._confounded()).stats.correlate(
                ["a", "b"], controls=["b"]
            )

    def test_unknown_control(self, entity_cls: Any) -> None:
        from core_lens.errors import UnknownColumnError

        with pytest.raises(UnknownColumnError, match="'zz'"):
            _make(entity_cls(), self._confounded()).stats.correlate(
                ["a", "b"], controls=["zz"]
            )


class TestCorrelateGroupNulls:
    """Per-entity correlation counts and ranks only complete pairs."""

    @staticmethod
    def _df() -> pl.DataFrame:
        return pl.DataFrame(
            {
                "mws_id": ["a"] * 7,
                "x": [1.0, 2.0, 3.0, 4.0, None, 6.0, 7.0],
                "y": [2.0, 1.0, 4.0, 3.0, 5.0, None, 8.0],
            }
        )

    @pytest.mark.parametrize(
        ("method", "ref"),
        [
            (CorrelateMethod.PEARSON, "pearsonr"),
            (CorrelateMethod.SPEARMAN, "spearmanr"),
        ],
    )
    def test_matches_scipy_on_complete_pairs(
        self, entity_cls: Any, method: CorrelateMethod, ref: str
    ) -> None:
        import scipy.stats as sp

        out = (
            _make(entity_cls(), self._df())
            .stats.correlate(["x", "y"], method=method, group_by="mws_id")
            .df()
        )
        x, y = [1.0, 2.0, 3.0, 4.0, 7.0], [2.0, 1.0, 4.0, 3.0, 8.0]
        expected = getattr(sp, ref)(x, y)
        assert out["n_obs"][0] == 5
        assert out["correlation"][0] == pytest.approx(expected[0])
        assert out["p_value"][0] == pytest.approx(expected[1])


class TestTrendVectorised:
    """change(TREND) matches scipy.stats.linregress per entity."""

    def test_matches_linregress(self, entity_cls: Any) -> None:
        import scipy.stats as sp

        rng = np.random.default_rng(5)
        years = list(range(2000, 2010))
        vals = {
            "a": rng.normal(0, 1, 10).tolist(),
            "b": [float(2 * y) for y in years],
            "c": [3.0] * 10,
        }
        vals["a"][3] = None
        rows = [(k, y, v) for k, vs in vals.items() for y, v in zip(years, vs)]
        rows.append(("d", 2000, 1.0))
        df = pl.DataFrame(rows, schema=["mws_id", "year", "ndvi"], orient="row")
        out = (
            _make(entity_cls(), df)
            .stats.change("ndvi", 2000, 2009, method=ChangeMethod.TREND)
            .df()
        )
        assert out["mws_id"].to_list() == ["a", "b", "c"]
        assert out.columns == [
            "mws_id",
            "year_from",
            "year_to",
            "slope",
            "r_squared",
            "direction",
        ]
        for key in ("a", "b", "c"):
            sub = df.filter(pl.col("mws_id") == key).drop_nulls("ndvi")
            ref = sp.linregress(sub["year"].to_numpy(), sub["ndvi"].to_numpy())
            row = out.filter(pl.col("mws_id") == key)
            assert row["slope"][0] == pytest.approx(ref.slope, abs=1e-12)
            assert row["r_squared"][0] == pytest.approx(
                ref.rvalue**2, abs=1e-12, nan_ok=True
            )
        assert out["direction"].to_list()[1:] == ["increasing", "stable"]


class TestColumnProjection:
    """Stats methods collect only the columns they use."""

    @pytest.fixture()
    def seen(self, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
        calls: list[list[str]] = []
        original = pl.LazyFrame.collect

        def spy(self: pl.LazyFrame, *a: Any, **k: Any) -> Any:
            calls.append(self.collect_schema().names())
            return original(self, *a, **k)

        monkeypatch.setattr(pl.LazyFrame, "collect", spy)
        return calls

    @staticmethod
    def _wide(entity_cls: Any) -> Result:
        rng = np.random.default_rng(0)
        n = 40
        return _make(
            entity_cls(),
            pl.DataFrame(
                {
                    "mws_id": [f"m{i % 10}" for i in range(n)],
                    "year": [2000 + i // 10 for i in range(n)],
                    "a": rng.normal(0, 1, n).tolist(),
                    "b": rng.normal(0, 1, n).tolist(),
                    "c": rng.normal(0, 1, n).tolist(),
                    "unused": rng.normal(0, 1, n).tolist(),
                    "zone": ["x", "y"] * (n // 2),
                }
            ),
        )

    @pytest.mark.parametrize(
        "call",
        [
            lambda s: s.describe(["a"]),
            lambda s: s.correlate(["a", "b"]),
            lambda s: s.correlate(["a", "b"], controls=["c"]),
            lambda s: s.test("a", groups="zone", method=TestMethod.T_TEST),
            lambda s: s.test("a", periods=[(2000, 2001), (2002, 2003)]),
            lambda s: s.change("a", 2000, 2003),
            lambda s: s.change("a", 2000, 2003, method=ChangeMethod.TREND),
            lambda s: s.anomaly("a", "cross_sectional", AnomalyCrossMethod.ZSCORE),
            lambda s: s.similarity(targets=["m1"], columns=["a", "b"]),
        ],
    )
    def test_unused_column_not_read(
        self, entity_cls: Any, seen: list[list[str]], call: Any
    ) -> None:
        call(self._wide(entity_cls).stats)
        assert seen
        assert all("unused" not in cols for cols in seen), seen


class TestMethodStrings:
    @pytest.mark.parametrize("given", ["spearman", "SPEARMAN", " Spearman "])
    def test_correlate_accepts_string(self, entity_cls: Any, given: str) -> None:
        r = _make(entity_cls(), _big_df())
        by_str = r.stats.correlate(["ndvi", "rainfall"], method=given)  # type: ignore[arg-type]
        by_enum = r.stats.correlate(
            ["ndvi", "rainfall"], method=CorrelateMethod.SPEARMAN
        )

        assert by_str.metadata["method"] == "spearman"
        assert by_str.df().equals(by_enum.df())

    def test_change_accepts_string(self, entity_cls: Any) -> None:
        df = pl.DataFrame(
            {"mws_id": ["a", "a"], "year": [2021, 2022], "ndvi": [1.0, 1.5]}
        )
        out = _make(entity_cls(), df).stats.change(
            "ndvi",
            2021,
            2022,
            method="percentage",  # type: ignore[arg-type]
        )

        assert out.metadata["method"] == "percentage"

    def test_anomaly_accepts_string(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.anomaly("ndvi", mode="cross_sectional", method="zscore")  # type: ignore[arg-type]

        assert "anomaly_score" in out.df().columns

    def test_test_accepts_hyphenated_value(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())
        out = r.stats.test("ndvi", groups="zone", method="mann-whitney")  # type: ignore[arg-type]

        assert out.metadata["method"] == "mann-whitney"

    def test_unknown_string_still_raises(self, entity_cls: Any) -> None:
        r = _make(entity_cls(), _big_df())

        with pytest.raises(ValueError, match="CorrelateMethod"):
            r.stats.correlate(["ndvi", "rainfall"], method="bad")  # type: ignore[arg-type]
