"""Tests for shared helpers and module structure."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import polars as pl
import pytest
import shapely

from core_lens.utils.optional import MissingExtraError, requires
from core_lens.utils.polars_utils import build_filter_expr
from core_lens.utils.spatial import decode_geometries


class TestRequires:
    def test_missing_module_names_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "scipy.stats", None)
        with pytest.raises(
            MissingExtraError, match=r"pip install 'core-lens\[stats\]'"
        ):
            with requires("stats"):
                import scipy.stats  # noqa: F401

    def test_other_errors_pass_through(self) -> None:
        with pytest.raises(ValueError, match="boom"):
            with requires("stats"):
                raise ValueError("boom")

    def test_still_a_module_not_found_error(self) -> None:
        assert issubclass(MissingExtraError, ModuleNotFoundError)

    def test_stats_method_without_scipy(
        self, sample_result: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "scipy.stats", None)
        with pytest.raises(MissingExtraError, match="'stats' extra"):
            sample_result.stats.test(column="ndvi_mean", against=0.0)

    def test_stl_without_statsmodels_raises_once(
        self, entity_cls: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import warnings

        from core_lens.base.namespaces.stats import AnomalyTsMethod
        from core_lens.base.result import Result
        from core_lens.schema.profile import Resolution

        monkeypatch.setitem(sys.modules, "statsmodels.tsa.seasonal", None)
        r = Result(
            data=pl.DataFrame(
                {"mws_id": ["a"] * 6, "year": list(range(2000, 2006)), "v": [1.0] * 6}
            ),
            resolution=Resolution.ANNUAL,
            has_geometry=False,
            key_cols=["mws_id"],
            entity_name="mws",
            entity=entity_cls(),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(MissingExtraError, match="'stats' extra"):
                r.stats.anomaly(
                    "v", "timeseries", AnomalyTsMethod.STL, baseline=(2000, 2002)
                )


class TestBuildFilterExpr:
    @staticmethod
    def _df() -> pl.DataFrame:
        return pl.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "name": ["a", "b", "c", "d"],
                "tags": [["x"], ["y", "z"], [], ["z"]],
            }
        )

    @pytest.mark.parametrize(
        ("filters", "expected"),
        [
            ({}, [1, 2, 3, 4]),
            ({"name": "b"}, [2]),
            ({"name": ["a", "c"]}, [1, 3]),
            ({"name": ("a", "c")}, [1, 3]),
            ({"name": {"d"}}, [4]),
            ({"id": "2"}, [2]),
            ({"tags": "z"}, [2, 4]),
            ({"tags": ["x", "y"]}, [1, 2]),
            ({"tags": "z", "name": "d"}, [4]),
        ],
    )
    def test_matches(self, filters: dict[str, Any], expected: list[int]) -> None:
        df = self._df()
        out = df.filter(build_filter_expr(filters, df.schema))
        assert out["id"].to_list() == expected


class TestDecodeGeometries:
    def test_wkb_and_wkt(self) -> None:
        box = shapely.box(0, 0, 1, 1)
        wkb = decode_geometries([shapely.to_wkb(box), None], "wkb")
        wkt = decode_geometries([box.wkt], "wkt")
        assert wkb[0].equals(box) and wkb[1] is None
        assert wkt[0].equals(box)


class TestModuleStructure:
    def test_season_and_registry_reexported(self) -> None:
        import core_lens
        import core_lens.aoi as aoi
        from core_lens.registry import _REGISTRY
        from core_lens.utils.season import SeasonConfig

        assert aoi.SeasonConfig is SeasonConfig is core_lens.SeasonConfig
        assert getattr(aoi, "_REGISTRY") is _REGISTRY

    def test_import_does_not_load_pandas_or_optional_extras(self) -> None:
        code = (
            "import sys, core_lens; "
            "heavy = ['pandas', 'scipy', 'statsmodels', 'bokeh', 'lonboard', "
            "'matplotlib', 'geopandas', 'pyarrow.dataset']; "
            "print([m for m in heavy if m in sys.modules])"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]"
