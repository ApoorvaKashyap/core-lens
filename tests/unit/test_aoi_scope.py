"""AoI(scope=) and BaseEntity.aoi_scope choose how a named AoI scopes each entity."""

from typing import Any

import pytest

from core_lens.aoi import AoI
from core_lens.base.entity import BaseEntity


class TestAoIScope:
    @pytest.fixture()
    def spy(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
        calls: list[tuple[str, Any]] = []

        def where(self: BaseEntity, **kw: Any) -> Any:
            calls.append(("where", kw))
            return _FakeView()

        def spatial_filter(self: BaseEntity, **kw: Any) -> Any:
            calls.append(("spatial_filter", kw.get("relationship", "centroid")))
            return _FakeView()

        monkeypatch.setattr(BaseEntity, "where", where)
        monkeypatch.setattr(BaseEntity, "spatial_filter", spatial_filter)
        monkeypatch.setattr(
            AoI, "_boundary_filters", lambda self: {"district": "TestDistrict"}
        )
        monkeypatch.setattr(AoI, "geometry", property(lambda self: "polygon"))
        return calls

    def test_default_is_attribute(self, registered_entity_cls: Any, spy: Any) -> None:
        AoI(".", district="TestDistrict").minimalmws
        assert [c[0] for c in spy] == ["where"]

    @pytest.mark.parametrize("mode", ["centroid", "area"])
    def test_string_scope_applies_to_every_entity(
        self, registered_entity_cls: Any, spy: Any, mode: str
    ) -> None:
        AoI(".", district="TestDistrict", scope=mode).minimalmws
        assert spy == [("spatial_filter", mode)]

    def test_dict_scope_is_per_entity(
        self, registered_entity_cls: Any, spy: Any
    ) -> None:
        aoi = AoI(".", district="TestDistrict", scope={"minimalmws": "centroid"})
        aoi.minimalmws
        assert spy == [("spatial_filter", "centroid")]

    def test_entity_declares_its_scope(
        self, registered_entity_cls: Any, spy: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(registered_entity_cls, "aoi_scope", "centroid")
        AoI(".", district="TestDistrict").minimalmws
        assert spy == [("spatial_filter", "centroid")]

    def test_aoi_scope_beats_entity_attribute(
        self, registered_entity_cls: Any, spy: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(registered_entity_cls, "aoi_scope", "centroid")
        AoI(".", district="TestDistrict", scope="attribute").minimalmws
        assert [c[0] for c in spy] == ["where"]

    def test_bad_mode(self, registered_entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="unknown mode 'polygon'"):
            AoI(".", district="x", scope="polygon")

    def test_unknown_entity(self, registered_entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="unknown entity 'nope'"):
            AoI(".", district="x", scope={"nope": "centroid"})

    def test_scope_needs_named_places(self, registered_entity_cls: Any) -> None:
        with pytest.raises(ValueError, match="named places"):
            AoI(".", bbox=(0, 0, 1, 1), scope="centroid")


class _FakeView:
    _season_config: Any = None
