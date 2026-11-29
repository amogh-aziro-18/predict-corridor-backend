"""U2.8 — Renewables GIS layers (12 registry points, filterable)."""

from __future__ import annotations

from collections import Counter

from fastapi.testclient import TestClient

from app.db.seed import seed_all
from app.main import app
from app.utilities.renewables.seed_catalog import RENEWABLES_ASSET_IDS


def test_gis_renewables_layers_twelve_assets_four_zones() -> None:
    seed_all()
    client = TestClient(app)
    res = client.get("/api/gis/layers", params={"utility": "renewables"})
    assert res.status_code == 200, res.text
    body = res.json()
    features = body["assets"]["features"]
    assert body["assets"]["meta"]["feature_count"] == 12
    assert len(features) == 12
    assert all(f["properties"]["utility_kind"] == "renewables" for f in features)
    assert {f["properties"]["asset_id"] for f in features} == set(RENEWABLES_ASSET_IDS)

    zones = Counter(f["properties"]["zone_id"] for f in features)
    assert set(zones) == {"zone-a", "zone-b", "zone-c", "zone-d"}
    assert all(zones[z] == 3 for z in zones)

    types = {f["properties"]["asset_type"] for f in features}
    assert types == {
        "solar_array",
        "wind_turbine",
        "inverter_station",
    }

    for feat in features:
        assert feat["geometry"]["type"] == "Point"
        lon, lat = feat["geometry"]["coordinates"]
        assert isinstance(lat, (int, float)) and isinstance(lon, (int, float))
        assert 28.4 <= lat <= 28.8
        assert 77.1 <= lon <= 77.4
        assert feat["properties"]["coordinate_source"] == "postgresql_asset_registry"


def test_gis_unfiltered_layers_include_renewables() -> None:
    seed_all()
    client = TestClient(app)
    body = client.get("/api/gis/layers").json()
    utilities = {f["properties"]["utility_kind"] for f in body["assets"]["features"]}
    assert "renewables" in utilities
    renewables = [
        f
        for f in body["assets"]["features"]
        if f["properties"]["utility_kind"] == "renewables"
    ]
    assert len(renewables) == 12
