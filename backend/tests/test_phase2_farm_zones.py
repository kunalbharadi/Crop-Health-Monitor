"""Phase 2 tests: dynamic NDVI baselines, stress separation, geographical zone ranking, and map APIs."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
import httpx
import numpy as np
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pyproj import Transformer
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import shape
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app import accounts, main
from app.database import ROOT, connect
from app.farm_zones import PRIORITY_HIGH, PRIORITY_INSUFFICIENT, PRIORITY_LOW, _validate_crs_and_bounds, classify_stress_signals
from app.satellite import BandAsset, SceneCandidate
from app.zone_config import ZoneAnalysisConfig

PASSWORD = "a memorable testing passphrase"
BIG_SHAPE = {
    "type": "Polygon",
    "coordinates": [[[75.0, 19.0], [75.004, 19.0], [75.004, 19.004], [75.0, 19.004], [75.0, 19.0]]],
}
TINY_SHAPE = {
    "type": "Polygon",
    "coordinates": [[[75.0, 19.0], [75.0003, 19.0], [75.0003, 19.0003], [75.0, 19.0003], [75.0, 19.0]]],
}


def _write_quadrant_scene(
    folder: Path,
    *,
    scene_id: str,
    acquired_at: datetime,
    drop_nw: bool = False,
    drop_ne: bool = False,
    cloudy_se: bool = False,
) -> SceneCandidate:
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    xs, ys = to_utm.transform([75.0, 75.004], [19.0, 19.004])
    ox = float(np.floor(min(xs) / 20.0) * 20.0 - 20.0)
    oy = float(np.ceil(max(ys) / 20.0) * 20.0 + 20.0)

    h10, w10 = 50, 50
    t10 = from_origin(ox, oy, 10.0, 10.0)
    blue = np.full((h10, w10), 2000, dtype=np.uint16)
    green = np.full((h10, w10), 2500, dtype=np.uint16)
    red = np.full((h10, w10), 2500, dtype=np.uint16)
    nir = np.full((h10, w10), 7500, dtype=np.uint16)

    if drop_nw:
        red[:24, :24] = 4800
        nir[:24, :24] = 4600
    if drop_ne:
        red[:24, 24:] = 4800
        nir[:24, 24:] = 4600

    for name, arr in [("B02", blue), ("B03", green), ("B04", red), ("B08", nir)]:
        with rasterio.open(
            folder / f"{name}.tif", "w", driver="GTiff", height=h10, width=w10,
            count=1, dtype="uint16", crs="EPSG:32643", transform=t10, nodata=0,
        ) as dst:
            dst.write(arr, 1)

    t20 = from_origin(ox, oy, 20.0, 20.0)
    scl = np.full((25, 25), 4, dtype=np.uint8)
    if cloudy_se:
        scl[12:, 12:] = 9  # South-East quadrant cloud masked
    with rasterio.open(
        folder / "SCL.tif", "w", driver="GTiff", height=25, width=25,
        count=1, dtype="uint8", crs="EPSG:32643", transform=t20, nodata=0,
    ) as dst:
        dst.write(scl, 1)

    return SceneCandidate(
        provider="earth-search",
        product="sentinel-2-l2a",
        scene_id=scene_id,
        acquired_at=acquired_at,
        native_resolution_m=10.0,
        crs="EPSG:32643",
        cloud_cover=8.0 if cloudy_se else 2.0,
        assets={
            "blue": BandAsset("blue", str(folder / "B02.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "green": BandAsset("green", str(folder / "B03.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "red": BandAsset("red", str(folder / "B04.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "nir": BandAsset("nir", str(folder / "B08.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "scl": BandAsset("scl", str(folder / "SCL.tif"), 1.0, 0.0, 0, 20.0, "EPSG:32643"),
        },
    )


def test_zone_config_and_stress_separation_never_diagnoses_disease():
    cfg = ZoneAnalysisConfig.from_env()
    assert cfg.min_coverage_fraction == pytest.approx(0.50)

    dry_signals = classify_stress_signals(
        ndvi_mean=0.26,
        delta_ndvi_mean=-0.18,
        ndmi_mean=-0.05,
        ndre_mean=0.20,
        anomaly_pct=20.0,
        weather={"available": True, "dry_spell": True, "heat_stress": False},
    )
    assert dry_signals["vegetation_stress"] is True
    assert dry_signals["possible_water_stress"] is True
    assert dry_signals["possible_disease_indicators"] is False
    assert dry_signals["disease_unconfirmed_only"] is True

    moist_anomaly_signals = classify_stress_signals(
        ndvi_mean=0.24,
        delta_ndvi_mean=-0.20,
        ndmi_mean=0.15,
        ndre_mean=0.14,
        anomaly_pct=22.0,
        weather={"available": True, "dry_spell": False, "heat_stress": False},
    )
    assert moist_anomaly_signals["possible_water_stress"] is False
    assert moist_anomaly_signals["possible_nutrient_stress"] is True
    assert moist_anomaly_signals["possible_disease_indicators"] is True
    assert moist_anomaly_signals["disease_unconfirmed_only"] is True

    farm_poly = shape(BIG_SHAPE)
    ok_crs = _validate_crs_and_bounds(farm_poly, [[18.999, 74.999], [19.005, 75.005]], "EPSG:32643")
    assert ok_crs["compatible"] is True
    bad_crs = _validate_crs_and_bounds(farm_poly, [[10.0, 10.0], [11.0, 11.0]], "EPSG:32643")
    assert bad_crs["compatible"] is False
    invalid_wgs = _validate_crs_and_bounds(farm_poly, [[500000.0, 2000000.0], [501000.0, 2001000.0]], "EPSG:32643")
    assert invalid_wgs["compatible"] is False


@pytest.fixture
def database(monkeypatch, tmp_path):
    name = "monitor_p2fz_" + uuid4().hex
    with connect(autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            engine = create_engine("postgresql+psycopg://", creator=lambda: connect(name), poolclass=NullPool)
            with engine.connect() as conn:
                conn.exec_driver_sql("SET statement_timeout = 0")
                conn.exec_driver_sql("CREATE EXTENSION postgis")
                conn.commit()
                config = Config(str(ROOT / "backend/alembic.ini"))
                config.attributes["connection"] = conn
                command.upgrade(config, "head")
            monkeypatch.setenv("DB_NAME", name)
            monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
            monkeypatch.setenv("ENMAP_STAC_URL", "http://127.0.0.1:1/unused")
            accounts.attempts.clear()
            yield name
            engine.dispose()
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


class Client:
    def __init__(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app),
            base_url="http://127.0.0.1:5174",
            headers={"origin": "http://127.0.0.1:5174"},
        )

    def request(self, method, url, **kwargs):
        return asyncio.run(self.client.request(method, "/api" + url, **kwargs))

    def register(self, name):
        r = self.request("POST", "/auth/register", json={"username": name, "display_name": "Farmer", "password": PASSWORD})
        assert r.status_code == 201, r.text
        self.client.headers["x-csrf-token"] = r.json()["csrf_token"]
        return r


def test_geographical_zones_ranking_dynamic_baseline_clouds_and_tiny_guard(database, tmp_path, monkeypatch):
    owner, other = Client(), Client()
    owner.register("p2_owner")
    other.register("p2_other")

    farm = owner.request(
        "POST",
        "/farms",
        json={"name": "Phase 2 Geo Farm", "crop": "Cotton", "sowing_date": "2026-06-15", "boundary": BIG_SHAPE},
    ).json()
    farm_id = farm["id"]
    season_id = farm["seasons"][0]["id"]
    farm_poly = shape(BIG_SHAPE)

    # Seed a cached dry-spell weather snapshot for stress-separation checks
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO weather_snapshots (farm_id, grid_lat, grid_lon, status, daily)
            VALUES (%s, 19.0, 75.0, 'available', %s)
            """,
            (
                farm_id,
                Jsonb([
                    {"date": "2026-12-12", "kind": "observation", "temp_max_c": 36.0, "temp_min_c": 20.0, "precip_mm": 0.0, "et0_mm": 5.2},
                    {"date": "2026-12-13", "kind": "observation", "temp_max_c": 37.0, "temp_min_c": 21.0, "precip_mm": 0.0, "et0_mm": 5.5},
                ]),
            ),
        )

    now = datetime.now(timezone.utc)
    d1 = tmp_path / "d1"; d2 = tmp_path / "d2"; d3 = tmp_path / "d3"
    d1.mkdir(); d2.mkdir(); d3.mkdir()
    s1 = _write_quadrant_scene(d1, scene_id="S2_G1", acquired_at=now - timedelta(days=30))
    s2 = _write_quadrant_scene(d2, scene_id="S2_G2", acquired_at=now - timedelta(days=15))
    s3 = _write_quadrant_scene(d3, scene_id="S2_G3", acquired_at=now - timedelta(days=2), drop_nw=True, cloudy_se=True)

    def _run(scene, s_dt, e_dt):
        class Stub:
            name = "earth-search"; product = "sentinel-2-l2a"
            def search_scenes(self, **_kw): return [scene]
        monkeypatch.setattr(
            "app.analyses.BackgroundTasks.add_task",
            lambda self, fn, *args, _p=Stub(), **kwargs: fn(*args, provider=_p, run_extra_sources=False, **kwargs),
        )
        r = owner.request("POST", f"/farms/{farm_id}/analyses", json={"season_id": season_id, "start_date": s_dt, "end_date": e_dt})
        assert r.status_code == 202
        return r.json()["id"]

    # 1) Single-date analysis -> geographical zones STILL rank and stay clipped inside farm boundary!
    id1 = _run(s1, "2026-11-01", "2026-11-25")
    z1 = owner.request("GET", f"/analyses/{id1}/zones").json()
    assert z1["dynamic_baseline"]["mode"] == "deterministic_fallback"
    g1 = z1["geographical_zone_analysis"]
    assert g1 is not None and g1["total_zones"] >= 4
    for gz in g1["zones"]:
        geom = shape(gz["geometry"])
        assert geom.difference(farm_poly).area < 1e-10
        assert "Single-date observation" in " ".join(gz["limitations"])

    # 2) Two more dates -> 2 historical baselines => dynamic_historical mode + NW HIGH PRIORITY + SE INSUFFICIENT DATA
    _run(s2, "2026-11-26", "2026-12-08")
    id3 = _run(s3, "2026-12-09", "2026-12-20")
    z3 = owner.request("GET", f"/analyses/{id3}/zone-analysis").json()
    assert z3["dynamic_baseline"]["mode"] == "dynamic_historical"
    assert z3["dynamic_baseline"]["historical_observations_count"] >= 2

    g3 = z3["geographical_zone_analysis"]
    assert g3["crs_compatibility"]["compatible"] is True
    assert g3["zones_needing_attention"] >= 1
    top = g3["highest_priority_zone"]
    assert top is not None
    assert top["priority_level"] == PRIORITY_HIGH
    assert "North" in top["position"] and "West" in top["position"]
    assert "Start with" in g3["headline"] or "comparable inspection priority" in g3["headline"]
    assert len(top["comparable_zones"]) >= 1
    assert len(top["main_detected_changes"]) >= 1
    assert "ndvi_mean" in top["supporting_measurements"]
    assert "weather" in top["available_measurements"]
    scored_top = next(z for z in g3["zones"] if z["zone_name"] == top["zone_name"])
    assert "data_freshness" in scored_top["score_components"]
    assert "data_quality" in scored_top["score_components"]

    # Cloudy SE zone must be INSUFFICIENT DATA (never silently LOW PRIORITY)
    insuff = [z for z in g3["zones"] if z["priority_level"] == PRIORITY_INSUFFICIENT]
    assert len(insuff) >= 1
    assert any("South" in z["position"] and "East" in z["position"] for z in insuff)

    # Low-priority healthy zones remain LOW PRIORITY
    low_z = [z for z in g3["zones"] if z["priority_level"] == PRIORITY_LOW]
    assert len(low_z) >= 1

    # Alert generated should reference highest-priority area and weather-informed water stress without diagnosing disease
    timeline = owner.request("GET", f"/farms/{farm_id}/timeline").json()
    assert len(timeline["alerts"]) >= 1
    assert "Priority area:" in timeline["alerts"][0]["message"]
    assert "possible water stress" in timeline["alerts"][0]["message"]

    # Cross-account isolation
    assert other.request("GET", f"/analyses/{id3}/zone-analysis").status_code == 404

    # 3) Tiny farm guard: must NOT invent tiny sub-resolution zones
    tiny_farm = owner.request(
        "POST",
        "/farms",
        json={"name": "Tiny Plot", "crop": "Wheat", "sowing_date": "2026-11-01", "boundary": TINY_SHAPE},
    ).json()
    tiny_id = owner.request(
        "POST",
        f"/farms/{tiny_farm['id']}/analyses",
        json={"season_id": tiny_farm["seasons"][0]["id"], "start_date": "2026-12-09", "end_date": "2026-12-20"},
    )
    assert tiny_id.status_code == 202
    tiny_g = owner.request("GET", f"/analyses/{tiny_id.json()['id']}/zone-analysis").json()["geographical_zone_analysis"]
    assert tiny_g["grid_shape"] == {"cols": 1, "rows": 1}
    assert tiny_g["total_zones"] == 1
