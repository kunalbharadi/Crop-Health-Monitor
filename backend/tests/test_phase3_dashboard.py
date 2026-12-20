"""Phase 3 tests: farmer-friendly dashboard summary, 8-point inspection report, glossary, and technical details."""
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
from pyproj import Transformer
import pytest
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app import accounts, main
from app.database import ROOT, connect
from app.satellite import BandAsset, SceneCandidate

PASSWORD = "a memorable testing passphrase"
SHAPE = {
    "type": "Polygon",
    "coordinates": [[[75.0, 19.0], [75.004, 19.0], [75.004, 19.004], [75.0, 19.004], [75.0, 19.0]]],
}


def _write_scene(folder: Path, *, scene_id: str, acquired_at: datetime, drop_nw: bool = False, all_cloud: bool = False) -> SceneCandidate:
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

    for name, arr in [("B02", blue), ("B03", green), ("B04", red), ("B08", nir)]:
        with rasterio.open(
            folder / f"{name}.tif", "w", driver="GTiff", height=h10, width=w10,
            count=1, dtype="uint16", crs="EPSG:32643", transform=t10, nodata=0,
        ) as dst:
            dst.write(arr, 1)

    t20 = from_origin(ox, oy, 20.0, 20.0)
    scl = np.full((25, 25), 9 if all_cloud else 4, dtype=np.uint8)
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
        cloud_cover=99.0 if all_cloud else 2.0,
        assets={
            "blue": BandAsset("blue", str(folder / "B02.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "green": BandAsset("green", str(folder / "B03.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "red": BandAsset("red", str(folder / "B04.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "nir": BandAsset("nir", str(folder / "B08.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "scl": BandAsset("scl", str(folder / "SCL.tif"), 1.0, 0.0, 0, 20.0, "EPSG:32643"),
        },
    )


@pytest.fixture
def database(monkeypatch, tmp_path):
    name = "monitor_p3dash_" + uuid4().hex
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


def test_farmer_report_single_date_multi_date_cloudy_and_isolation(database, tmp_path, monkeypatch):
    owner, other = Client(), Client()
    owner.register("p3d_owner")
    other.register("p3d_other")

    farm = owner.request(
        "POST",
        "/farms",
        json={"name": "Phase 3 Farmer Field", "crop": "Cotton", "sowing_date": "2026-06-15", "boundary": SHAPE},
    ).json()
    farm_id = farm["id"]
    season_id = farm["seasons"][0]["id"]

    now = datetime.now(timezone.utc)
    d1 = tmp_path / "d1"; d2 = tmp_path / "d2"; d3 = tmp_path / "d3"
    d1.mkdir(); d2.mkdir(); d3.mkdir()
    s1 = _write_scene(d1, scene_id="S2_P3D_1", acquired_at=now - timedelta(days=20))
    s2 = _write_scene(d2, scene_id="S2_P3D_2", acquired_at=now - timedelta(days=2), drop_nw=True)
    s3 = _write_scene(d3, scene_id="S2_P3D_CLOUD", acquired_at=now - timedelta(days=1), all_cloud=True)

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

    # 1) Single-date report: honest limitation, all 7 glossary terms, secondary technical details
    id1 = _run(s1, "2026-11-20", "2026-12-05")
    rep1 = owner.request("GET", f"/analyses/{id1}/farmer-report")
    assert rep1.status_code == 200, rep1.text
    b1 = rep1.json()
    assert b1["overall_condition"]["status"] in ("healthy_steady", "watch_closely", "needs_attention")
    assert "No earlier compatible satellite observation" in b1["historical_comparison"]
    assert len(b1["term_explanations"]) == 7
    assert {t["term"] for t in b1["term_explanations"]} == {
        "NDVI", "NDRE", "K-Means", "Isolation Forest", "Anomaly score", "PCA", "Vegetation decline"
    }
    assert b1["technical_details"]["ndvi_stats"]["median"] is not None
    assert len(b1["technical_details"]["zone_table"]) >= 4

    # 2) Multi-date report with NW drop + ML eval attached
    id2 = _run(s2, "2026-12-06", "2026-12-20")
    assert owner.request("POST", f"/analyses/{id2}/ml-eval").status_code == 200
    rep2 = owner.request("GET", f"/analyses/{id2}/farmer-report")
    assert rep2.status_code == 200
    b2 = rep2.json()
    assert b2["overall_condition"]["status"] == "needs_attention"
    assert b2["areas_needing_attention"] >= 1
    assert b2["highest_priority_zone"] is not None
    assert "North" in b2["highest_priority_zone"]["position"] and "West" in b2["highest_priority_zone"]["position"]
    ir = b2["inspection_report"]
    assert ir["areas_requiring_attention_count"] >= 1
    assert "Zone" in ir["highest_priority_zone"]
    assert len(ir["supporting_measurements"]) >= 2
    assert ir["next_monitoring_step"]
    assert b2["technical_details"]["ml_summary"]["ml_comparison"] is not None

    # 3) Cloudy/no-data analysis -> insufficient_data report without inventing metrics
    id3 = _run(s3, "2026-12-18", "2026-12-20")
    rep3 = owner.request("GET", f"/analyses/{id3}/farmer-report")
    assert rep3.status_code == 200
    b3 = rep3.json()
    assert b3["overall_condition"]["status"] == "insufficient_data"
    assert b3["areas_needing_attention"] == 0

    # 4) Cross-account isolation
    assert other.request("GET", f"/analyses/{id2}/farmer-report").status_code == 404
