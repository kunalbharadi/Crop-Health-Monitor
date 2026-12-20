"""Phase 5 tests: deterministic recommendations, 7-question summary, disease linking, conflicts & follow-up."""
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
from psycopg.types.json import Jsonb
from pyproj import Transformer
import pytest
import rasterio
from rasterio.io import MemoryFile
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


def _write_scene(
    folder: Path,
    *,
    scene_id: str,
    acquired_at: datetime,
    drop_nw: bool = False,
    recovered: bool = False,
    worsen_all: bool = False,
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
    elif worsen_all:
        red[:, :] = 5200
        nir[:, :] = 4200
    elif recovered:
        red[:, :] = 2100
        nir[:, :] = 8200

    for name, arr in [("B02", blue), ("B03", green), ("B04", red), ("B08", nir)]:
        with rasterio.open(
            folder / f"{name}.tif", "w", driver="GTiff", height=h10, width=w10,
            count=1, dtype="uint16", crs="EPSG:32643", transform=t10, nodata=0,
        ) as dst:
            dst.write(arr, 1)

    t20 = from_origin(ox, oy, 20.0, 20.0)
    with rasterio.open(
        folder / "SCL.tif", "w", driver="GTiff", height=25, width=25,
        count=1, dtype="uint8", crs="EPSG:32643", transform=t20, nodata=0,
    ) as dst:
        dst.write(np.full((25, 25), 4, dtype=np.uint8), 1)

    return SceneCandidate(
        provider="earth-search",
        product="sentinel-2-l2a",
        scene_id=scene_id,
        acquired_at=acquired_at,
        native_resolution_m=10.0,
        crs="EPSG:32643",
        cloud_cover=2.0,
        assets={
            "blue": BandAsset("blue", str(folder / "B02.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "green": BandAsset("green", str(folder / "B03.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "red": BandAsset("red", str(folder / "B04.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "nir": BandAsset("nir", str(folder / "B08.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "scl": BandAsset("scl", str(folder / "SCL.tif"), 1.0, 0.0, 0, 20.0, "EPSG:32643"),
        },
    )


def _make_leaf_png() -> bytes:
    rng = np.random.default_rng(5)
    r = rng.integers(35, 70, size=(140, 140), dtype=np.uint8)
    g = rng.integers(120, 185, size=(140, 140), dtype=np.uint8)
    b = rng.integers(30, 60, size=(140, 140), dtype=np.uint8)
    r[30:80, 30:80] = 190
    g[30:80, 30:80] = 110
    b[30:80, 30:80] = 35
    with MemoryFile() as mf:
        with mf.open(driver="PNG", height=140, width=140, count=3, dtype="uint8") as dst:
            dst.write(np.stack([r, g, b], axis=0))
        return mf.read()


@pytest.fixture
def database(monkeypatch, tmp_path):
    name = "monitor_p5rec_" + uuid4().hex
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
            monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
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


def test_recommendations_engine_disease_connection_conflicts_and_followup(database, tmp_path, monkeypatch):
    owner, other = Client(), Client()
    owner.register("p5r_owner")
    other.register("p5r_other")

    farm = owner.request(
        "POST",
        "/farms",
        json={"name": "Phase 5 Rec Field", "crop": "Cotton", "sowing_date": "2026-06-15", "boundary": SHAPE},
    ).json()
    farm_id = farm["id"]
    season_id = farm["seasons"][0]["id"]

    # 1) Insufficient evidence (no analysis yet) -> works offline without Ollama and answers all 7 questions
    empty_rec = owner.request("GET", f"/farms/{farm_id}/recommendations")
    assert empty_rec.status_code == 200, empty_rec.text
    eb = empty_rec.json()
    assert len(eb["seven_question_summary"]) == 7
    assert eb["recommendations"][0]["category"] == "data_limitation"

    now = datetime.now(timezone.utc)
    d1 = tmp_path / "d1"; d2 = tmp_path / "d2"; d3 = tmp_path / "d3"
    d1.mkdir(); d2.mkdir(); d3.mkdir()
    s1 = _write_scene(d1, scene_id="S2_R1", acquired_at=now - timedelta(days=25))
    s2 = _write_scene(d2, scene_id="S2_R2", acquired_at=now - timedelta(days=10), drop_nw=True)
    s3 = _write_scene(d3, scene_id="S2_R3", acquired_at=now - timedelta(days=2), worsen_all=True)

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

    # 2) Steady first analysis + separate leaf photo upload -> conflicting evidence communicated honestly
    id1 = _run(s1, "2026-11-15", "2026-11-28")
    photo_r = owner.request(
        "POST",
        "/disease/detect",
        files={"image": ("leaf.png", _make_leaf_png(), "image/png")},
        data={
            "crop_type": "Cotton",
            "plant_part": "leaf",
            "farm_id": farm_id,
            "analysis_id": id1,
            "zone_label": "Zone A (North-West)",
            "symptoms": "Brown spots",
        },
    )
    assert photo_r.status_code == 201, photo_r.text
    photo_id = photo_r.json()["id"]

    # Also mark the photo prediction as 'inconclusive' in DB to verify conflict check when satellite is steady
    with connect() as conn:
        conn.execute(
            "UPDATE disease_assessments SET prediction_result = jsonb_set(prediction_result, '{status}', '\"inconclusive\"') WHERE id = %s",
            (photo_id,),
        )
    conflict_rec = owner.request("POST", f"/farms/{farm_id}/recommendations/generate", json={"analysis_id": id1}).json()
    assert any("different signals" in r["reason"] or "unconfirmed" in r["recommended_action"] for r in conflict_rec["recommendations"])

    # 3) Localized NW drop + dry weather + linked disease photo -> combined unconfirmed recommendation + water stress
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO weather_snapshots (farm_id, grid_lat, grid_lon, status, daily)
            VALUES (%s, 19.0, 75.0, 'available', %s)
            """,
            (
                farm_id,
                Jsonb([
                    {"date": "2026-12-08", "kind": "observation", "temp_max_c": 37.0, "temp_min_c": 21.0, "precip_mm": 0.0, "et0_mm": 5.4},
                ]),
            ),
        )
    id2 = _run(s2, "2026-12-01", "2026-12-12")
    rec2 = owner.request("POST", f"/farms/{farm_id}/recommendations/generate", json={"analysis_id": id2}).json()
    cats2 = {r["category"] for r in rec2["recommendations"]}
    assert "water_stress" in cats2
    assert "possible_disease" in cats2
    dis_rec = next(r for r in rec2["recommendations"] if r["category"] == "possible_disease" and r["analysis_id"] == id2)
    assert dis_rec["disease_confirmed"] is False
    assert dis_rec["expert_verification_necessary"] is True
    assert "NOT a confirmed diagnosis" in dis_rec["recommended_action"]

    # 4) Farmer follow-up + separate expert verification + completion
    fup = owner.request(
        "PATCH",
        f"/recommendations/{dis_rec['id']}/followup",
        json={
            "status": "completed",
            "farmer_feedback": "Checked NW rows; soil dry and spots visible.",
            "visible_symptoms": "Lower leaf spots",
            "follow_up_photo_assessment_id": photo_id,
            "expert_confirmed": True,
            "expert_notes": "Agronomist confirmed early Alternaria spot.",
        },
    )
    assert fup.status_code == 200, fup.text
    fup_body = fup.json()
    assert fup_body["status"] == "completed"
    assert fup_body["completed_at"] is not None
    assert fup_body["expert_confirmed"] is True

    # Log separate farmer vs expert inspections and confirm counts stay separate
    assert owner.request(
        "POST",
        f"/farms/{farm_id}/inspections",
        json={"findings": "Farmer saw dry soil", "condition_tag": "water_stress", "observation_source": "farmer"},
    ).status_code == 201
    assert owner.request(
        "POST",
        f"/farms/{farm_id}/inspections",
        json={"findings": "KVK confirmed spot", "condition_tag": "pest_or_disease", "observation_source": "expert", "expert_name": "Dr. Patil"},
    ).status_code == 201

    # 5) Subsequent worsening satellite observation -> automatic follow-up outcome = further_deterioration + persistent alert
    _run(s3, "2026-12-13", "2026-12-20")
    rec3 = owner.request("GET", f"/farms/{farm_id}/recommendations").json()
    assert rec3["follow_up_summary"]["outcome_counts"]["further_deterioration"] >= 1
    assert rec3["follow_up_summary"]["farmer_observations_count"] == 1
    assert rec3["follow_up_summary"]["expert_verified_observations_count"] == 1
    assert any(r["category"] == "persistent_deterioration" for r in rec3["recommendations"])

    # 6) Cross-account isolation
    assert other.request("GET", f"/farms/{farm_id}/recommendations").status_code == 404
    assert other.request("PATCH", f"/recommendations/{dis_rec['id']}/followup", json={"status": "open"}).status_code == 404
