"""Phase 1 ML unit and integration tests: config, auto-k K-Means, adaptive Isolation Forest, PCA, multi-feature eval."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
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
from app.hyperspectral_lab import analyze_local_hyperspectral_tiff
from app.ml_config import MLConfig
from app.ml_eval import (
    compute_davies_bouldin_index,
    compute_silhouette_score,
    evaluate_ml_against_rules,
    run_adaptive_isolation_forest,
    run_isolation_forest,
    run_kmeans_zones,
    run_pca_analysis,
    select_optimal_kmeans,
    standardize_features,
)
from app.satellite import BandAsset, SceneCandidate


def _write_test_scene(folder: Path, *, scene_id: str, acquired_at: datetime, with_drop: bool = False) -> SceneCandidate:
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    xs, ys = to_utm.transform([75.0, 75.002], [19.0, 19.002])
    ox = float(np.floor(min(xs) / 20.0) * 20.0 - 20.0)
    oy = float(np.ceil(max(ys) / 20.0) * 20.0 + 20.0)

    h10, w10 = 30, 30
    t10 = from_origin(ox, oy, 10.0, 10.0)
    blue = np.full((h10, w10), 2000, dtype=np.uint16)
    green = np.full((h10, w10), 2500, dtype=np.uint16)
    red = np.full((h10, w10), 2500, dtype=np.uint16)
    nir = np.full((h10, w10), 7500, dtype=np.uint16)
    if with_drop:
        red[8:12, 8:12] = 4500
        nir[8:12, 8:12] = 4500

    for name, arr in [("B02", blue), ("B03", green), ("B04", red), ("B08", nir)]:
        with rasterio.open(
            folder / f"{name}.tif", "w", driver="GTiff", height=h10, width=w10,
            count=1, dtype="uint16", crs="EPSG:32643", transform=t10, nodata=0,
        ) as dst:
            dst.write(arr, 1)

    t20 = from_origin(ox, oy, 20.0, 20.0)
    with rasterio.open(
        folder / "SCL.tif", "w", driver="GTiff", height=15, width=15,
        count=1, dtype="uint8", crs="EPSG:32643", transform=t20, nodata=0,
    ) as dst:
        dst.write(np.full((15, 15), 4, dtype=np.uint8), 1)

    return SceneCandidate(
        provider="earth-search",
        product="sentinel-2-l2a",
        scene_id=scene_id,
        acquired_at=acquired_at,
        native_resolution_m=10.0,
        crs="EPSG:32643",
        cloud_cover=3.0,
        assets={
            "blue": BandAsset("blue", str(folder / "B02.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "green": BandAsset("green", str(folder / "B03.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "red": BandAsset("red", str(folder / "B04.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "nir": BandAsset("nir", str(folder / "B08.tif"), 0.0001, -0.1, 0, 10.0, "EPSG:32643"),
            "scl": BandAsset("scl", str(folder / "SCL.tif"), 1.0, 0.0, 0, 20.0, "EPSG:32643"),
        },
    )


def test_ml_config_env_overrides(monkeypatch):
    monkeypatch.setenv("CHM_ML_KMEANS_K_MIN", "3")
    monkeypatch.setenv("CHM_ML_KMEANS_K_MAX", "7")
    monkeypatch.setenv("CHM_ML_IFOREST_TREES", "96")
    monkeypatch.setenv("CHM_ML_PCA_VARIANCE", "0.90")
    cfg = MLConfig.from_env()
    assert cfg.kmeans_k_min == 3
    assert cfg.kmeans_k_max == 7
    assert cfg.iforest_n_trees == 96
    assert cfg.pca_variance_threshold == pytest.approx(0.90)


def test_invalid_raster_values_and_insufficient_samples():
    with_nan = np.array(
        [
            [0.6, 0.0],
            [np.nan, 0.1],
            [0.62, -0.01],
            [np.inf, 0.0],
            [0.2, -0.3],
        ],
        dtype=np.float64,
    )
    scaled = standardize_features(with_nan)
    assert np.all(np.isfinite(scaled[[0, 2, 4]]))
    assert np.all(np.isnan(scaled[[1, 3]]))

    labels, centroids = run_kmeans_zones(with_nan, k=2, seed=42)
    assert labels.shape == (5,)
    assert labels[1] == -1 and labels[3] == -1
    assert np.all(labels[[0, 2, 4]] >= 0)
    assert centroids.shape[1] == 2

    anoms, scores = run_isolation_forest(with_nan, n_trees=16, seed=42)
    assert anoms[1] is np.False_ and anoms[3] is np.False_
    assert np.isnan(scores[1]) and np.isnan(scores[3])
    assert np.all(np.isfinite(scores[[0, 2, 4]]))

    km_small = select_optimal_kmeans(with_nan)
    assert km_small["status"] == "insufficient_samples"
    assert km_small["selected_k"] is None
    assert km_small["valid_samples"] == 3
    assert km_small["invalid_samples"] == 2

    km_empty = select_optimal_kmeans(np.empty((0, 2), dtype=np.float64))
    assert km_empty["status"] == "insufficient_samples"
    assert km_empty["valid_samples"] == 0


def test_kmeans_auto_k_selection_and_uniform_field_handling():
    rng = np.random.default_rng(123)
    # 2 distinct clusters
    c1 = rng.normal(loc=[0.70, 0.02], scale=0.015, size=(60, 2))
    c2 = rng.normal(loc=[0.20, -0.30], scale=0.015, size=(40, 2))
    res2 = select_optimal_kmeans(
        np.vstack([c1, c2]),
        feature_names=["ndvi_latest", "delta_ndvi"],
        config=MLConfig(kmeans_k_min=2, kmeans_k_max=5),
    )
    assert res2["status"] == "clustered"
    assert res2["selected_k"] == 2
    assert res2["silhouette_score"] is not None and res2["silhouette_score"] > 0.7
    assert res2["davies_bouldin_index"] is not None and res2["davies_bouldin_index"] < 0.5
    assert len(res2["cluster_profiles"]) == 2
    assert all("ndvi_latest" in p["features"] for p in res2["cluster_profiles"])

    # 3 distinct clusters
    c3 = rng.normal(loc=[0.45, -0.10], scale=0.012, size=(50, 2))
    res3 = select_optimal_kmeans(
        np.vstack([c1, c2, c3]),
        feature_names=["ndvi_latest", "delta_ndvi"],
        config=MLConfig(kmeans_k_min=2, kmeans_k_max=5),
    )
    assert res3["selected_k"] == 3
    assert len(res3["candidate_evaluations"]) == 4  # k=2,3,4,5

    # Completely uniform healthy field must not split into 4 fake clusters
    uniform = np.full((80, 2), [0.72, 0.01], dtype=np.float64)
    res_u = select_optimal_kmeans(uniform, feature_names=["ndvi_latest", "delta_ndvi"])
    assert res_u["status"] == "uniform_field"
    assert res_u["is_uniform"] is True
    assert res_u["selected_k"] == 1
    assert res_u["silhouette_score"] is None
    assert compute_silhouette_score(standardize_features(uniform), np.zeros(80, dtype=np.int32)) is None
    assert compute_davies_bouldin_index(standardize_features(uniform), np.zeros(80, dtype=np.int32)) is None


def test_isolation_forest_adaptive_threshold_avoids_forced_10pct_on_uniform_fields():
    uniform = np.full((100, 2), [0.68, 0.0], dtype=np.float64)
    # Fixed legacy wrapper should also avoid flagging uniform identical points as 100% anomalies.
    anoms_legacy, scores_legacy = run_isolation_forest(uniform, n_trees=32, contamination=0.10, seed=42)
    assert int(np.sum(anoms_legacy)) == 0
    assert np.all(np.isfinite(scores_legacy))

    adaptive_u = run_adaptive_isolation_forest(uniform, config=MLConfig(iforest_n_trees=32))
    assert adaptive_u["anomaly_count"] == 0
    assert adaptive_u["estimated_contamination"] == 0.0

    # Tight healthy field with 6 genuine extreme outliers out of 160 points (3.75%)
    rng = np.random.default_rng(7)
    healthy = rng.normal(loc=[0.70, 0.0, 0.45], scale=[0.015, 0.01, 0.015], size=(154, 3))
    outliers = np.array(
        [
            [0.10, -0.45, -0.10],
            [0.12, -0.42, -0.08],
            [0.08, -0.50, -0.12],
            [0.14, -0.40, -0.05],
            [0.11, -0.44, -0.09],
            [0.09, -0.47, -0.11],
        ]
    )
    feats = np.vstack([healthy, outliers])
    adaptive = run_adaptive_isolation_forest(feats, n_trees=64, seed=42)
    assert int(np.sum(adaptive["anomalies"][154:])) >= 5
    # Should stay much closer to the true ~3.75% outlier rate than a forced 10% quota
    assert adaptive["estimated_contamination"] <= 0.08
    assert adaptive["score_stats"] is not None


def test_pca_cumulative_variance_selection_and_hyperspectral_lab(tmp_path):
    rng = np.random.default_rng(11)
    base = rng.normal(0.0, 1.0, size=(80, 2))
    # 6 correlated bands built mostly from 2 latent factors
    cube = np.column_stack(
        [
            base[:, 0],
            base[:, 0] * 1.1 + 0.02 * rng.normal(size=80),
            base[:, 0] * 0.9 - 0.02 * rng.normal(size=80),
            base[:, 1],
            base[:, 1] * 1.2 + 0.02 * rng.normal(size=80),
            0.01 * rng.normal(size=80),
        ]
    )
    # Inject a NaN row to verify clean sanitization
    cube[5, 2] = np.nan

    pca = run_pca_analysis(cube, variance_threshold=0.95, max_components=6)
    assert pca["status"] == "computed"
    assert pca["valid_samples"] == 79 and pca["invalid_samples"] == 1
    assert pca["n_components_selected"] <= 3
    assert pca["selected_cumulative_variance"] >= 0.95
    assert pca["cumulative_variance_ratio"][-1] <= 1.0001

    # Insufficient / zero-variance edge cases
    assert run_pca_analysis(cube[:2], min_samples=3)["status"] == "insufficient_samples"
    assert run_pca_analysis(np.ones((10, 4)))["status"] == "zero_variance"

    # End-to-end local GeoTIFF workbench preserves research_only and includes new summaries
    tif_path = tmp_path / "lab_p1.tif"
    with rasterio.open(
        tif_path, "w", driver="GTiff", height=20, width=20, count=4, dtype="uint16", nodata=0
    ) as dst:
        for b, val in enumerate([1200, 1500, 2200, 6200], start=1):
            arr = np.full((20, 20), val, dtype=np.uint16)
            arr[2:4, 2:4] = val + 1200
            dst.write(arr, b)

    out = analyze_local_hyperspectral_tiff(tif_path.read_bytes(), filename="lab_p1.tif")
    assert out["research_only"] is True
    assert out["pca_summary"]["n_components_selected"] >= 1
    assert "cumulative_variance_ratio" in out["pca_summary"]
    assert out["kmeans_summary"]["selected_k"] >= 1
    assert out["isolation_forest_summary"]["score_stats"] is not None


@pytest.fixture
def database(monkeypatch, tmp_path):
    name = "monitor_p1ml_" + uuid4().hex
    with connect(autocommit=True) as admin:
        admin.execute("SET statement_timeout = 0")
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
            accounts.attempts.clear()
            yield name
            engine.dispose()
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


def test_evaluate_ml_against_rules_uses_multi_features_and_reports_missing_history(
    database, tmp_path, monkeypatch
):
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url="http://127.0.0.1:5174",
        headers={"origin": "http://127.0.0.1:5174"},
    )
    reg = asyncio.run(
        client.request(
            "POST",
            "/api/auth/register",
            json={"username": "p1_owner", "display_name": "Farmer", "password": "a memorable testing passphrase"},
        )
    )
    assert reg.status_code == 201, reg.text
    client.headers["x-csrf-token"] = reg.json()["csrf_token"]

    farm_resp = asyncio.run(
        client.request(
            "POST",
            "/api/farms",
            json={
                "name": "P1 Multi Feature Farm",
                "crop": "Cotton",
                "sowing_date": "2026-06-15",
                "boundary": {
                    "type": "Polygon",
                    "coordinates": [[[75.0, 19.0], [75.002, 19.0], [75.002, 19.002], [75.0, 19.002]]],
                },
            },
        )
    )
    assert farm_resp.status_code == 201, farm_resp.text
    farm = farm_resp.json()
    farm_id = farm["id"]
    season_id = farm["seasons"][0]["id"]

    base_dir = tmp_path / "b"
    latest_dir = tmp_path / "l"
    base_dir.mkdir()
    latest_dir.mkdir()
    s2_base = _write_test_scene(
        base_dir, scene_id="S2_P1_BASE", acquired_at=datetime(2026, 11, 20, 5, 30, tzinfo=timezone.utc), with_drop=False
    )
    s2_latest = _write_test_scene(
        latest_dir, scene_id="S2_P1_LATEST", acquired_at=datetime(2026, 12, 14, 5, 30, tzinfo=timezone.utc), with_drop=True
    )

    monkeypatch.setenv("ENMAP_STAC_URL", "http://127.0.0.1:1/unused")
    for scene, s_dt, e_dt in [
        (s2_base, "2026-11-15", "2026-11-25"),
        (s2_latest, "2026-12-10", "2026-12-18"),
    ]:
        class StubS2:
            name = "earth-search"
            product = "sentinel-2-l2a"

            def search_scenes(self, _s=scene, **_kwargs):
                return [_s]

        monkeypatch.setattr(
            "app.analyses.BackgroundTasks.add_task",
            lambda self, fn, *args, _p=StubS2(), **kwargs: fn(
                *args, provider=_p, run_extra_sources=False, **kwargs
            ),
        )
        r = asyncio.run(
            client.request(
                "POST",
                f"/api/farms/{farm_id}/analyses",
                json={"season_id": season_id, "start_date": s_dt, "end_date": e_dt},
            )
        )
        assert r.status_code == 202, r.text
        latest_id = r.json()["id"]

    ml_resp = asyncio.run(client.request("POST", f"/api/analyses/{latest_id}/ml-eval"))
    assert ml_resp.status_code == 200, ml_resp.text
    report = ml_resp.json()

    assert report["status"] == "evaluated"
    assert "ndvi_latest" in report["feature_names"]
    assert "delta_ndvi" in report["feature_names"]
    # Extra optical layers generated from B02/B03/B04/B08 should be included automatically
    assert any(k in report["feature_names"] for k in ("evi", "savi", "ndwi"))
    assert len(report["candidates"]) == 2
    km_cand, iso_cand = report["candidates"]
    assert km_cand["selected_k"] >= 2
    assert km_cand["silhouette_score"] is not None
    assert km_cand["davies_bouldin_index"] is not None
    assert "fixed_k4_comparison" in km_cand
    assert "adaptive_threshold" in iso_cand
    assert "estimated_contamination" in iso_cand
    assert len(iso_cand["config_evaluations"]) == 2
    assert report["historical_observations"]["validation_possible"] is False
    assert report["xgboost_gate"]["decision"] == "deferred"
    assert report["xgboost_gate"]["dependency_installed"] is False
