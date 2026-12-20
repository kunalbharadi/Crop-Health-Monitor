"""Isolated controlled ML verification & input-output dependency tests (Audit Sections 4, 6, 8)."""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from app.ml_config import MLConfig
from app.ml_eval import (
    run_adaptive_isolation_forest,
    run_isolation_forest,
    run_kmeans_zones,
    run_pca_analysis,
    select_optimal_kmeans,
)


def test_controlled_a_uniform_dataset(caplog):
    """Test A: Uniform field must not be split into fake clusters or forced 10% anomalies."""
    uniform = np.full((64, 3), [0.72, 0.01, 0.35], dtype=np.float64)
    with caplog.at_level(logging.INFO, logger="app.ml"):
        km = select_optimal_kmeans(
            uniform,
            feature_names=["ndvi_latest", "delta_ndvi", "ndmi"],
            input_source="controlled_uniform",
        )
        iso = run_adaptive_isolation_forest(uniform, input_source="controlled_uniform")

    assert km["status"] == "uniform_field"
    assert km["selected_k"] == 1
    assert km["is_uniform"] is True
    assert km["silhouette_score"] is None
    assert km["diagnostics"]["execution_status"] == "uniform_field"
    assert km["diagnostics"]["valid_sample_count"] == 64
    assert km["diagnostics"]["feature_count"] == 3

    assert iso["anomaly_count"] == 0
    assert iso["estimated_contamination"] == 0.0
    assert iso["diagnostics"]["execution_status"] == "computed"
    assert any("ml_execution" in rec.message for rec in caplog.records)


def test_controlled_b_two_group_dataset():
    """Test B: Two clearly distinguishable groups yield k=2, high silhouette, and accurate centroids."""
    rng = np.random.default_rng(101)
    healthy = rng.normal(loc=[0.78, 0.04], scale=[0.015, 0.01], size=(50, 2))
    stressed = rng.normal(loc=[0.24, -0.32], scale=[0.015, 0.01], size=(50, 2))
    data = np.vstack([healthy, stressed])

    res = select_optimal_kmeans(
        data,
        feature_names=["ndvi_latest", "delta_ndvi"],
        config=MLConfig(kmeans_k_min=2, kmeans_k_max=5),
        input_source="controlled_two_group",
    )
    assert res["status"] == "clustered"
    assert res["selected_k"] == 2
    assert res["silhouette_score"] is not None and res["silhouette_score"] > 0.85
    assert res["davies_bouldin_index"] is not None and res["davies_bouldin_index"] < 0.30

    # Verify labels match the two true planted groups (regardless of whether cluster ID is 0 or 1)
    labels = res["labels"]
    assert np.unique(labels[:50]).size == 1
    assert np.unique(labels[50:]).size == 1
    assert labels[0] != labels[50]

    centroids = res["centroids"]
    hi_idx = int(np.argmax(centroids[:, 0]))
    lo_idx = 1 - hi_idx
    assert centroids[hi_idx, 0] == pytest.approx(0.78, abs=0.02)
    assert centroids[lo_idx, 0] == pytest.approx(0.24, abs=0.02)


def test_controlled_c_anomaly_dataset():
    """Test C: Unusual outlier patch receives much higher anomaly scores than normal background."""
    rng = np.random.default_rng(202)
    normal = rng.normal(loc=[0.70, 0.0, 0.40], scale=[0.02, 0.01, 0.02], size=(180, 3))
    unusual = rng.normal(loc=[0.12, -0.45, -0.25], scale=[0.02, 0.02, 0.02], size=(8, 3))
    data = np.vstack([normal, unusual])

    iso = run_adaptive_isolation_forest(data, n_trees=64, seed=42, input_source="controlled_anomaly")
    scores = iso["scores"]
    anoms = iso["anomalies"]

    mean_normal = float(np.mean(scores[:180]))
    mean_unusual = float(np.mean(scores[180:]))
    assert mean_unusual > mean_normal + 0.15
    assert int(np.sum(anoms[180:])) >= 7
    assert int(np.sum(anoms[:180])) <= 4
    assert iso["diagnostics"]["valid_sample_count"] == 188


def test_controlled_d_invalid_dataset():
    """Test D: NaN, +/-inf, and insufficient samples are safely masked or rejected without fabrication."""
    bad = np.array(
        [
            [0.65, 0.02],
            [np.nan, 0.01],
            [0.64, np.inf],
            [-np.inf, 0.0],
            [0.20, -0.30],
        ],
        dtype=np.float64,
    )
    km = select_optimal_kmeans(bad, input_source="controlled_invalid")
    assert km["status"] == "insufficient_samples"
    assert km["selected_k"] is None
    assert km["valid_samples"] == 2
    assert km["invalid_samples"] == 3
    assert km["diagnostics"]["error"] is not None

    # Direct low-level K-Means & Isolation Forest still mask invalid rows safely
    labels, _ = run_kmeans_zones(bad, k=2, seed=42)
    assert labels[1] == -1 and labels[2] == -1 and labels[3] == -1
    assert labels[0] >= 0 and labels[4] >= 0

    anoms, scores = run_isolation_forest(bad, n_trees=16, seed=42)
    assert bool(anoms[1]) is False and bool(anoms[2]) is False and bool(anoms[3]) is False
    assert np.isnan(scores[1]) and np.isnan(scores[2]) and np.isnan(scores[3])

    all_nan = np.full((20, 2), np.nan, dtype=np.float64)
    iso_nan = run_adaptive_isolation_forest(all_nan, input_source="controlled_all_nan")
    assert iso_nan["anomaly_count"] == 0
    assert iso_nan["diagnostics"]["execution_status"] == "insufficient_samples"


def test_controlled_e_pca_dataset():
    """Test E: Known linear feature correlation produces expected components and explained variance."""
    rng = np.random.default_rng(303)
    z1 = rng.normal(0.0, 1.0, size=120)
    z2 = rng.normal(0.0, 1.0, size=120)
    # 5 features where features 0..2 mirror z1 and features 3..4 mirror z2
    x = np.column_stack(
        [
            z1,
            2.0 * z1 + 0.01 * rng.normal(size=120),
            -0.5 * z1 + 0.01 * rng.normal(size=120),
            z2,
            1.5 * z2 + 0.01 * rng.normal(size=120),
        ]
    )
    pca = run_pca_analysis(x, variance_threshold=0.95, max_components=5, input_source="controlled_pca")
    assert pca["status"] == "computed"
    assert pca["n_components_selected"] == 2
    assert pca["selected_cumulative_variance"] >= 0.99
    assert sum(pca["explained_variance_ratio"]) == pytest.approx(1.0, abs=1e-3)
    assert pca["diagnostics"]["execution_status"] == "computed"


def test_input_output_dependency_and_config_sensitivity():
    """Section 6: Verify outputs actually track input distributions and configuration changes."""
    rng = np.random.default_rng(404)
    base_a = rng.normal(loc=[0.25, -0.10], scale=0.02, size=(40, 2))
    base_b = rng.normal(loc=[0.75, 0.05], scale=0.02, size=(40, 2))
    data_1 = np.vstack([base_a, base_b])
    # Shifted dataset (+0.15 on col 0, -0.05 on col 1)
    data_2 = data_1 + np.array([0.15, -0.05])

    r1 = select_optimal_kmeans(data_1, config=MLConfig(kmeans_k_min=2, kmeans_k_max=4))
    r2 = select_optimal_kmeans(data_2, config=MLConfig(kmeans_k_min=2, kmeans_k_max=4))
    c1 = np.sort(r1["centroids"][:, 0])
    c2 = np.sort(r2["centroids"][:, 0])
    assert np.allclose(c2 - c1, 0.15, atol=0.01)

    # Changing config k_min/k_max alters candidate evaluations and selected k
    c3 = rng.normal(loc=[0.50, 0.00], scale=0.02, size=(40, 2))
    three_grp = np.vstack([base_a, base_b, c3])
    cfg_2 = MLConfig(kmeans_k_min=2, kmeans_k_max=2)
    cfg_4 = MLConfig(kmeans_k_min=2, kmeans_k_max=4)
    out_2 = select_optimal_kmeans(three_grp, config=cfg_2)
    out_4 = select_optimal_kmeans(three_grp, config=cfg_4)
    assert out_2["selected_k"] == 2 and len(out_2["candidate_evaluations"]) == 1
    assert out_4["selected_k"] == 3 and len(out_4["candidate_evaluations"]) == 3

    # Making an outlier more extreme changes Isolation Forest anomaly score vs mild perturbation
    bg = rng.normal(loc=[0.65, 0.0], scale=0.015, size=(120, 2))
    mild = np.vstack([bg, [[0.58, -0.03]]])
    extreme = np.vstack([bg, [[0.02, -0.75]]])
    iso_mild = run_adaptive_isolation_forest(mild, n_trees=64, seed=42)
    iso_ext = run_adaptive_isolation_forest(extreme, n_trees=64, seed=42)
    assert iso_ext["scores"][-1] > iso_mild["scores"][-1]

    # Changing PCA variance_threshold changes n_components_selected
    x_multi = rng.normal(size=(100, 6)) @ np.diag([3.0, 2.0, 1.5, 0.8, 0.3, 0.1])
    pca_70 = run_pca_analysis(x_multi, variance_threshold=0.70, max_components=6)
    pca_98 = run_pca_analysis(x_multi, variance_threshold=0.98, max_components=6)
    assert pca_98["n_components_selected"] > pca_70["n_components_selected"]

    # Diagnostics payload never leaks local file paths or credentials
    diag_blob = json.dumps(pca_98["diagnostics"])
    assert "Users" not in diag_blob and "POSTGRES" not in diag_blob
