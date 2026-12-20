"""Phase 6/Phase 1 ML evaluation: adaptive K-Means, Isolation Forest, PCA, and XGBoost gate."""
from __future__ import annotations

import importlib.util
import json
import logging
import time
import tracemalloc
from typing import Any
from uuid import UUID

import numpy as np
from psycopg.types.json import Jsonb

from app.geospatial import STATUS_VALID
from app.ml_config import MLConfig

logger = logging.getLogger("app.ml")

DEFAULT_CONFIG = MLConfig()
MIN_SUPERVISED_FARMS = DEFAULT_CONFIG.min_supervised_farms
MIN_SUPERVISED_INSPECTIONS = DEFAULT_CONFIG.min_supervised_inspections
MIN_SUPERVISED_SEASONS = DEFAULT_CONFIG.min_supervised_seasons

EXTRA_FEATURE_LAYERS = ("ndre", "ndmi", "evi", "savi", "ndwi", "radar_vh_vv", "radar_change")


def _as_2d_float(features: np.ndarray) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("Feature matrix must be 2D.")
    return arr


def _finite_row_mask(features: np.ndarray) -> np.ndarray:
    arr = _as_2d_float(features)
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    return np.all(np.isfinite(arr), axis=1)


def standardize_features(x: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance scaling with safe constant-column and NaN handling."""
    arr = _as_2d_float(x)
    if arr.shape[0] == 0:
        return arr.copy()
    valid = _finite_row_mask(arr)
    if not np.any(valid):
        return np.full_like(arr, np.nan, dtype=np.float64)
    sub = arr[valid]
    mean = np.mean(sub, axis=0)
    std = np.std(sub, axis=0)
    std[std < 1e-8] = 1.0
    scaled = (arr - mean) / std
    if not np.all(valid):
        scaled[~valid] = np.nan
    return scaled


def run_kmeans_zones(
    features: np.ndarray,
    *,
    k: int = 4,
    seed: int = 42,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means++ clustering returning (labels, centroids) in feature space."""
    arr = _as_2d_float(features)
    n, d = arr.shape
    if n == 0 or d == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, d), dtype=np.float64)

    valid = _finite_row_mask(arr)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return np.full(n, -1, dtype=np.int32), np.empty((0, d), dtype=np.float64)

    arr_valid = arr[valid]
    k_eff = max(1, min(k, n_valid))
    rng = np.random.default_rng(seed)
    x = standardize_features(arr_valid)

    # k-means++ seeding
    centroids = np.empty((k_eff, d), dtype=np.float64)
    centroids[0] = x[int(rng.integers(0, n_valid))]
    for c_idx in range(1, k_eff):
        dists = np.min(np.sum((x[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=2), axis=1)
        total = float(np.sum(dists))
        probs = dists / total if total > 0 else np.full(n_valid, 1.0 / n_valid)
        centroids[c_idx] = x[int(rng.choice(n_valid, p=probs))]

    valid_labels = np.zeros(n_valid, dtype=np.int32)
    for _ in range(max_iter):
        dists = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, valid_labels):
            break
        valid_labels = new_labels
        for c_idx in range(k_eff):
            members = x[valid_labels == c_idx]
            if members.size > 0:
                centroids[c_idx] = np.mean(members, axis=0)

    raw_centroids = np.array(
        [
            np.mean(arr_valid[valid_labels == c_idx], axis=0)
            if np.any(valid_labels == c_idx)
            else np.zeros(d, dtype=np.float64)
            for c_idx in range(k_eff)
        ],
        dtype=np.float64,
    )
    if np.all(valid):
        return valid_labels, raw_centroids

    full_labels = np.full(n, -1, dtype=np.int32)
    full_labels[valid] = valid_labels
    return full_labels, raw_centroids


def compute_silhouette_score(
    x_scaled: np.ndarray,
    labels: np.ndarray,
    *,
    max_samples: int = 1000,
    seed: int = 42,
) -> float | None:
    """Compute mean Silhouette Coefficient in [-1, 1] with deterministic subsampling for large rasters."""
    valid = _finite_row_mask(x_scaled) & (labels >= 0)
    xs = x_scaled[valid]
    ys = labels[valid]
    unique_labels = np.unique(ys)
    if xs.shape[0] < 3 or unique_labels.size < 2 or unique_labels.size >= xs.shape[0]:
        return None

    if xs.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(xs.shape[0], size=max_samples, replace=False))
        xs = xs[idx]
        ys = ys[idx]
        unique_labels = np.unique(ys)
        if unique_labels.size < 2:
            return None

    sq_norms = np.sum(xs * xs, axis=1)
    sq_dists = np.maximum(0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (xs @ xs.T))
    dists = np.sqrt(sq_dists)

    n = xs.shape[0]
    sil = np.zeros(n, dtype=np.float64)
    cluster_masks = {int(c): (ys == c) for c in unique_labels}
    for i in range(n):
        c_i = int(ys[i])
        own_mask = cluster_masks[c_i]
        own_count = int(np.sum(own_mask))
        if own_count <= 1:
            sil[i] = 0.0
            continue
        a_i = float(np.sum(dists[i, own_mask]) / (own_count - 1))
        b_i = min(
            float(np.mean(dists[i, mask]))
            for c_j, mask in cluster_masks.items()
            if c_j != c_i and np.any(mask)
        )
        denom = max(a_i, b_i)
        sil[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0
    return round(float(np.mean(sil)), 4)


def compute_davies_bouldin_index(x_scaled: np.ndarray, labels: np.ndarray) -> float | None:
    """Compute Davies-Bouldin Index (lower is better) on standardized features."""
    valid = _finite_row_mask(x_scaled) & (labels >= 0)
    xs = x_scaled[valid]
    ys = labels[valid]
    unique_labels = [int(c) for c in np.unique(ys) if np.any(ys == c)]
    if len(unique_labels) < 2:
        return None

    centroids = []
    scatters = []
    for c in unique_labels:
        members = xs[ys == c]
        mu = np.mean(members, axis=0)
        centroids.append(mu)
        scatters.append(float(np.mean(np.linalg.norm(members - mu, axis=1))))

    m = len(unique_labels)
    max_ratios: list[float] = []
    for i in range(m):
        worst = 0.0
        for j in range(m):
            if i == j:
                continue
            sep = float(np.linalg.norm(centroids[i] - centroids[j]))
            if sep <= 1e-12:
                continue
            ratio = (scatters[i] + scatters[j]) / sep
            if ratio > worst:
                worst = ratio
        max_ratios.append(worst)
    return round(float(np.mean(max_ratios)), 4) if max_ratios else None


def _summarize_clusters(
    arr_valid: np.ndarray,
    valid_labels: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Summarize each cluster solely by its actual feature distributions (never as disease labels)."""
    total = int(arr_valid.shape[0])
    profiles: list[dict[str, Any]] = []
    for cid in sorted(int(c) for c in np.unique(valid_labels) if c >= 0):
        mask = valid_labels == cid
        members = arr_valid[mask]
        count = int(members.shape[0])
        feat_stats: dict[str, dict[str, float]] = {}
        for j, fname in enumerate(feature_names):
            col = members[:, j]
            feat_stats[fname] = {
                "mean": round(float(np.mean(col)), 4),
                "std": round(float(np.std(col)), 4),
                "min": round(float(np.min(col)), 4),
                "max": round(float(np.max(col)), 4),
            }
        profiles.append(
            {
                "cluster_id": cid + 1,
                "pixel_count": count,
                "share_pct": round(100.0 * count / max(total, 1), 2),
                "features": feat_stats,
            }
        )
    return profiles


def _emit_ml_log(
    *,
    algorithm: str,
    status: str,
    input_source: str,
    input_dimensions: tuple[int, int] | list[int],
    valid_samples: int,
    feature_count: int,
    config_used: dict[str, Any],
    execution_ms: float,
    output_summary: dict[str, Any],
    error: str | None = None,
) -> dict[str, Any]:
    """Emit structured, non-sensitive ML execution diagnostics to backend logs and return a clean record."""
    record = {
        "algorithm": algorithm,
        "execution_status": status,
        "input_source": input_source,
        "input_dimensions": list(input_dimensions),
        "valid_sample_count": int(valid_samples),
        "feature_count": int(feature_count),
        "config_used": config_used,
        "execution_time_ms": round(float(execution_ms), 2),
        "output_summary": output_summary,
        "error": error,
    }
    logger.info("ml_execution %s", json.dumps(record, default=str))
    return record


def select_optimal_kmeans(
    features: np.ndarray,
    *,
    feature_names: list[str] | None = None,
    config: MLConfig | None = None,
    input_source: str = "feature_matrix",
) -> dict[str, Any]:
    """Evaluate candidate cluster counts and pick the best k using Silhouette and Davies-Bouldin."""
    t0 = time.perf_counter()
    cfg = config or MLConfig.from_env()
    arr = _as_2d_float(features)
    n, d = arr.shape
    names = feature_names or [f"feature_{i + 1}" for i in range(d)]
    cfg_dict = {
        "k_min": cfg.kmeans_k_min,
        "k_max": cfg.kmeans_k_max,
        "max_iter": cfg.kmeans_max_iter,
        "min_samples": cfg.kmeans_min_samples,
        "seed": cfg.kmeans_seed,
    }

    valid = _finite_row_mask(arr)
    n_valid = int(np.sum(valid))
    n_invalid = n - n_valid

    if n_valid < max(3, cfg.kmeans_min_samples) or d == 0:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = _emit_ml_log(
            algorithm="kmeans",
            status="insufficient_samples",
            input_source=input_source,
            input_dimensions=(n, d),
            valid_samples=n_valid,
            feature_count=d,
            config_used=cfg_dict,
            execution_ms=elapsed_ms,
            output_summary={"selected_k": None, "invalid_samples": n_invalid},
            error=f"Need at least {max(3, cfg.kmeans_min_samples)} finite rows (got {n_valid}).",
        )
        return {
            "status": "insufficient_samples",
            "total_samples": n,
            "valid_samples": n_valid,
            "invalid_samples": n_invalid,
            "selected_k": None,
            "is_uniform": False,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "candidate_evaluations": [],
            "cluster_profiles": [],
            "labels": np.full(n, -1, dtype=np.int32),
            "centroids": np.empty((0, d), dtype=np.float64),
            "diagnostics": diag,
        }

    arr_valid = arr[valid]
    stds = np.std(arr_valid, axis=0)
    unique_rows = int(np.unique(np.round(arr_valid, 8), axis=0).shape[0])
    if np.all(stds < cfg.kmeans_uniform_std_eps) or unique_rows < 2:
        full_labels = np.full(n, -1, dtype=np.int32)
        full_labels[valid] = 0
        centroid = np.mean(arr_valid, axis=0, keepdims=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = _emit_ml_log(
            algorithm="kmeans",
            status="uniform_field",
            input_source=input_source,
            input_dimensions=(n, d),
            valid_samples=n_valid,
            feature_count=d,
            config_used=cfg_dict,
            execution_ms=elapsed_ms,
            output_summary={"selected_k": 1, "is_uniform": True},
        )
        return {
            "status": "uniform_field",
            "total_samples": n,
            "valid_samples": n_valid,
            "invalid_samples": n_invalid,
            "selected_k": 1,
            "is_uniform": True,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "candidate_evaluations": [],
            "cluster_profiles": _summarize_clusters(arr_valid, np.zeros(n_valid, dtype=np.int32), names),
            "labels": full_labels,
            "centroids": centroid,
            "diagnostics": diag,
        }

    x_std = standardize_features(arr_valid)
    k_upper = min(cfg.kmeans_k_max, unique_rows, n_valid - 1)
    k_lower = min(cfg.kmeans_k_min, k_upper)

    evaluations: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    best_valid_labels: np.ndarray | None = None
    best_centroids: np.ndarray | None = None

    for k in range(k_lower, k_upper + 1):
        v_labels, raw_centroids = run_kmeans_zones(
            arr_valid, k=k, seed=cfg.kmeans_seed, max_iter=cfg.kmeans_max_iter
        )
        n_formed = int(np.unique(v_labels).size)
        if n_formed < 2:
            continue
        sil = compute_silhouette_score(
            x_std, v_labels, max_samples=cfg.kmeans_silhouette_max_samples, seed=cfg.kmeans_seed
        )
        dbi = compute_davies_bouldin_index(x_std, v_labels)
        inertia = float(
            sum(
                np.sum((x_std[v_labels == c] - np.mean(x_std[v_labels == c], axis=0)) ** 2)
                for c in np.unique(v_labels)
            )
        )
        rec = {
            "k": k,
            "clusters_formed": n_formed,
            "silhouette_score": sil,
            "davies_bouldin_index": dbi,
            "inertia": round(inertia, 2),
        }
        evaluations.append(rec)

        sil_key = sil if sil is not None else -1.0
        dbi_key = dbi if dbi is not None else float("inf")
        if best_record is None:
            is_better = True
        else:
            best_sil = best_record["silhouette_score"] if best_record["silhouette_score"] is not None else -1.0
            best_dbi = best_record["davies_bouldin_index"] if best_record["davies_bouldin_index"] is not None else float("inf")
            is_better = (sil_key > best_sil + 1e-4) or (
                abs(sil_key - best_sil) <= 1e-4 and dbi_key < best_dbi
            )
        if is_better:
            best_record = rec
            best_valid_labels = v_labels
            best_centroids = raw_centroids

    if best_record is None or best_valid_labels is None or best_centroids is None:
        full_labels = np.full(n, -1, dtype=np.int32)
        full_labels[valid] = 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = _emit_ml_log(
            algorithm="kmeans",
            status="uniform_field",
            input_source=input_source,
            input_dimensions=(n, d),
            valid_samples=n_valid,
            feature_count=d,
            config_used=cfg_dict,
            execution_ms=elapsed_ms,
            output_summary={"selected_k": 1, "is_uniform": True},
        )
        return {
            "status": "uniform_field",
            "total_samples": n,
            "valid_samples": n_valid,
            "invalid_samples": n_invalid,
            "selected_k": 1,
            "is_uniform": True,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "candidate_evaluations": evaluations,
            "cluster_profiles": _summarize_clusters(arr_valid, np.zeros(n_valid, dtype=np.int32), names),
            "labels": full_labels,
            "centroids": np.mean(arr_valid, axis=0, keepdims=True),
            "diagnostics": diag,
        }

    full_labels = np.full(n, -1, dtype=np.int32)
    full_labels[valid] = best_valid_labels
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diag = _emit_ml_log(
        algorithm="kmeans",
        status="clustered",
        input_source=input_source,
        input_dimensions=(n, d),
        valid_samples=n_valid,
        feature_count=d,
        config_used=cfg_dict,
        execution_ms=elapsed_ms,
        output_summary={
            "selected_k": best_record["k"],
            "silhouette_score": best_record["silhouette_score"],
            "davies_bouldin_index": best_record["davies_bouldin_index"],
        },
    )
    return {
        "status": "clustered",
        "total_samples": n,
        "valid_samples": n_valid,
        "invalid_samples": n_invalid,
        "selected_k": best_record["k"],
        "is_uniform": False,
        "silhouette_score": best_record["silhouette_score"],
        "davies_bouldin_index": best_record["davies_bouldin_index"],
        "candidate_evaluations": evaluations,
        "cluster_profiles": _summarize_clusters(arr_valid, best_valid_labels, names),
        "labels": full_labels,
        "centroids": best_centroids,
        "diagnostics": diag,
    }


def _avg_path_length_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649) - (2.0 * (n - 1.0) / n)


def compute_isolation_forest_scores(
    features: np.ndarray,
    *,
    n_trees: int = 64,
    max_samples: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Pure-NumPy Isolation Forest returning continuous anomaly scores in [0, 1] (NaN for invalid rows)."""
    arr = _as_2d_float(features)
    n, d = arr.shape
    if n == 0 or d == 0:
        return np.empty(0, dtype=np.float64)

    valid = _finite_row_mask(arr)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return np.full(n, np.nan, dtype=np.float64)

    x = standardize_features(arr[valid])
    rng = np.random.default_rng(seed)
    sample_size = min(max_samples, n_valid)
    height_limit = int(np.ceil(np.log2(max(sample_size, 2))))
    c_norm = max(_avg_path_length_factor(sample_size), 1e-6)
    trees = max(1, int(n_trees))

    def build_and_score(idx_sub: np.ndarray) -> np.ndarray:
        def path_lengths(node_indices: np.ndarray, sub: np.ndarray, depth: int) -> np.ndarray:
            if depth >= height_limit or sub.shape[0] <= 1:
                return np.full(
                    node_indices.shape[0],
                    float(depth) + _avg_path_length_factor(sub.shape[0]),
                    dtype=np.float64,
                )
            col = int(rng.integers(0, d))
            col_vals = sub[:, col]
            lo, hi = float(np.min(col_vals)), float(np.max(col_vals))
            if hi - lo <= 1e-12:
                return np.full(
                    node_indices.shape[0],
                    float(depth) + _avg_path_length_factor(sub.shape[0]),
                    dtype=np.float64,
                )
            split = float(rng.uniform(lo, hi))
            left_sub = sub[sub[:, col] < split]
            right_sub = sub[sub[:, col] >= split]
            go_left = x[node_indices, col] < split

            out = np.empty(node_indices.shape[0], dtype=np.float64)
            if np.any(go_left):
                out[go_left] = path_lengths(node_indices[go_left], left_sub, depth + 1)
            if np.any(~go_left):
                out[~go_left] = path_lengths(node_indices[~go_left], right_sub, depth + 1)
            return out

        return path_lengths(np.arange(n_valid), x[idx_sub], 0)

    total_depths = np.zeros(n_valid, dtype=np.float64)
    for _ in range(trees):
        sub_idx = rng.choice(n_valid, size=sample_size, replace=False) if n_valid > sample_size else np.arange(n_valid)
        total_depths += build_and_score(sub_idx)

    avg_depths = total_depths / float(trees)
    valid_scores = np.power(2.0, -avg_depths / c_norm)
    if np.all(valid):
        return valid_scores

    full_scores = np.full(n, np.nan, dtype=np.float64)
    full_scores[valid] = valid_scores
    return full_scores


def run_isolation_forest(
    features: np.ndarray,
    *,
    n_trees: int = 64,
    max_samples: int = 256,
    contamination: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Isolation Forest returning (is_anomaly_bool, anomaly_scores in [0, 1])."""
    scores = compute_isolation_forest_scores(
        features, n_trees=n_trees, max_samples=max_samples, seed=seed
    )
    n = scores.shape[0]
    if n == 0:
        return np.empty(0, dtype=bool), scores

    valid = np.isfinite(scores)
    if not np.any(valid):
        return np.zeros(n, dtype=bool), scores

    valid_scores = scores[valid]
    if np.ptp(valid_scores) <= 1e-12:
        return np.zeros(n, dtype=bool), scores

    threshold = float(np.quantile(valid_scores, 1.0 - np.clip(contamination, 0.005, 0.45)))
    anomalies = np.zeros(n, dtype=bool)
    anomalies[valid] = valid_scores >= threshold
    return anomalies, scores


def estimate_adaptive_contamination(
    scores: np.ndarray,
    *,
    score_floor: float = 0.58,
    mad_z: float = 2.5,
    max_rate: float = 0.45,
) -> dict[str, Any]:
    """Estimate anomaly mask and contamination from the score tail instead of forcing 10% flags."""
    n = scores.shape[0]
    valid = np.isfinite(scores)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {
            "anomalies": np.zeros(n, dtype=bool),
            "threshold": round(score_floor, 4),
            "estimated_contamination": 0.0,
            "anomaly_count": 0,
            "anomaly_pct": 0.0,
            "score_stats": None,
        }

    vs = scores[valid]
    med = float(np.median(vs))
    mad = float(np.median(np.abs(vs - med)))
    robust_std = 1.4826 * mad if mad > 1e-12 else float(np.std(vs))
    score_stats = {
        "min": round(float(np.min(vs)), 4),
        "median": round(med, 4),
        "p95": round(float(np.quantile(vs, 0.95)), 4),
        "max": round(float(np.max(vs)), 4),
        "std": round(float(np.std(vs)), 4),
    }

    if np.ptp(vs) <= 1e-12:
        return {
            "anomalies": np.zeros(n, dtype=bool),
            "threshold": round(score_floor, 4),
            "estimated_contamination": 0.0,
            "anomaly_count": 0,
            "anomaly_pct": 0.0,
            "score_stats": score_stats,
        }

    adaptive_thr = max(score_floor, med + mad_z * robust_std)
    flagged_valid = vs >= adaptive_thr
    rate = float(np.mean(flagged_valid))
    if rate > max_rate:
        adaptive_thr = max(score_floor, float(np.quantile(vs, 1.0 - max_rate)))
        flagged_valid = vs >= adaptive_thr
        rate = float(np.mean(flagged_valid))

    anomalies = np.zeros(n, dtype=bool)
    anomalies[valid] = flagged_valid
    count = int(np.sum(flagged_valid))
    return {
        "anomalies": anomalies,
        "threshold": round(float(adaptive_thr), 4),
        "estimated_contamination": round(rate, 4),
        "anomaly_count": count,
        "anomaly_pct": round(100.0 * count / max(n_valid, 1), 2),
        "score_stats": score_stats,
    }


def run_adaptive_isolation_forest(
    features: np.ndarray,
    *,
    n_trees: int | None = None,
    max_samples: int | None = None,
    seed: int | None = None,
    config: MLConfig | None = None,
    input_source: str = "feature_matrix",
) -> dict[str, Any]:
    """Configurable Isolation Forest with adaptive score-tail contamination estimation."""
    t0 = time.perf_counter()
    cfg = config or MLConfig.from_env()
    trees = n_trees if n_trees is not None else cfg.iforest_n_trees
    samples = max_samples if max_samples is not None else cfg.iforest_max_samples
    rng_seed = seed if seed is not None else cfg.iforest_seed
    arr = _as_2d_float(features)
    n_rows, n_cols = arr.shape
    n_valid = int(np.sum(_finite_row_mask(arr)))

    scores = compute_isolation_forest_scores(
        arr, n_trees=trees, max_samples=samples, seed=rng_seed
    )
    est = estimate_adaptive_contamination(
        scores,
        score_floor=cfg.iforest_score_floor,
        mad_z=cfg.iforest_mad_z_threshold,
        max_rate=cfg.iforest_max_contamination,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cfg_dict = {
        "n_trees": trees,
        "max_samples": samples,
        "seed": rng_seed,
        "score_floor": cfg.iforest_score_floor,
        "mad_z_threshold": cfg.iforest_mad_z_threshold,
    }
    exec_status = "computed" if n_valid > 0 else "insufficient_samples"
    diag = _emit_ml_log(
        algorithm="isolation_forest",
        status=exec_status,
        input_source=input_source,
        input_dimensions=(n_rows, n_cols),
        valid_samples=n_valid,
        feature_count=n_cols,
        config_used=cfg_dict,
        execution_ms=elapsed_ms,
        output_summary={
            "threshold": est["threshold"],
            "anomaly_count": est["anomaly_count"],
            "anomaly_pct": est["anomaly_pct"],
            "estimated_contamination": est["estimated_contamination"],
        },
        error=None if n_valid > 0 else "No finite feature rows available.",
    )
    return {
        **est,
        "scores": scores,
        "config": cfg_dict,
        "diagnostics": diag,
    }


def run_pca_analysis(
    features: np.ndarray,
    *,
    variance_threshold: float = 0.95,
    max_components: int = 10,
    min_samples: int = 3,
    input_source: str = "hyperspectral_cube",
) -> dict[str, Any]:
    """Pure-NumPy SVD PCA with cumulative explained-variance component selection."""
    t0 = time.perf_counter()
    arr = _as_2d_float(features)
    n, d = arr.shape
    valid = _finite_row_mask(arr)
    n_valid = int(np.sum(valid))
    n_invalid = n - n_valid
    cfg_dict = {
        "variance_threshold": round(float(variance_threshold), 4),
        "max_components": max_components,
        "min_samples": min_samples,
    }

    if n_valid < max(2, min_samples) or d == 0:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = _emit_ml_log(
            algorithm="pca_svd",
            status="insufficient_samples",
            input_source=input_source,
            input_dimensions=(n, d),
            valid_samples=n_valid,
            feature_count=d,
            config_used=cfg_dict,
            execution_ms=elapsed_ms,
            output_summary={"n_components_selected": 1 if d > 0 else 0},
            error=f"Need at least {max(2, min_samples)} finite rows (got {n_valid}).",
        )
        return {
            "status": "insufficient_samples",
            "valid_samples": n_valid,
            "invalid_samples": n_invalid,
            "n_features": d,
            "n_components_selected": 1 if d > 0 else 0,
            "variance_threshold": variance_threshold,
            "explained_variance_ratio": [1.0] if d > 0 else [],
            "cumulative_variance_ratio": [1.0] if d > 0 else [],
            "selected_cumulative_variance": 1.0 if d > 0 else 0.0,
            "diagnostics": diag,
        }

    x_std = standardize_features(arr[valid])
    _, svals, _ = np.linalg.svd(x_std, full_matrices=False)
    var = svals ** 2
    total_var = float(np.sum(var))
    if total_var <= 1e-12:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = _emit_ml_log(
            algorithm="pca_svd",
            status="zero_variance",
            input_source=input_source,
            input_dimensions=(n, d),
            valid_samples=n_valid,
            feature_count=d,
            config_used=cfg_dict,
            execution_ms=elapsed_ms,
            output_summary={"n_components_selected": 1, "selected_cumulative_variance": 1.0},
        )
        return {
            "status": "zero_variance",
            "valid_samples": n_valid,
            "invalid_samples": n_invalid,
            "n_features": d,
            "n_components_selected": 1,
            "variance_threshold": variance_threshold,
            "explained_variance_ratio": [1.0],
            "cumulative_variance_ratio": [1.0],
            "selected_cumulative_variance": 1.0,
            "diagnostics": diag,
        }

    ratios = var / total_var
    cumulative = np.cumsum(ratios)
    cap = min(max_components, ratios.size)
    reached = np.where(cumulative[:cap] >= variance_threshold)[0]
    n_selected = int(reached[0] + 1) if reached.size > 0 else cap
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    exp_list = [round(float(v), 4) for v in ratios[:cap]]
    cum_list = [round(float(v), 4) for v in cumulative[:cap]]
    sel_cum = round(float(cumulative[n_selected - 1]), 4)
    diag = _emit_ml_log(
        algorithm="pca_svd",
        status="computed",
        input_source=input_source,
        input_dimensions=(n, d),
        valid_samples=n_valid,
        feature_count=d,
        config_used=cfg_dict,
        execution_ms=elapsed_ms,
        output_summary={
            "n_components_selected": n_selected,
            "selected_cumulative_variance": sel_cum,
            "top_explained_variance_ratio": exp_list[:3],
        },
    )

    return {
        "status": "computed",
        "valid_samples": n_valid,
        "invalid_samples": n_invalid,
        "n_features": d,
        "n_components_selected": n_selected,
        "variance_threshold": round(float(variance_threshold), 4),
        "explained_variance_ratio": exp_list,
        "cumulative_variance_ratio": cum_list,
        "selected_cumulative_variance": sel_cum,
        "diagnostics": diag,
    }


def _benchmark(fn) -> tuple[Any, float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, round(elapsed_ms, 2), round(peak_bytes / 1024.0, 2)


def _confusion_metrics(predicted: np.ndarray, rule_flagged: np.ndarray) -> dict[str, Any]:
    pred = predicted.astype(bool)
    truth = rule_flagged.astype(bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    n = pred.size
    return {
        "flagged_pixels": int(np.sum(pred)),
        "true_positives_vs_rules": tp,
        "false_alarms_vs_rules": fp,
        "misses_vs_rules": fn,
        "agreement_rate": round((tp + tn) / n, 4) if n else 0.0,
        "precision_vs_rules": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "recall_vs_rules": round(tp / (tp + fn), 4) if (tp + fn) else None,
    }


def evaluate_xgboost_readiness(conn, *, config: MLConfig | None = None) -> dict[str, Any]:
    """Check whether enough independent field-labeled observations across held-out farms exist (M03)."""
    cfg = config or MLConfig.from_env()
    stats = conn.execute(
        """
        SELECT count(*) AS total_visits,
               count(*) FILTER (WHERE i.condition_tag <> 'unknown' AND i.analysis_id IS NOT NULL) AS labeled_visits,
               count(DISTINCT i.farm_id) FILTER (WHERE i.condition_tag <> 'unknown' AND i.analysis_id IS NOT NULL) AS labeled_farms,
               count(DISTINCT a.season_id) FILTER (WHERE i.condition_tag <> 'unknown' AND a.season_id IS NOT NULL) AS labeled_seasons
        FROM inspections i
        LEFT JOIN analyses a ON a.id = i.analysis_id
        """
    ).fetchone()

    labeled_visits = int(stats["labeled_visits"] or 0)
    labeled_farms = int(stats["labeled_farms"] or 0)
    labeled_seasons = int(stats["labeled_seasons"] or 0)
    xgb_pkg_installed = importlib.util.find_spec("xgboost") is not None

    missing: list[str] = []
    if labeled_farms < cfg.min_supervised_farms:
        missing.append(
            f"Need {cfg.min_supervised_farms} independent labeled farms for held-out splits (have {labeled_farms})."
        )
    if labeled_visits < cfg.min_supervised_inspections:
        missing.append(
            f"Need {cfg.min_supervised_inspections} ground-verified field visits linked to analyses (have {labeled_visits})."
        )
    if labeled_seasons < cfg.min_supervised_seasons:
        missing.append(
            f"Need {cfg.min_supervised_seasons} distinct seasons to test cross-season generalization (have {labeled_seasons})."
        )
    if not xgb_pkg_installed:
        missing.append("Optional xgboost Python package is not installed in this environment.")

    ready = (
        labeled_farms >= cfg.min_supervised_farms
        and labeled_visits >= cfg.min_supervised_inspections
        and labeled_seasons >= cfg.min_supervised_seasons
    )
    return {
        "model": "xgboost",
        "decision": "ready_for_experiment" if (ready and xgb_pkg_installed) else "deferred",
        "ready": ready and xgb_pkg_installed,
        "dependency_installed": xgb_pkg_installed,
        "counts": {
            "total_visits": int(stats["total_visits"] or 0),
            "labeled_visits": labeled_visits,
            "labeled_farms": labeled_farms,
            "labeled_seasons": labeled_seasons,
        },
        "thresholds": {
            "min_farms": cfg.min_supervised_farms,
            "min_visits": cfg.min_supervised_inspections,
            "min_seasons": cfg.min_supervised_seasons,
        },
        "missing_evidence": missing,
        "reason": (
            "Supervised dataset meets minimum held-out farm and season thresholds."
            if (ready and xgb_pkg_installed)
            else "Training deferred: insufficient independent ground-truth labels across held-out farms and seasons."
        ),
    }


def _load_historical_observation_summary(conn, farm_id: UUID) -> dict[str, Any]:
    """Summarize existing field inspections on the farm to ground anomaly checks without fabricating accuracy."""
    row = conn.execute(
        """
        SELECT count(*) AS total_inspections,
               count(*) FILTER (WHERE condition_tag <> 'unknown') AS labeled_inspections,
               count(*) FILTER (WHERE condition_tag IN ('water_stress', 'nutrient_stress', 'pest_or_disease', 'other')) AS issue_inspections
        FROM inspections
        WHERE farm_id = %s
        """,
        (farm_id,),
    ).fetchone()
    total = int(row["total_inspections"] or 0) if row else 0
    labeled = int(row["labeled_inspections"] or 0) if row else 0
    issues = int(row["issue_inspections"] or 0) if row else 0
    return {
        "farm_inspections": total,
        "labeled_inspections": labeled,
        "issue_inspections": issues,
        "validation_possible": labeled > 0,
        "note": (
            f"Found {labeled} labeled field inspection(s) for historical comparison."
            if labeled > 0
            else "No labeled field inspections recorded on this farm yet; anomaly accuracy against ground truth cannot be claimed."
        ),
    }


def evaluate_ml_against_rules(
    conn,
    analysis_id: UUID,
    *,
    config: MLConfig | None = None,
) -> dict[str, Any]:
    """Benchmark adaptive K-Means and Isolation Forest against Phase 5 rules (M01 + M03)."""
    from app.zones import _align_grid, _load_grid_arrays

    cfg = config or MLConfig.from_env()
    latest = conn.execute(
        "SELECT id, farm_id, baseline_analysis_id, inspection_data_path, comparison_summary FROM analyses WHERE id = %s",
        (analysis_id,),
    ).fetchone()
    if not latest:
        raise ValueError("Analysis not found.")

    latest_loaded = _load_grid_arrays(latest.get("inspection_data_path"))
    if latest_loaded is None:
        raise ValueError("Analysis raster grid is not available yet.")
    latest_meta, ndvi_latest, status_latest = latest_loaded
    h, w = ndvi_latest.shape
    bounds = latest_meta["bounds_wgs84"]

    valid_mask = (status_latest == STATUS_VALID) & np.isfinite(ndvi_latest)
    feature_cols: list[np.ndarray] = [ndvi_latest]
    feature_names: list[str] = ["ndvi_latest"]

    delta_ndvi: np.ndarray | None = None
    if latest.get("baseline_analysis_id"):
        base_row = conn.execute(
            "SELECT inspection_data_path FROM analyses WHERE id = %s",
            (latest["baseline_analysis_id"],),
        ).fetchone()
        base_loaded = _load_grid_arrays(base_row.get("inspection_data_path")) if base_row else None
        if base_loaded is not None:
            b_meta, ndvi_b_raw, status_b_raw = base_loaded
            ndvi_base, status_base = _align_grid(
                ndvi_b_raw, status_b_raw, b_meta["bounds_wgs84"], w, h, bounds
            )
            valid_mask = valid_mask & (status_base == STATUS_VALID) & np.isfinite(ndvi_base)
            delta_ndvi = ndvi_latest - ndvi_base
            feature_cols.append(delta_ndvi)
            feature_names.append("delta_ndvi")

    # Include any aligned extra satellite layers that cover most of the valid field pixels.
    layer_rows = conn.execute(
        "SELECT layer_key, grid_path FROM analysis_layers WHERE analysis_id = %s",
        (analysis_id,),
    ).fetchall()
    layers_by_key = {r["layer_key"]: r for r in layer_rows}
    base_valid_count = max(int(np.sum(valid_mask)), 1)
    for layer_key in EXTRA_FEATURE_LAYERS:
        layer_row = layers_by_key.get(layer_key)
        if not layer_row:
            continue
        loaded = _load_grid_arrays(layer_row.get("grid_path"))
        if loaded is None:
            continue
        l_meta, l_vals_raw, l_status_raw = loaded
        l_vals, l_status = _align_grid(l_vals_raw, l_status_raw, l_meta["bounds_wgs84"], w, h, bounds)
        layer_ok = (l_status == STATUS_VALID) & np.isfinite(l_vals)
        overlap = float(np.sum(valid_mask & layer_ok)) / float(base_valid_count)
        if overlap >= cfg.extra_layer_min_overlap:
            valid_mask = valid_mask & layer_ok
            feature_cols.append(l_vals)
            feature_names.append(layer_key)

    # Rule-flagged reference pixels (same decline rule as Phase 5 Z01/Z02).
    if delta_ndvi is not None:
        rule_flagged = delta_ndvi[valid_mask] <= -0.10
    else:
        rule_flagged = ndvi_latest[valid_mask] < 0.25

    valid_count = int(np.sum(valid_mask))
    total_grid_pixels = int(h * w)
    xgboost_gate = evaluate_xgboost_readiness(conn, config=cfg)
    historical_obs = _load_historical_observation_summary(conn, latest["farm_id"])

    if valid_count < cfg.kmeans_min_samples:
        report = {
            "status": "insufficient_pixels",
            "valid_pixels": valid_count,
            "invalid_or_masked_pixels": total_grid_pixels - valid_count,
            "feature_names": feature_names,
            "rule_baseline": {"decision": "adopted", "flagged_pixels": int(np.sum(rule_flagged))},
            "candidates": [],
            "xgboost_gate": xgboost_gate,
            "historical_observations": historical_obs,
            "summary": (
                f"Fewer than {cfg.kmeans_min_samples} valid pixels; "
                "unsupervised clustering skipped and Phase 5 rules retained."
            ),
        }
    else:
        features = np.column_stack([col[valid_mask] for col in feature_cols]).astype(np.float64)

        km_res, km_ms, km_kb = _benchmark(
            lambda: select_optimal_kmeans(
                features, feature_names=feature_names, config=cfg, input_source="ml_eval_benchmark"
            )
        )
        km_labels = km_res["labels"]
        km_centroids = km_res["centroids"]

        # Map clusters to an anomaly comparison mask only via actual feature values (never cluster ID).
        if km_res["is_uniform"] or km_res["selected_k"] is None or km_res["selected_k"] < 2:
            km_pred = np.zeros(valid_count, dtype=bool)
        elif "delta_ndvi" in feature_names:
            d_idx = feature_names.index("delta_ndvi")
            decline_clusters = [i for i, c in enumerate(km_centroids) if c[d_idx] <= -0.05]
            if not decline_clusters:
                decline_clusters = [int(np.argmin(km_centroids[:, d_idx]))] if np.min(km_centroids[:, d_idx]) < 0 else []
            km_pred = np.isin(km_labels, decline_clusters) if decline_clusters else np.zeros(valid_count, dtype=bool)
        else:
            n_idx = feature_names.index("ndvi_latest")
            low_clusters = [i for i, c in enumerate(km_centroids) if c[n_idx] < 0.25]
            km_pred = np.isin(km_labels, low_clusters) if low_clusters else np.zeros(valid_count, dtype=bool)

        km_metrics = _confusion_metrics(km_pred, rule_flagged)

        # Baseline comparison against legacy fixed k=4.
        fixed_labels, fixed_centroids = run_kmeans_zones(
            features, k=cfg.kmeans_default_k, seed=cfg.kmeans_seed, max_iter=cfg.kmeans_max_iter
        )
        sort_col = feature_names.index("delta_ndvi") if "delta_ndvi" in feature_names else 0
        fixed_pred = fixed_labels == int(np.argmin(fixed_centroids[:, sort_col]))
        fixed_km_metrics = _confusion_metrics(fixed_pred, rule_flagged)

        iso_res, iso_ms, iso_kb = _benchmark(
            lambda: run_adaptive_isolation_forest(features, config=cfg, input_source="ml_eval_benchmark")
        )
        iso_pred = iso_res["anomalies"]
        iso_scores = iso_res["scores"]
        iso_metrics = _confusion_metrics(iso_pred, rule_flagged)

        # Compare against fixed 10% contamination baseline and an alternate tree count (e.g. 128 trees).
        fixed_iso_pred, _ = run_isolation_forest(
            features,
            n_trees=cfg.iforest_n_trees,
            max_samples=cfg.iforest_max_samples,
            contamination=cfg.iforest_default_contamination,
            seed=cfg.iforest_seed,
        )
        fixed_iso_metrics = _confusion_metrics(fixed_iso_pred, rule_flagged)
        alt_trees = min(512, cfg.iforest_n_trees * 2)
        alt_iso_res = run_adaptive_isolation_forest(
            features, n_trees=alt_trees, config=cfg, input_source="ml_eval_benchmark_alt_trees"
        )

        km_decision = (
            "deferred"
            if km_metrics["false_alarms_vs_rules"] > km_metrics["true_positives_vs_rules"]
            else "exploratory_only"
        )
        iso_decision = (
            "deferred"
            if iso_metrics["false_alarms_vs_rules"] > iso_metrics["true_positives_vs_rules"]
            else "exploratory_only"
        )

        selected_k_label = f"k={km_res['selected_k']}" if km_res["selected_k"] is not None else "skipped"
        report = {
            "status": "evaluated",
            "valid_pixels": valid_count,
            "invalid_or_masked_pixels": total_grid_pixels - valid_count,
            "feature_names": feature_names,
            "rule_baseline": {
                "name": "Phase 5 transparent rules",
                "decision": "adopted",
                "flagged_pixels": int(np.sum(rule_flagged)),
                "reason": (
                    "Deterministic, threshold-grounded and preserves non-overlapping clipped field totals "
                    "without false-alarm inflation on uniform plots."
                ),
            },
            "candidates": [
                {
                    "name": f"K-Means (auto {selected_k_label})",
                    "decision": km_decision,
                    "runtime_ms": km_ms,
                    "peak_memory_kb": km_kb,
                    "selected_k": km_res["selected_k"],
                    "is_uniform": km_res["is_uniform"],
                    "silhouette_score": km_res["silhouette_score"],
                    "davies_bouldin_index": km_res["davies_bouldin_index"],
                    "candidate_k_evaluations": km_res["candidate_evaluations"],
                    "cluster_profiles": km_res["cluster_profiles"],
                    "fixed_k4_comparison": fixed_km_metrics,
                    **km_metrics,
                    "reason": (
                        "Uniform field detected (k=1); avoided false-alarm partitioning while Phase 5 rules remain authoritative."
                        if km_res["is_uniform"]
                        else (
                            f"Selected {selected_k_label} via Silhouette/Davies-Bouldin; excess false alarms vs rules so deferred."
                            if km_decision == "deferred"
                            else f"Selected {selected_k_label} via Silhouette/Davies-Bouldin; tracks spatial groupings for exploration while rules remain authoritative."
                        )
                    ),
                },
                {
                    "name": f"Isolation Forest ({cfg.iforest_n_trees} trees, adaptive threshold)",
                    "decision": iso_decision,
                    "runtime_ms": iso_ms,
                    "peak_memory_kb": iso_kb,
                    "mean_anomaly_score": round(float(np.nanmean(iso_scores)), 4),
                    "score_stats": iso_res["score_stats"],
                    "adaptive_threshold": iso_res["threshold"],
                    "estimated_contamination": iso_res["estimated_contamination"],
                    "fixed_10pct_comparison": fixed_iso_metrics,
                    "config_evaluations": [
                        {
                            "n_trees": cfg.iforest_n_trees,
                            "threshold": iso_res["threshold"],
                            "estimated_contamination": iso_res["estimated_contamination"],
                            "anomaly_count": iso_res["anomaly_count"],
                        },
                        {
                            "n_trees": alt_trees,
                            "threshold": alt_iso_res["threshold"],
                            "estimated_contamination": alt_iso_res["estimated_contamination"],
                            "anomaly_count": alt_iso_res["anomaly_count"],
                        },
                    ],
                    **iso_metrics,
                    "reason": (
                        "Adaptive anomaly threshold produced excess false alarms relative to rules; deferred in favour of rules."
                        if iso_decision == "deferred"
                        else "Uses adaptive score-tail thresholding (no forced 10% quota) to spot spectral outliers; rules remain authoritative."
                    ),
                },
            ],
            "xgboost_gate": xgboost_gate,
            "historical_observations": historical_obs,
            "summary": (
                f"Evaluated on {valid_count} pixels across {len(feature_names)} feature(s) "
                f"({int(np.sum(rule_flagged))} rule-flagged). "
                "Phase 5 rules retained; unsupervised models remain exploratory/deferred and XGBoost is deferred until field labels accumulate."
            ),
        }

    conn.execute(
        "INSERT INTO ai_evaluations (analysis_id, kind, results) VALUES (%s, 'ml_comparison', %s)",
        (analysis_id, Jsonb(report)),
    )
    return report
