"""Centralized configuration for unsupervised ML benchmarks, PCA, and supervised gates."""
from __future__ import annotations

from dataclasses import dataclass
import os


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, val))


def _env_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, val))


@dataclass(frozen=True)
class MLConfig:
    """Hyperparameters and safety bounds for Phase 1 ML evaluation and research lab."""

    # K-Means clustering
    kmeans_k_min: int = 2
    kmeans_k_max: int = 6
    kmeans_default_k: int = 4
    kmeans_max_iter: int = 30
    kmeans_min_samples: int = 16
    kmeans_uniform_std_eps: float = 1e-6
    kmeans_silhouette_max_samples: int = 1000
    kmeans_seed: int = 42

    # Isolation Forest anomaly detection
    iforest_n_trees: int = 64
    iforest_max_samples: int = 256
    iforest_default_contamination: float = 0.10
    iforest_min_contamination: float = 0.005
    iforest_max_contamination: float = 0.45
    iforest_score_floor: float = 0.58
    iforest_mad_z_threshold: float = 2.5
    iforest_seed: int = 42

    # PCA (hyperspectral research lab)
    pca_variance_threshold: float = 0.95
    pca_max_components: int = 10
    pca_min_samples: int = 3

    # XGBoost supervised readiness gate
    min_supervised_farms: int = 5
    min_supervised_inspections: int = 25
    min_supervised_seasons: int = 2

    # Feature ingestion
    extra_layer_min_overlap: float = 0.80

    @classmethod
    def from_env(cls) -> MLConfig:
        """Load ML configuration with optional CHM_ML_* environment overrides."""
        k_min = _env_int("CHM_ML_KMEANS_K_MIN", 2, minimum=2, maximum=10)
        k_max = _env_int("CHM_ML_KMEANS_K_MAX", 6, minimum=k_min, maximum=12)
        return cls(
            kmeans_k_min=k_min,
            kmeans_k_max=k_max,
            kmeans_default_k=_env_int("CHM_ML_KMEANS_DEFAULT_K", 4, minimum=k_min, maximum=k_max),
            kmeans_max_iter=_env_int("CHM_ML_KMEANS_MAX_ITER", 30, minimum=5, maximum=200),
            kmeans_min_samples=_env_int("CHM_ML_KMEANS_MIN_SAMPLES", 16, minimum=4, maximum=1000),
            kmeans_seed=_env_int("CHM_ML_SEED", 42, minimum=0, maximum=2**31 - 1),
            iforest_n_trees=_env_int("CHM_ML_IFOREST_TREES", 64, minimum=8, maximum=512),
            iforest_max_samples=_env_int("CHM_ML_IFOREST_MAX_SAMPLES", 256, minimum=16, maximum=4096),
            iforest_default_contamination=_env_float(
                "CHM_ML_IFOREST_CONTAMINATION", 0.10, minimum=0.005, maximum=0.45
            ),
            iforest_score_floor=_env_float("CHM_ML_IFOREST_SCORE_FLOOR", 0.58, minimum=0.50, maximum=0.95),
            iforest_mad_z_threshold=_env_float("CHM_ML_IFOREST_MAD_Z", 2.5, minimum=1.0, maximum=6.0),
            iforest_seed=_env_int("CHM_ML_SEED", 42, minimum=0, maximum=2**31 - 1),
            pca_variance_threshold=_env_float("CHM_ML_PCA_VARIANCE", 0.95, minimum=0.50, maximum=0.9999),
            pca_max_components=_env_int("CHM_ML_PCA_MAX_COMPONENTS", 10, minimum=1, maximum=64),
        )
