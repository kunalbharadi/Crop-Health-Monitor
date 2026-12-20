"""Centralized configuration for Phase 2 dynamic baselines, alerts, and geographical zone ranking."""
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
class ZoneAnalysisConfig:
    """Configurable thresholds and priority weights for geographical farm-zone analysis."""

    # Rule & comparison bounds
    min_coverage_fraction: float = 0.50
    low_confidence_coverage_fraction: float = 0.65
    min_comparison_gap_days: int = 3
    max_observation_age_days: int = 45
    max_source_conflict_days: int = 14
    max_freshness_days: int = 21

    # Dynamic NDVI baseline thresholds
    baseline_history_limit: int = 8
    min_history_for_dynamic: int = 2
    default_watch_decline: float = -0.05
    default_moderate_decline: float = -0.10
    default_severe_decline: float = -0.18
    low_ndvi_threshold: float = 0.28

    # Geographical grid partitioning
    min_pixels_per_zone: int = 9
    min_zone_side_m: float = 30.0
    max_grid_dim: int = 4

    # Explainable Zone Priority Score weights (re-normalized over available inputs)
    weight_vegetation: float = 0.30
    weight_decline: float = 0.35
    weight_anomaly: float = 0.20
    weight_environmental: float = 0.15

    # Priority classification cutoffs (0-100 scale)
    high_priority_score: float = 60.0
    medium_priority_score: float = 35.0
    comparable_tie_margin: float = 5.0

    @classmethod
    def from_env(cls) -> ZoneAnalysisConfig:
        """Load zone and alert thresholds with optional CHM_ZONE_* environment overrides."""
        return cls(
            min_coverage_fraction=_env_float("CHM_ZONE_MIN_COVERAGE", 0.50, minimum=0.10, maximum=0.95),
            low_confidence_coverage_fraction=_env_float("CHM_ZONE_LOW_CONF_COVERAGE", 0.65, minimum=0.20, maximum=0.99),
            min_comparison_gap_days=_env_int("CHM_ZONE_MIN_GAP_DAYS", 3, minimum=1, maximum=30),
            max_observation_age_days=_env_int("CHM_ZONE_MAX_OBS_AGE_DAYS", 45, minimum=7, maximum=180),
            max_source_conflict_days=_env_int("CHM_ZONE_MAX_CONFLICT_DAYS", 14, minimum=1, maximum=60),
            max_freshness_days=_env_int("CHM_ZONE_MAX_FRESHNESS_DAYS", 21, minimum=3, maximum=90),
            default_moderate_decline=_env_float("CHM_ZONE_DECLINE_THRESHOLD", -0.10, minimum=-0.50, maximum=-0.02),
            default_severe_decline=_env_float("CHM_ZONE_SEVERE_THRESHOLD", -0.18, minimum=-0.60, maximum=-0.05),
            min_pixels_per_zone=_env_int("CHM_ZONE_MIN_PIXELS", 9, minimum=4, maximum=100),
            max_grid_dim=_env_int("CHM_ZONE_MAX_GRID_DIM", 4, minimum=2, maximum=6),
            high_priority_score=_env_float("CHM_ZONE_HIGH_SCORE", 60.0, minimum=40.0, maximum=90.0),
            medium_priority_score=_env_float("CHM_ZONE_MED_SCORE", 35.0, minimum=15.0, maximum=70.0),
        )
