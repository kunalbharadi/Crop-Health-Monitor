"""Phase 2: Dynamic NDVI baselines, stress separation, and real geographical farm-zone prioritization."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any
from uuid import UUID

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import Polygon, box, mapping, shape

from app.geospatial import STATUS_VALID
from app.ml_config import MLConfig
from app.ml_eval import EXTRA_FEATURE_LAYERS, run_adaptive_isolation_forest, select_optimal_kmeans
from app.zone_config import ZoneAnalysisConfig

PRIORITY_HIGH = "HIGH PRIORITY"
PRIORITY_MEDIUM = "MEDIUM PRIORITY"
PRIORITY_LOW = "LOW PRIORITY"
PRIORITY_INSUFFICIENT = "INSUFFICIENT DATA"

_CARDINAL_ROWS_3 = ("North", "Central", "South")
_CARDINAL_COLS_3 = ("West", "Central", "East")


def _utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0) + 1)))
    return (32600 if lat >= 0 else 32700) + zone


def _cardinal_position(cx: float, cy: float, minx: float, miny: float, maxx: float, maxy: float) -> str:
    dx = max(maxx - minx, 1e-9)
    dy = max(maxy - miny, 1e-9)
    fx = (cx - minx) / dx
    fy = (maxy - cy) / dy  # 0 = north, 1 = south
    col = _CARDINAL_COLS_3[0 if fx < 0.36 else (2 if fx > 0.64 else 1)]
    row = _CARDINAL_ROWS_3[0 if fy < 0.36 else (2 if fy > 0.64 else 1)]
    if row == "Central" and col == "Central":
        return "Center"
    if row == "Central":
        return col
    if col == "Central":
        return row
    return f"{row}-{col}"


def _growth_stage_from_sowing(sowing_date, obs_date) -> tuple[str, int | None]:
    if sowing_date is None or obs_date is None:
        return "unknown", None
    ref = obs_date.date() if isinstance(obs_date, datetime) else obs_date
    das = (ref - sowing_date).days
    if das < 0:
        return "pre_sowing", das
    if das <= 25:
        return "establishment", das
    if das <= 60:
        return "vegetative", das
    if das <= 105:
        return "flowering_reproductive", das
    return "maturation_late", das


def _calendar_season(obs_date) -> str:
    if obs_date is None:
        return "unknown"
    month = obs_date.month
    if 6 <= month <= 10:
        return "kharif"
    if month >= 11 or month <= 2:
        return "rabi"
    return "zaid"


def extract_weather_context(conn, farm_id: UUID) -> dict[str, Any]:
    """Read latest cached weather snapshot for the farm without making external calls or failing offline."""
    row = conn.execute(
        """
        SELECT fetched_at, daily, status
        FROM weather_snapshots
        WHERE farm_id = %s AND status = 'available'
        ORDER BY fetched_at DESC
        LIMIT 1
        """,
        (farm_id,),
    ).fetchone()
    if not row or not row.get("daily"):
        return {
            "available": False,
            "precip_7d_mm": None,
            "et0_mean_mm": None,
            "temp_max_c": None,
            "dry_spell": False,
            "heat_stress": False,
            "note": "No cached weather observations available yet.",
        }

    obs_days = [d for d in row["daily"] if d.get("kind") == "observation"][-7:]
    if not obs_days:
        obs_days = list(row["daily"])[:7]

    precips = [float(d["precip_mm"]) for d in obs_days if d.get("precip_mm") is not None]
    et0s = [float(d["et0_mm"]) for d in obs_days if d.get("et0_mm") is not None]
    tmaxs = [float(d["temp_max_c"]) for d in obs_days if d.get("temp_max_c") is not None]

    precip_7d = round(sum(precips), 1) if precips else None
    et0_mean = round(sum(et0s) / len(et0s), 2) if et0s else None
    temp_max = round(max(tmaxs), 1) if tmaxs else None
    dry_spell = bool(precip_7d is not None and et0_mean is not None and precip_7d < 5.0 and et0_mean >= 4.0)
    heat_stress = bool(temp_max is not None and temp_max >= 38.0)

    return {
        "available": True,
        "fetched_at": row["fetched_at"].isoformat() if row.get("fetched_at") else None,
        "precip_7d_mm": precip_7d,
        "et0_mean_mm": et0_mean,
        "temp_max_c": temp_max,
        "dry_spell": dry_spell,
        "heat_stress": heat_stress,
        "note": (
            f"Recent 7-day rain {precip_7d} mm, mean ET0 {et0_mean} mm/day, peak temp {temp_max} °C."
            if precip_7d is not None and et0_mean is not None and temp_max is not None
            else "Partial weather metrics available."
        ),
    }


def compute_dynamic_baseline_context(
    conn,
    analysis: dict[str, Any],
    *,
    cfg: ZoneAnalysisConfig | None = None,
) -> dict[str, Any]:
    """Build historical NDVI baseline and crop/season/weather context with deterministic fallbacks."""
    conf = cfg or ZoneAnalysisConfig.from_env()
    season_row = None
    if analysis.get("season_id"):
        season_row = conn.execute(
            "SELECT crop, sowing_date FROM seasons WHERE id = %s",
            (analysis["season_id"],),
        ).fetchone()

    crop = (season_row or {}).get("crop")
    sowing_date = (season_row or {}).get("sowing_date")
    obs_at = analysis.get("s2_observed_at")
    growth_stage, days_after_sowing = _growth_stage_from_sowing(sowing_date, obs_at)
    calendar_season = _calendar_season(obs_at)

    hist_rows = conn.execute(
        """
        SELECT a.id, a.ndvi_median, a.ndvi_mean, a.coverage_fraction, a.season_id,
               (SELECT o.acquired_at FROM analysis_observations ao
                JOIN observations o ON o.id = ao.observation_id
                WHERE ao.analysis_id = a.id AND o.product = 'sentinel-2-l2a'
                ORDER BY o.acquired_at DESC LIMIT 1) AS s2_observed_at
        FROM analyses a
        WHERE a.farm_id = %s
          AND a.id <> %s
          AND a.boundary_version = %s
          AND a.state IN ('ready', 'partial')
          AND a.ndvi_median IS NOT NULL
          AND (%s::uuid IS NULL OR a.season_id IS NULL OR a.season_id = %s::uuid)
        ORDER BY a.end_date DESC, a.created_at DESC
        LIMIT %s
        """,
        (
            analysis["farm_id"],
            analysis["id"],
            analysis["boundary_version"],
            analysis.get("season_id"),
            analysis.get("season_id"),
            conf.baseline_history_limit,
        ),
    ).fetchall()

    hist_medians = [float(r["ndvi_median"]) for r in hist_rows if r.get("ndvi_median") is not None]
    hist_count = len(hist_medians)

    if hist_count >= conf.min_history_for_dynamic:
        hist_med = round(float(np.median(hist_medians)), 4)
        hist_std = round(float(np.std(hist_medians)), 4)
        # Dynamic decline threshold adapts to observed field variability, clamped safely.
        dyn_mod = -min(0.16, max(abs(conf.default_moderate_decline), 1.5 * hist_std))
        dyn_sev = -min(0.25, max(abs(conf.default_severe_decline), abs(dyn_mod) + 0.08))
        dyn_watch = -min(0.08, max(abs(conf.default_watch_decline), abs(dyn_mod) * 0.5))
        mode = "dynamic_historical"
    else:
        hist_med = round(float(hist_medians[0]), 4) if hist_medians else None
        hist_std = None
        dyn_mod = conf.default_moderate_decline
        dyn_sev = conf.default_severe_decline
        dyn_watch = conf.default_watch_decline
        mode = "deterministic_fallback"

    # Slightly tighten low-NDVI sensitivity only after canopy establishment, never ignoring sharp drops.
    stage_expected_ndvi = {
        "pre_sowing": 0.18,
        "establishment": 0.25,
        "vegetative": 0.45,
        "flowering_reproductive": 0.55,
        "maturation_late": 0.35,
        "unknown": 0.40,
    }.get(growth_stage, 0.40)

    weather = extract_weather_context(conn, analysis["farm_id"])
    return {
        "mode": mode,
        "historical_observations_count": hist_count,
        "historical_ndvi_median": hist_med,
        "historical_ndvi_std": hist_std,
        "watch_threshold": round(float(dyn_watch), 4),
        "moderate_decline_threshold": round(float(dyn_mod), 4),
        "severe_decline_threshold": round(float(dyn_sev), 4),
        "crop": crop,
        "sowing_date": sowing_date.isoformat() if sowing_date else None,
        "days_after_sowing": days_after_sowing,
        "growth_stage": growth_stage,
        "stage_expected_ndvi": stage_expected_ndvi,
        "calendar_season": calendar_season,
        "weather": weather,
    }


def classify_stress_signals(
    *,
    ndvi_mean: float | None,
    delta_ndvi_mean: float | None,
    ndmi_mean: float | None,
    ndre_mean: float | None,
    anomaly_pct: float | None,
    weather: dict[str, Any],
    confirmed_inspections: int = 0,
    decline_threshold: float = -0.10,
) -> dict[str, Any]:
    """Separate vegetation, water, nutrient, and unconfirmed disease indicators transparently."""
    veg_stress = bool(
        (delta_ndvi_mean is not None and delta_ndvi_mean <= decline_threshold)
        or (ndvi_mean is not None and ndvi_mean < 0.28)
    )
    low_moisture = bool(ndmi_mean is not None and ndmi_mean < 0.0)
    dry_weather = bool(weather.get("dry_spell") or weather.get("heat_stress"))
    possible_water_stress = bool((veg_stress or low_moisture) and (low_moisture or dry_weather))

    possible_nutrient_stress = bool(
        (veg_stress or (ndre_mean is not None and ndre_mean < 0.18))
        and not possible_water_stress
        and (ndre_mean is not None or (delta_ndvi_mean is not None and delta_ndvi_mean <= decline_threshold))
    )

    possible_disease_indicators = bool(
        veg_stress
        and anomaly_pct is not None
        and anomaly_pct >= 15.0
        and not dry_weather
    )

    return {
        "vegetation_stress": veg_stress,
        "possible_water_stress": possible_water_stress,
        "possible_nutrient_stress": possible_nutrient_stress,
        "possible_disease_indicators": possible_disease_indicators,
        "disease_unconfirmed_only": True,
        "confirmed_expert_observations": confirmed_inspections,
    }


def _choose_grid_dimensions(
    farm_poly: Polygon,
    valid_pixel_count: int,
    pixel_size_m: float,
    cfg: ZoneAnalysisConfig,
) -> tuple[int, int, float, float]:
    minx, miny, maxx, maxy = farm_poly.bounds
    lon_c = (minx + maxx) * 0.5
    lat_c = (miny + maxy) * 0.5
    epsg = _utm_epsg_from_lonlat(lon_c, lat_c)
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    xs, ys = tf.transform([minx, maxx], [miny, maxy])
    width_m = max(abs(xs[1] - xs[0]), pixel_size_m)
    height_m = max(abs(ys[1] - ys[0]), pixel_size_m)

    if valid_pixel_count < max(cfg.min_pixels_per_zone * 2, 18):
        return 1, 1, width_m, height_m

    max_nx_by_size = max(1, min(cfg.max_grid_dim, int(width_m // cfg.min_zone_side_m)))
    max_ny_by_size = max(1, min(cfg.max_grid_dim, int(height_m // cfg.min_zone_side_m)))

    # Pick balanced grid keeping average valid pixels per zone >= min_pixels_per_zone.
    best = (1, 1)
    best_score = -1.0
    aspect = width_m / max(height_m, 1.0)
    for nx in range(1, max_nx_by_size + 1):
        for ny in range(1, max_ny_by_size + 1):
            if nx * ny == 1:
                continue
            avg_pix = valid_pixel_count / float(nx * ny)
            if avg_pix < cfg.min_pixels_per_zone:
                continue
            grid_aspect = nx / float(ny)
            aspect_penalty = abs(math.log(max(grid_aspect / max(aspect, 0.2), 0.1)))
            score = float(nx * ny) - 1.5 * aspect_penalty
            if score > best_score:
                best_score = score
                best = (nx, ny)
    return best[0], best[1], width_m, height_m


def _build_recommended_inspection(
    *,
    priority_level: str,
    signals: dict[str, bool | int],
    delta_ndvi_mean: float | None,
) -> str:
    if priority_level == PRIORITY_INSUFFICIENT:
        return "Wait for a clearer satellite pass before relying on this zone; inspect on foot only if nearby zones show decline."
    if priority_level == PRIORITY_LOW:
        return "Continue routine monitoring. No urgent physical inspection is required here right now."

    checks: list[str] = []
    if signals["possible_water_stress"]:
        checks.append("check soil moisture at 5–10 cm depth and inspect irrigation lines or drainage")
    if signals["possible_nutrient_stress"]:
        checks.append("check leaf color uniformity and compare plant vigor with a greener part of the field")
    if signals["possible_disease_indicators"]:
        checks.append("inspect upper and lower leaf surfaces for spots or pests (if seen, use the Disease Detection tab separately)")
    if not checks:
        if delta_ndvi_mean is not None and delta_ndvi_mean < 0:
            checks.append("check water availability, leaf condition, and weed or pest presence")
        else:
            checks.append("walk through 5–10 plants and compare crop stand height and soil moisture")
    prefix = "Visit this area first and " if priority_level == PRIORITY_HIGH else "Inspect this area soon and "
    return prefix + "; ".join(checks) + "."


def _validate_crs_and_bounds(
    farm_poly,
    bounds: list[list[float]],
    raster_crs: str | None,
) -> dict[str, Any]:
    """Verify raster bounds are valid WGS84 and overlap the saved EPSG:4326 farm boundary."""
    valid_shape = (
        isinstance(bounds, list)
        and len(bounds) == 2
        and len(bounds[0]) == 2
        and len(bounds[1]) == 2
    )
    if not valid_shape:
        return {
            "compatible": False,
            "farm_crs": "EPSG:4326",
            "raster_native_crs": raster_crs,
            "grid_bounds_crs": "unknown",
            "reason": "Raster bounds metadata is missing or malformed.",
        }

    south, west = float(bounds[0][0]), float(bounds[0][1])
    north, east = float(bounds[1][0]), float(bounds[1][1])
    wgs84_ok = (
        -90.0 <= south < north <= 90.0
        and -180.0 <= west < east <= 180.0
    )
    if not wgs84_ok:
        return {
            "compatible": False,
            "farm_crs": "EPSG:4326",
            "raster_native_crs": raster_crs,
            "grid_bounds_crs": "invalid_non_wgs84",
            "reason": "Raster bounds are outside valid WGS84 (EPSG:4326) coordinate ranges.",
        }

    raster_box = box(west, south, east, north)
    if not raster_box.intersects(farm_poly):
        return {
            "compatible": False,
            "farm_crs": "EPSG:4326",
            "raster_native_crs": raster_crs,
            "grid_bounds_crs": "EPSG:4326",
            "reason": "Raster spatial extent does not overlap the saved farm boundary.",
        }

    return {
        "compatible": True,
        "farm_crs": "EPSG:4326",
        "raster_native_crs": raster_crs,
        "grid_bounds_crs": "EPSG:4326",
        "reason": None,
    }


def build_geographical_zone_analysis(
    conn,
    *,
    analysis: dict[str, Any],
    farm_poly,
    ndvi_latest: np.ndarray,
    status_latest: np.ndarray,
    bounds: list[list[float]],
    pixel_size_m: float,
    raster_crs: str | None = None,
    ndvi_base: np.ndarray | None,
    status_base: np.ndarray | None,
    extra_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    dynamic_ctx: dict[str, Any],
    cfg: ZoneAnalysisConfig | None = None,
) -> dict[str, Any]:
    """Partition the actual farm boundary into geographical zones and rank them by explainable Priority Score."""
    conf = cfg or ZoneAnalysisConfig.from_env()
    crs_check = _validate_crs_and_bounds(farm_poly, bounds, raster_crs)
    if not crs_check["compatible"]:
        return {
            "grid_shape": {"cols": 1, "rows": 1},
            "farm_dimensions_m": {"width_m": 0.0, "height_m": 0.0},
            "pixel_size_m": pixel_size_m,
            "crs_compatibility": crs_check,
            "total_zones": 1,
            "zones_needing_attention": 0,
            "highest_priority_zone": None,
            "headline": f"Zone analysis withheld: {crs_check['reason']}",
            "ml_context": {"kmeans": {"status": "skipped"}, "isolation_forest": {"status": "skipped"}},
            "zones": [
                {
                    "zone_name": "Zone A",
                    "position": "Center",
                    "centroid": {"lat": round(farm_poly.centroid.y, 6), "lon": round(farm_poly.centroid.x, 6)},
                    "area_m2": round(float(analysis.get("field_area_m2") or 0.0), 2),
                    "geometry": mapping(farm_poly),
                    "priority_score": None,
                    "priority_level": PRIORITY_INSUFFICIENT,
                    "priority_rank": None,
                    "confidence": "insufficient",
                    "coverage_fraction": 0.0,
                    "valid_pixels": 0,
                    "total_pixels": 0,
                    "last_observation_date": analysis["s2_observed_at"].isoformat() if analysis.get("s2_observed_at") else None,
                    "measurements": {},
                    "available_measurements": [],
                    "missing_measurements": ["ndvi", "delta_ndvi", "ndre", "evi", "ndmi", "weather", "anomaly_score"],
                    "score_components": {},
                    "condition_signals": {},
                    "why_flagged": [crs_check["reason"]],
                    "recommended_inspection": _build_recommended_inspection(
                        priority_level=PRIORITY_INSUFFICIENT, signals={}, delta_ndvi_mean=None
                    ),
                    "limitations": [crs_check["reason"]],
                }
            ],
        }

    h, w = ndvi_latest.shape
    transform = from_bounds(bounds[0][1], bounds[0][0], bounds[1][1], bounds[1][0], w, h)

    valid_latest = (status_latest == STATUS_VALID) & np.isfinite(ndvi_latest)
    delta_grid: np.ndarray | None = None
    if ndvi_base is not None and status_base is not None:
        both_ok = valid_latest & (status_base == STATUS_VALID) & np.isfinite(ndvi_base)
        delta_grid = np.where(both_ok, ndvi_latest - ndvi_base, np.nan)

    # Field-wide ML signals (K-Means + Adaptive Isolation Forest) using available indices
    ml_cfg = MLConfig.from_env()
    ml_cols: list[np.ndarray] = [ndvi_latest]
    ml_names: list[str] = ["ndvi_latest"]
    ml_mask = valid_latest.copy()
    if delta_grid is not None:
        d_ok = np.isfinite(delta_grid)
        if np.sum(ml_mask & d_ok) >= max(int(ml_cfg.extra_layer_min_overlap * np.sum(ml_mask)), 16):
            ml_mask = ml_mask & d_ok
            ml_cols.append(delta_grid)
            ml_names.append("delta_ndvi")
    for lkey in EXTRA_FEATURE_LAYERS:
        if lkey not in extra_arrays:
            continue
        l_vals, l_st = extra_arrays[lkey]
        l_ok = (l_st == STATUS_VALID) & np.isfinite(l_vals)
        if np.sum(ml_mask & l_ok) >= max(int(ml_cfg.extra_layer_min_overlap * np.sum(ml_mask)), 16):
            ml_mask = ml_mask & l_ok
            ml_cols.append(l_vals)
            ml_names.append(lkey)

    valid_pixel_count = int(np.sum(valid_latest))
    ml_valid_count = int(np.sum(ml_mask))
    km_label_grid = np.full((h, w), -1, dtype=np.int32)
    iso_score_grid = np.full((h, w), np.nan, dtype=np.float64)
    iso_anom_grid = np.zeros((h, w), dtype=bool)
    km_meta: dict[str, Any] = {"status": "skipped", "selected_k": None}
    iso_meta: dict[str, Any] = {"status": "skipped", "estimated_contamination": None}

    if ml_valid_count >= ml_cfg.kmeans_min_samples:
        feats = np.column_stack([c[ml_mask] for c in ml_cols]).astype(np.float64)
        km_res = select_optimal_kmeans(
            feats,
            feature_names=ml_names,
            config=ml_cfg,
            input_source="satellite_analysis_grid",
        )
        km_label_grid[ml_mask] = km_res["labels"]
        km_meta = {
            "status": km_res["status"],
            "selected_k": km_res["selected_k"],
            "silhouette_score": km_res["silhouette_score"],
            "features": ml_names,
            "valid_samples": km_res["valid_samples"],
            "feature_count": len(ml_names),
            "execution_time_ms": (km_res.get("diagnostics") or {}).get("execution_time_ms"),
        }
        iso_res = run_adaptive_isolation_forest(
            feats,
            config=ml_cfg,
            input_source="satellite_analysis_grid",
        )
        iso_score_grid[ml_mask] = iso_res["scores"]
        iso_anom_grid[ml_mask] = iso_res["anomalies"]
        iso_meta = {
            "status": "computed",
            "estimated_contamination": iso_res["estimated_contamination"],
            "adaptive_threshold": iso_res["threshold"],
            "anomaly_count": iso_res["anomaly_count"],
            "valid_samples": ml_valid_count,
            "feature_count": len(ml_names),
            "execution_time_ms": (iso_res.get("diagnostics") or {}).get("execution_time_ms"),
        }

    # Partition actual farm polygon into resolution-aware clipped geographical grid zones.
    nx, ny, width_m, height_m = _choose_grid_dimensions(farm_poly, valid_pixel_count, pixel_size_m, conf)
    minx, miny, maxx, maxy = farm_poly.bounds
    dx = (maxx - minx) / float(nx)
    dy = (maxy - miny) / float(ny)

    lon_c = (minx + maxx) * 0.5
    lat_c = (miny + maxy) * 0.5
    utm_epsg = _utm_epsg_from_lonlat(lon_c, lat_c)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)

    # Check farm inspections count for confirmed expert/field observations
    insp_row = conn.execute(
        "SELECT count(*) FILTER (WHERE condition_tag <> 'unknown') AS confirmed FROM inspections WHERE farm_id = %s",
        (analysis["farm_id"],),
    ).fetchone()
    confirmed_obs = int(insp_row["confirmed"] or 0) if insp_row else 0

    obs_at = analysis.get("s2_observed_at")
    freshness_days = (
        max(0, (datetime.now(timezone.utc).date() - obs_at.date()).days) if obs_at else None
    )
    weather = dynamic_ctx.get("weather") or {"available": False, "dry_spell": False, "heat_stress": False}
    expected_ndvi = float(dynamic_ctx.get("stage_expected_ndvi") or 0.40)
    mod_decline_thr = float(dynamic_ctx.get("moderate_decline_threshold") or conf.default_moderate_decline)
    sev_decline_thr = float(dynamic_ctx.get("severe_decline_threshold") or conf.default_severe_decline)

    raw_cells: list[tuple[str, Any]] = []
    zone_idx = 0
    for row_i in range(ny):  # North (top) to South (bottom)
        y1 = maxy - row_i * dy
        y0 = maxy - (row_i + 1) * dy
        for col_i in range(nx):  # West to East
            x0 = minx + col_i * dx
            x1 = minx + (col_i + 1) * dx
            clipped = box(x0, y0, x1, y1).intersection(farm_poly)
            if clipped.is_empty or clipped.area <= 0:
                continue
            raw_cells.append((f"Zone {chr(65 + zone_idx)}", clipped))
            zone_idx += 1

    # Fallback if farm polygon produced no cells
    if not raw_cells:
        raw_cells = [("Zone A", farm_poly)]

    zones_out: list[dict[str, Any]] = []
    for zone_name, z_geom in raw_cells:
        c_lon, c_lat = z_geom.centroid.x, z_geom.centroid.y
        position = _cardinal_position(c_lon, c_lat, minx, miny, maxx, maxy)
        ux, uy = to_utm.transform(*zip(*z_geom.exterior.coords)) if isinstance(z_geom, Polygon) else ([0.0], [0.0])
        # Compute geodesic/UTM area cleanly via shapely on transformed coordinates
        if isinstance(z_geom, Polygon):
            utm_area_m2 = Polygon(zip(ux, uy)).area
        else:
            utm_area_m2 = sum(
                Polygon(zip(*to_utm.transform(*zip(*g.exterior.coords)))).area
                for g in getattr(z_geom, "geoms", [])
                if isinstance(g, Polygon)
            )

        inside_mask = rasterio.features.geometry_mask(
            [mapping(z_geom)], out_shape=(h, w), transform=transform, invert=True
        )
        total_z_pix = int(np.sum(inside_mask))
        valid_z_mask = inside_mask & valid_latest
        valid_z_pix = int(np.sum(valid_z_mask))
        coverage_frac = (valid_z_pix / float(total_z_pix)) if total_z_pix > 0 else 0.0

        available_measurements: list[str] = []
        missing_measurements: list[str] = []

        if total_z_pix == 0 or valid_z_pix < 4 or coverage_frac < conf.min_coverage_fraction:
            missing_measurements.extend(["ndvi", "delta_ndvi", "ndre", "evi", "ndmi", "ndwi", "weather", "anomaly_score"])
            zones_out.append(
                {
                    "zone_name": zone_name,
                    "position": position,
                    "centroid": {"lat": round(c_lat, 6), "lon": round(c_lon, 6)},
                    "area_m2": round(float(utm_area_m2), 2),
                    "geometry": mapping(z_geom),
                    "priority_score": None,
                    "priority_level": PRIORITY_INSUFFICIENT,
                    "priority_rank": None,
                    "confidence": "insufficient",
                    "coverage_fraction": round(coverage_frac, 4),
                    "valid_pixels": valid_z_pix,
                    "total_pixels": total_z_pix,
                    "last_observation_date": obs_at.isoformat() if obs_at else None,
                    "measurements": {},
                    "available_measurements": available_measurements,
                    "missing_measurements": missing_measurements,
                    "score_components": {},
                    "condition_signals": {},
                    "why_flagged": [
                        f"Only {valid_z_pix}/{total_z_pix} clear pixels ({round(coverage_frac * 100)}% coverage), below the {round(conf.min_coverage_fraction * 100)}% reliability minimum."
                    ],
                    "recommended_inspection": _build_recommended_inspection(
                        priority_level=PRIORITY_INSUFFICIENT, signals={}, delta_ndvi_mean=None
                    ),
                    "limitations": ["Clouds, shadows, or masked pixels prevented reliable measurements in this zone."],
                }
            )
            continue

        ndvi_vals = ndvi_latest[valid_z_mask]
        ndvi_mean = round(float(np.mean(ndvi_vals)), 4)
        ndvi_med = round(float(np.median(ndvi_vals)), 4)
        ndvi_min = round(float(np.min(ndvi_vals)), 4)
        available_measurements.append("ndvi")

        measurements: dict[str, Any] = {
            "ndvi_mean": ndvi_mean,
            "ndvi_median": ndvi_med,
            "ndvi_min": ndvi_min,
        }

        delta_mean: float | None = None
        if delta_grid is not None:
            d_mask = inside_mask & np.isfinite(delta_grid)
            if int(np.sum(d_mask)) >= 4:
                delta_mean = round(float(np.mean(delta_grid[d_mask])), 4)
                measurements["delta_ndvi_mean"] = delta_mean
                available_measurements.append("delta_ndvi")
            else:
                missing_measurements.append("delta_ndvi")
        else:
            missing_measurements.append("delta_ndvi")

        for lkey in ("ndre", "evi", "ndmi", "savi", "ndwi", "radar_vh_vv", "radar_change"):
            if lkey in extra_arrays:
                l_vals, l_st = extra_arrays[lkey]
                lm = inside_mask & (l_st == STATUS_VALID) & np.isfinite(l_vals)
                if int(np.sum(lm)) >= 4:
                    measurements[f"{lkey}_mean"] = round(float(np.mean(l_vals[lm])), 4)
                    available_measurements.append(lkey)
                else:
                    missing_measurements.append(lkey)
            else:
                if lkey in ("ndre", "evi", "ndmi", "savi", "ndwi"):
                    missing_measurements.append(lkey)

        if weather.get("available"):
            measurements["weather"] = {
                "precip_7d_mm": weather.get("precip_7d_mm"),
                "et0_mean_mm": weather.get("et0_mean_mm"),
                "temp_max_c": weather.get("temp_max_c"),
                "dry_spell": weather.get("dry_spell"),
                "heat_stress": weather.get("heat_stress"),
            }
            available_measurements.append("weather")
        else:
            missing_measurements.append("weather")

        iso_z = iso_score_grid[inside_mask & np.isfinite(iso_score_grid)]
        anom_mean: float | None = None
        anom_pct: float | None = None
        if iso_z.size >= 4:
            anom_mean = round(float(np.mean(iso_z)), 4)
            anom_pct = round(100.0 * float(np.mean(iso_anom_grid[inside_mask & np.isfinite(iso_score_grid)])), 2)
            measurements["anomaly_score_mean"] = anom_mean
            measurements["anomaly_score_max"] = round(float(np.max(iso_z)), 4)
            measurements["anomaly_pixel_pct"] = anom_pct
            available_measurements.append("anomaly_score")
        else:
            missing_measurements.append("anomaly_score")

        km_z = km_label_grid[inside_mask & (km_label_grid >= 0)]
        if km_z.size > 0:
            uniq, cnts = np.unique(km_z, return_counts=True)
            measurements["kmeans_clusters"] = {f"cluster_{int(u) + 1}": int(c) for u, c in zip(uniq, cnts)}
            measurements["kmeans_dominant_cluster"] = f"cluster_{int(uniq[int(np.argmax(cnts))]) + 1}"

        # Explainable Priority Score (re-normalized only across available inputs)
        comp_scores: dict[str, float] = {}
        comp_weights: dict[str, float] = {}

        # 1) Current vegetation condition relative to stage expectation
        veg_gap = max(0.0, (expected_ndvi + 0.12) - ndvi_mean)
        comp_scores["vegetation"] = min(1.0, veg_gap / 0.40)
        comp_weights["vegetation"] = conf.weight_vegetation

        # 2) Historical decline (only if delta_ndvi exists)
        if delta_mean is not None:
            comp_scores["decline"] = min(1.0, max(0.0, -delta_mean) / 0.25)
            comp_weights["decline"] = conf.weight_decline

        # 3) Anomaly evidence (if computed)
        if anom_mean is not None and anom_pct is not None:
            s_anom = 0.6 * min(1.0, max(0.0, (anom_mean - 0.45) / 0.25)) + 0.4 * min(1.0, anom_pct / 25.0)
            comp_scores["anomaly"] = s_anom
            comp_weights["anomaly"] = conf.weight_anomaly

        # 4) Environmental / moisture evidence (if NDMI or weather exists)
        ndmi_val = measurements.get("ndmi_mean")
        if ndmi_val is not None or weather.get("available"):
            env_parts = []
            if ndmi_val is not None:
                env_parts.append(min(1.0, max(0.0, (0.12 - float(ndmi_val)) / 0.30)))
            if weather.get("available"):
                env_parts.append(0.75 if weather.get("dry_spell") else (0.50 if weather.get("heat_stress") else 0.10))
            comp_scores["environmental"] = float(sum(env_parts) / len(env_parts))
            comp_weights["environmental"] = conf.weight_environmental

        total_w = sum(comp_weights.values()) or 1.0
        base_stress_score = 100.0 * sum(comp_scores[k] * comp_weights[k] for k in comp_scores) / total_w

        # Factor data freshness and data quality transparently without inflating zero-stress zones.
        if freshness_days is None:
            freshness_factor = 0.50
        elif freshness_days <= 7:
            freshness_factor = 1.0
        elif freshness_days >= conf.max_freshness_days:
            freshness_factor = 0.25
        else:
            freshness_factor = 1.0 - 0.75 * ((freshness_days - 7.0) / max(conf.max_freshness_days - 7.0, 1.0))

        quality_factor = max(0.0, min(1.0, coverage_frac))
        comp_scores["data_freshness"] = round(freshness_factor, 4)
        comp_scores["data_quality"] = round(quality_factor, 4)

        reliability_multiplier = 0.85 + 0.075 * freshness_factor + 0.075 * quality_factor
        priority_score = round(base_stress_score * reliability_multiplier, 1)

        # Classification & confidence
        if priority_score >= conf.high_priority_score or (delta_mean is not None and delta_mean <= sev_decline_thr):
            priority_level = PRIORITY_HIGH
        elif priority_score >= conf.medium_priority_score or (delta_mean is not None and delta_mean <= mod_decline_thr):
            priority_level = PRIORITY_MEDIUM
        else:
            priority_level = PRIORITY_LOW

        limitations: list[str] = []
        if delta_mean is None:
            limitations.append("Single-date observation: historical vegetation change is not yet available.")
        if not weather.get("available"):
            limitations.append("Recent weather observations are not cached for this farm yet.")
        if coverage_frac < conf.low_confidence_coverage_fraction:
            limitations.append(f"Partial cloud-free coverage ({round(coverage_frac * 100)}%).")
        if freshness_days is not None and freshness_days > conf.max_freshness_days:
            limitations.append(f"Latest observation is {freshness_days} days old.")

        if delta_mean is not None and coverage_frac >= conf.low_confidence_coverage_fraction and (
            freshness_days is None or freshness_days <= conf.max_freshness_days
        ):
            confidence = "high"
        elif delta_mean is not None or coverage_frac >= conf.low_confidence_coverage_fraction:
            confidence = "moderate"
        else:
            confidence = "reduced"

        # Downgrade HIGH PRIORITY to MEDIUM if single-date & low coverage so we don't overclaim
        if priority_level == PRIORITY_HIGH and delta_mean is None and coverage_frac < conf.low_confidence_coverage_fraction:
            priority_level = PRIORITY_MEDIUM
            limitations.append("Priority capped at MEDIUM due to missing baseline and partial coverage.")

        signals = classify_stress_signals(
            ndvi_mean=ndvi_mean,
            delta_ndvi_mean=delta_mean,
            ndmi_mean=ndmi_val,
            ndre_mean=measurements.get("ndre_mean"),
            anomaly_pct=anom_pct,
            weather=weather,
            confirmed_inspections=confirmed_obs,
            decline_threshold=mod_decline_thr,
        )

        reasons: list[str] = []
        if delta_mean is not None and delta_mean <= mod_decline_thr:
            reasons.append(f"Vegetation activity dropped by {delta_mean:+.2f} compared with earlier observations.")
        elif delta_mean is not None and delta_mean < 0:
            reasons.append(f"Slight vegetation dip ({delta_mean:+.2f}) compared with earlier observations.")
        if ndvi_mean < conf.low_ndvi_threshold:
            reasons.append(f"Current vegetation greenness is low (mean NDVI {ndvi_mean:.2f}).")
        if anom_pct is not None and anom_pct >= 10.0:
            reasons.append(f"Unusual spectral patterns detected across {anom_pct:.1f}% of pixels in this area.")
        if signals["possible_water_stress"]:
            reasons.append("Moisture indicators or recent dry weather suggest possible water stress.")
        if signals["possible_nutrient_stress"]:
            reasons.append("Lower chlorophyll/greenness without dry-weather signals suggests checking crop nutrition.")
        if not reasons:
            reasons.append(f"Vegetation readings appear steady (mean NDVI {ndvi_mean:.2f}).")

        zones_out.append(
            {
                "zone_name": zone_name,
                "position": position,
                "centroid": {"lat": round(c_lat, 6), "lon": round(c_lon, 6)},
                "area_m2": round(float(utm_area_m2), 2),
                "geometry": mapping(z_geom),
                "priority_score": priority_score,
                "priority_level": priority_level,
                "priority_rank": None,
                "confidence": confidence,
                "coverage_fraction": round(coverage_frac, 4),
                "valid_pixels": valid_z_pix,
                "total_pixels": total_z_pix,
                "last_observation_date": obs_at.isoformat() if obs_at else None,
                "measurements": measurements,
                "available_measurements": available_measurements,
                "missing_measurements": missing_measurements,
                "score_components": {k: round(v * 100.0, 1) for k, v in comp_scores.items()},
                "condition_signals": signals,
                "why_flagged": reasons,
                "recommended_inspection": _build_recommended_inspection(
                    priority_level=priority_level, signals=signals, delta_ndvi_mean=delta_mean
                ),
                "limitations": limitations,
            }
        )

    # Rank scored zones descending by priority_score, then lower delta/ndvi, then area.
    scored = [z for z in zones_out if z["priority_score"] is not None]
    unscored = [z for z in zones_out if z["priority_score"] is None]
    scored.sort(
        key=lambda z: (
            -(z["priority_score"] or 0.0),
            z["measurements"].get("delta_ndvi_mean") if z["measurements"].get("delta_ndvi_mean") is not None else 0.0,
            z["measurements"].get("ndvi_mean") if z["measurements"].get("ndvi_mean") is not None else 1.0,
            -z["area_m2"],
        )
    )
    for rank, z in enumerate(scored, start=1):
        z["priority_rank"] = rank

    ranked_zones = scored + unscored
    top_zone = scored[0] if scored else None
    comparable_names: list[str] = []
    if top_zone is not None:
        top_score = top_zone["priority_score"] or 0.0
        comparable_names = [
            z["zone_name"]
            for z in scored[1:]
            if abs(top_score - (z["priority_score"] or 0.0)) <= conf.comparable_tie_margin
        ]

    attention_count = sum(1 for z in scored if z["priority_level"] in (PRIORITY_HIGH, PRIORITY_MEDIUM))

    if top_zone is None:
        headline = "Not enough clear satellite pixels to rank farm zones yet."
    elif attention_count == 0:
        headline = f"All {len(scored)} analyzed zones are currently at low priority; {top_zone['zone_name']} ({top_zone['position']}) has the highest relative score ({top_zone['priority_score']}/100) for routine checking."
    elif comparable_names:
        others = ", ".join(comparable_names)
        headline = (
            f"Your farm has {attention_count} area(s) needing attention. "
            f"{top_zone['zone_name']} ({top_zone['position']}) and {others} have comparable inspection priority "
            f"(top score {top_zone['priority_score']}/100)."
        )
    else:
        headline = (
            f"Your farm has {attention_count} area(s) needing attention. "
            f"Start with {top_zone['zone_name']} ({top_zone['position']}, priority score {top_zone['priority_score']}/100) — "
            f"{top_zone['why_flagged'][0]}"
        )

    return {
        "grid_shape": {"cols": nx, "rows": ny},
        "farm_dimensions_m": {"width_m": round(width_m, 1), "height_m": round(height_m, 1)},
        "pixel_size_m": pixel_size_m,
        "crs_compatibility": crs_check,
        "total_zones": len(ranked_zones),
        "zones_needing_attention": attention_count,
        "highest_priority_zone": (
            {
                "zone_name": top_zone["zone_name"],
                "position": top_zone["position"],
                "centroid": top_zone["centroid"],
                "priority_score": top_zone["priority_score"],
                "priority_level": top_zone["priority_level"],
                "why_flagged": top_zone["why_flagged"],
                "main_detected_changes": [
                    r for r in top_zone["why_flagged"]
                ],
                "supporting_measurements": top_zone["measurements"],
                "available_measurements": top_zone["available_measurements"],
                "recommended_inspection": top_zone["recommended_inspection"],
                "last_observation_date": top_zone["last_observation_date"],
                "limitations": top_zone["limitations"],
                "comparable_zones": comparable_names,
            }
            if top_zone
            else None
        ),
        "headline": headline,
        "ml_context": {"kmeans": km_meta, "isolation_forest": iso_meta},
        "zones": ranked_zones,
    }
