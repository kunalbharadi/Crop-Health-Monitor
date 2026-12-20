"""Phase 3: Farmer-friendly dashboard summary, inspection report, and secondary technical details."""
from __future__ import annotations

from typing import Any
from uuid import UUID

from app.farm_zones import (
    PRIORITY_HIGH,
    PRIORITY_INSUFFICIENT,
    PRIORITY_MEDIUM,
)
from app.geospatial import ALGORITHM_VERSION
from app.zones import build_zones_for_analysis

TECHNICAL_TERM_GLOSSARY: dict[str, dict[str, str]] = {
    "ndvi": {
        "term": "NDVI",
        "plain_explanation": "How green and actively growing the vegetation appears.",
    },
    "ndre": {
        "term": "NDRE",
        "plain_explanation": "Additional information about plant greenness and chlorophyll.",
    },
    "kmeans": {
        "term": "K-Means",
        "plain_explanation": "Groups areas that have similar crop conditions.",
    },
    "isolation_forest": {
        "term": "Isolation Forest",
        "plain_explanation": "Finds unusual patterns in crop data.",
    },
    "anomaly_score": {
        "term": "Anomaly score",
        "plain_explanation": "Indicates how unusual an observation is.",
    },
    "pca": {
        "term": "PCA",
        "plain_explanation": "Simplifies complex satellite measurements for analysis.",
    },
    "vegetation_decline": {
        "term": "Vegetation decline",
        "plain_explanation": "Plants appear less active or different from their previous condition.",
    },
}


def _plain_change_sentence(delta: float | None, ndvi_mean: float | None) -> str:
    if delta is not None:
        if delta <= -0.15:
            return "Vegetation activity has dropped noticeably compared with previous observations."
        if delta <= -0.05:
            return "Vegetation activity has decreased compared with previous observations."
        if delta >= 0.05:
            return "Vegetation activity has increased compared with previous observations."
        return "Vegetation activity stayed close to previous observations."
    if ndvi_mean is not None:
        if ndvi_mean < 0.28:
            return "Current plant greenness is low for this observation (no earlier baseline yet)."
        return "Only one satellite observation is available so far, so historical change cannot be measured yet."
    return "Clear satellite pixels were not available to measure vegetation activity."


def _load_analysis_with_farm(conn, analysis_id: UUID) -> dict[str, Any] | None:
    return conn.execute(
        """
        SELECT a.*, f.name AS farm_name,
               (SELECT s.crop FROM seasons s WHERE s.id = a.season_id) AS crop,
               (SELECT s.sowing_date FROM seasons s WHERE s.id = a.season_id) AS sowing_date,
               (SELECT o.acquired_at FROM analysis_observations ao
                JOIN observations o ON o.id = ao.observation_id
                WHERE ao.analysis_id = a.id AND o.product = 'sentinel-2-l2a'
                ORDER BY o.acquired_at DESC LIMIT 1) AS s2_observed_at,
               (SELECT o.scene_id FROM analysis_observations ao
                JOIN observations o ON o.id = ao.observation_id
                WHERE ao.analysis_id = a.id AND o.product = 'sentinel-2-l2a'
                ORDER BY o.acquired_at DESC LIMIT 1) AS s2_scene_id
        FROM analyses a
        JOIN farms f ON f.id = a.farm_id
        WHERE a.id = %s
        """,
        (analysis_id,),
    ).fetchone()


def build_farmer_dashboard_report(conn, analysis_id: UUID) -> dict[str, Any]:
    """Assemble farmer-friendly condition summary, 8-point inspection report, and secondary technical details."""
    row = _load_analysis_with_farm(conn, analysis_id)
    if not row:
        raise ValueError("Analysis not found.")

    comp = row.get("comparison_summary") or {}
    if (
        row["state"] in {"ready", "partial"}
        and comp.get("geographical_zone_analysis") is None
        and row.get("inspection_data_path")
    ):
        comp = build_zones_for_analysis(
            conn,
            analysis_id,
            baseline_analysis_id=row.get("baseline_analysis_id"),
        )
        row = _load_analysis_with_farm(conn, analysis_id) or row
        comp = row.get("comparison_summary") or comp

    geo = comp.get("geographical_zone_analysis") or {}
    dyn = comp.get("dynamic_baseline") or {}
    geo_zones: list[dict[str, Any]] = geo.get("zones") or []
    top_zone = geo.get("highest_priority_zone")

    scored_zones = [z for z in geo_zones if z.get("priority_score") is not None]
    attention_zones = [
        z for z in scored_zones if z.get("priority_level") in (PRIORITY_HIGH, PRIORITY_MEDIUM)
    ]
    high_count = sum(1 for z in scored_zones if z.get("priority_level") == PRIORITY_HIGH)
    med_count = sum(1 for z in scored_zones if z.get("priority_level") == PRIORITY_MEDIUM)
    insuff_count = sum(1 for z in geo_zones if z.get("priority_level") == PRIORITY_INSUFFICIENT)

    latest_date = (
        comp.get("latest_date")
        or (row["s2_observed_at"].isoformat() if row.get("s2_observed_at") else None)
    )
    baseline_date = comp.get("baseline_date")
    coverage_pct = round(float(row.get("coverage_fraction") or 0.0) * 100)

    if row["state"] not in {"ready", "partial"} or not scored_zones:
        overall_status = "insufficient_data"
        overall_label = "Insufficient clear data"
        overall_summary = (
            (row.get("summary") or {}).get("advisory")
            or "Not enough clear satellite pixels were available for this farm yet."
        )
    elif high_count > 0:
        overall_status = "needs_attention"
        overall_label = "Needs attention"
        overall_summary = (
            f"Your farm has {len(attention_zones)} area(s) that need attention "
            f"({high_count} high priority, {med_count} medium priority)."
        )
    elif med_count > 0:
        overall_status = "watch_closely"
        overall_label = "Check soon"
        overall_summary = (
            f"Your farm has {med_count} area(s) showing moderate changes to check on your next walk."
        )
    else:
        overall_status = "healthy_steady"
        overall_label = "Generally steady"
        overall_summary = (
            f"All {len(scored_zones)} analyzed area(s) in {row['farm_name']} currently look steady "
            "with no urgent patches flagged."
        )

    top_scored_full = scored_zones[0] if scored_zones else None
    top_meas = (top_scored_full or {}).get("measurements") or {}
    recent_changes = _plain_change_sentence(
        top_meas.get("delta_ndvi_mean"),
        top_meas.get("ndvi_mean") if top_meas else row.get("ndvi_median"),
    )

    hist_count = int(dyn.get("historical_observations_count") or 0)
    hist_med = dyn.get("historical_ndvi_median")
    curr_med = row.get("ndvi_median")
    if baseline_date and curr_med is not None and hist_med is not None:
        diff = round(float(curr_med) - float(hist_med), 2)
        direction = "lower than" if diff < -0.03 else ("higher than" if diff > 0.03 else "similar to")
        historical_comparison = (
            f"Overall greenness on {latest_date[:10] if latest_date else 'latest pass'} is {direction} "
            f"the prior {hist_count} observation(s) (baseline comparison date {baseline_date[:10]})."
        )
    elif baseline_date:
        historical_comparison = (
            f"Compared latest pass ({latest_date[:10] if latest_date else '—'}) against "
            f"previous observation ({baseline_date[:10]})."
        )
    else:
        historical_comparison = (
            "No earlier compatible satellite observation is available yet to measure change over time."
        )

    actions: list[str] = []
    if top_zone and attention_zones:
        actions.append(
            f"Start by inspecting {top_zone['zone_name']} ({top_zone['position']}): "
            f"{top_zone['recommended_inspection']}"
        )
    elif top_zone:
        actions.append(
            f"Continue routine checks starting around {top_zone['zone_name']} ({top_zone['position']}): "
            f"{top_zone['recommended_inspection']}"
        )
    else:
        actions.append("Wait for a clearer satellite pass and check any uneven crop patches during routine walks.")

    if insuff_count > 0:
        actions.append(
            f"{insuff_count} zone(s) had clouds or too few clear pixels and were marked Insufficient Data rather than assumed healthy."
        )

    weather = dyn.get("weather") or {}
    if weather.get("available") and weather.get("dry_spell"):
        actions.append(
            "Recent weather shows low rainfall and warm evaporation; check soil moisture and irrigation availability first."
        )
    elif weather.get("available") and weather.get("heat_stress"):
        actions.append("Recent peak temperatures were high; check plants for midday wilting.")

    actions.append(
        "If you spot unusual leaf spots or pests during your walk, upload a leaf photo in Disease Detection separately."
    )

    ml_row = conn.execute(
        """
        SELECT results
        FROM ai_evaluations
        WHERE analysis_id = %s AND kind = 'ml_comparison'
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (analysis_id,),
    ).fetchone()
    ml_eval = (ml_row or {}).get("results")

    layer_rows = conn.execute(
        "SELECT layer_key, label, native_resolution_m, stats FROM analysis_layers WHERE analysis_id = %s ORDER BY layer_key",
        (analysis_id,),
    ).fetchall()

    limitations: list[str] = []
    if not baseline_date:
        limitations.append("Single-date observation: change over time requires at least two clear satellite dates.")
    if coverage_pct < 65:
        limitations.append(f"Partial cloud-free coverage ({coverage_pct}% clear pixels).")
    if insuff_count > 0:
        limitations.append(f"{insuff_count} zone(s) lacked enough clear pixels for scoring.")
    if not weather.get("available"):
        limitations.append("Recent local weather observations are not cached for this farm yet.")
    for rsn in comp.get("reasons") or []:
        if rsn not in limitations:
            limitations.append(rsn)

    next_monitoring_step = (
        "Re-check after the next clear Sentinel-2 pass (typically 5 days) and log what you observed during your field walk."
        if baseline_date
        else "Run another analysis after the next clear satellite pass (in ~5–10 days) to unlock historical change comparison."
    )

    supporting_measurements: list[str] = []
    if top_scored_full:
        if top_meas.get("ndvi_mean") is not None:
            supporting_measurements.append(
                f"Greenness (NDVI) in {top_scored_full['zone_name']}: {top_meas['ndvi_mean']:.2f}"
            )
        if top_meas.get("delta_ndvi_mean") is not None:
            supporting_measurements.append(
                f"Change since baseline (ΔNDVI): {top_meas['delta_ndvi_mean']:+.2f}"
            )
        if top_meas.get("ndmi_mean") is not None:
            supporting_measurements.append(
                f"Canopy moisture indicator (NDMI): {top_meas['ndmi_mean']:.2f}"
            )
        if top_meas.get("ndre_mean") is not None:
            supporting_measurements.append(
                f"Chlorophyll / red-edge indicator (NDRE): {top_meas['ndre_mean']:.2f}"
            )
        if top_meas.get("anomaly_pixel_pct") is not None:
            supporting_measurements.append(
                f"Unusual pattern pixels: {top_meas['anomaly_pixel_pct']:.1f}%"
            )
    if weather.get("available") and weather.get("note"):
        supporting_measurements.append(f"Weather context: {weather['note']}")

    inspection_report = {
        "farm_condition_summary": overall_summary,
        "areas_requiring_attention_count": len(attention_zones),
        "highest_priority_zone": (
            f"{top_zone['zone_name']} ({top_zone['position']}, {top_zone['priority_level']})"
            if top_zone
            else "None identified (insufficient clear pixels)"
        ),
        "reason_for_prioritization": (
            " ".join(top_zone.get("why_flagged") or [])
            if top_zone
            else "Clear satellite pixels were insufficient to rank zones."
        ),
        "suggested_physical_checks": (
            top_zone["recommended_inspection"]
            if top_zone
            else "Wait for a clearer pass and perform routine field checks."
        ),
        "supporting_measurements": supporting_measurements,
        "data_limitations": limitations,
        "next_monitoring_step": next_monitoring_step,
    }

    ml_ctx = geo.get("ml_context") or {}
    technical_details = {
        "algorithm_version": row.get("algorithm_version") or ALGORITHM_VERSION,
        "satellite_scene_id": row.get("s2_scene_id"),
        "latest_observation_date": latest_date[:10] if latest_date else None,
        "baseline_observation_date": baseline_date[:10] if baseline_date else None,
        "coverage_pct": coverage_pct,
        "valid_area_m2": round(float(row.get("valid_area_m2") or 0.0), 2),
        "unknown_area_m2": round(float(row.get("unknown_area_m2") or 0.0), 2),
        "field_area_m2": round(float(row.get("field_area_m2") or 0.0), 2),
        "ndvi_stats": {
            "min": row.get("ndvi_min"),
            "max": row.get("ndvi_max"),
            "mean": row.get("ndvi_mean"),
            "median": row.get("ndvi_median"),
        },
        "extra_layers": [
            {
                "layer_key": lr["layer_key"],
                "label": lr["label"],
                "resolution_m": lr["native_resolution_m"],
                "stats": lr["stats"],
            }
            for lr in layer_rows
        ],
        "dynamic_baseline": {
            "mode": dyn.get("mode"),
            "historical_observations_count": hist_count,
            "historical_ndvi_median": hist_med,
            "moderate_decline_threshold": dyn.get("moderate_decline_threshold"),
            "severe_decline_threshold": dyn.get("severe_decline_threshold"),
            "crop": dyn.get("crop") or row.get("crop"),
            "growth_stage": dyn.get("growth_stage"),
            "calendar_season": dyn.get("calendar_season"),
        },
        "ml_summary": {
            "kmeans": ml_ctx.get("kmeans"),
            "isolation_forest": ml_ctx.get("isolation_forest"),
            "ml_comparison": ml_eval,
            "pca_note": "PCA runs only on local hyperspectral GeoTIFF uploads in the Profile Research Lab.",
        },
        "zone_table": [
            {
                "zone_name": z["zone_name"],
                "position": z["position"],
                "priority_rank": z.get("priority_rank"),
                "priority_level": z["priority_level"],
                "priority_score": z.get("priority_score"),
                "confidence": z.get("confidence"),
                "coverage_pct": round(float(z.get("coverage_fraction") or 0.0) * 100),
                "measurements": z.get("measurements") or {},
                "available_measurements": z.get("available_measurements") or [],
            }
            for z in geo_zones
        ],
        "methodology": (
            "Zones clip the saved farm outline to a resolution-aware grid, compute available Sentinel-2 optical indices "
            "(NDVI, NDRE, EVI, NDMI, SAVI), K-Means groupings, and adaptive Isolation Forest anomaly scores, and combine "
            "available normalized evidence into an inspection priority score (never a disease diagnosis)."
        ),
    }

    return {
        "analysis_id": str(analysis_id),
        "farm_id": str(row["farm_id"]),
        "farm_name": row["farm_name"],
        "crop": row.get("crop"),
        "overall_condition": {
            "status": overall_status,
            "label": overall_label,
            "summary": overall_summary,
            "confidence": (
                (top_scored_full or {}).get("confidence") or "moderate"
                if scored_zones and row["state"] in {"ready", "partial"}
                else "insufficient"
            ),
        },
        "areas_needing_attention": len(attention_zones),
        "total_zones_analyzed": len(scored_zones),
        "insufficient_zones": insuff_count,
        "highest_priority_zone": top_zone,
        "zones_requiring_inspection": attention_zones,
        "recent_changes": recent_changes,
        "historical_comparison": historical_comparison,
        "recommended_next_actions": actions,
        "inspection_report": inspection_report,
        "term_explanations": list(TECHNICAL_TERM_GLOSSARY.values()),
        "technical_details": technical_details,
    }
