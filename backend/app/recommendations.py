"""Phase 5: Deterministic agricultural recommendation engine & follow-up monitoring.

Works completely independently of Ollama. Connects satellite geographical zones,
weather context, historical trends, farmer/expert field observations, and optional
separate Disease Detection photo results without ever confirming unverified disease.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from app.farm_zones import PRIORITY_HIGH, PRIORITY_INSUFFICIENT, PRIORITY_MEDIUM
from app.zones import build_zones_for_analysis

OUTCOME_DELTA_THRESHOLD = 0.04


def _normalize_zone_match(zone_label: str | None, zone_name: str | None) -> bool:
    if not zone_label or not zone_name:
        return False
    return zone_name.lower() in zone_label.lower()


def _upsert_recommendation(
    conn,
    *,
    farm_id: UUID,
    analysis_id: UUID | None,
    disease_assessment_id: UUID | None,
    dedup_key: str,
    related_zone: str | None,
    category: str,
    priority: str,
    recommended_action: str,
    reason: str,
    supporting_evidence: list[str],
    expert_verification_necessary: bool,
    baseline_ndvi_at_issue: float | None,
) -> dict[str, Any]:
    return conn.execute(
        """
        INSERT INTO recommendations (
            farm_id, analysis_id, disease_assessment_id, dedup_key,
            related_zone, category, priority, recommended_action, reason,
            supporting_evidence, expert_verification_necessary, baseline_ndvi_at_issue
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (farm_id, dedup_key) DO UPDATE SET
            analysis_id = EXCLUDED.analysis_id,
            disease_assessment_id = COALESCE(EXCLUDED.disease_assessment_id, recommendations.disease_assessment_id),
            related_zone = EXCLUDED.related_zone,
            priority = EXCLUDED.priority,
            recommended_action = EXCLUDED.recommended_action,
            reason = EXCLUDED.reason,
            supporting_evidence = EXCLUDED.supporting_evidence,
            expert_verification_necessary = EXCLUDED.expert_verification_necessary,
            updated_at = now()
        RETURNING *
        """,
        (
            farm_id,
            analysis_id,
            disease_assessment_id,
            dedup_key,
            related_zone,
            category,
            priority,
            recommended_action,
            reason,
            Jsonb(supporting_evidence),
            expert_verification_necessary,
            baseline_ndvi_at_issue,
        ),
    ).fetchone()


def recompute_recommendation_outcomes(conn, farm_id: UUID) -> None:
    """Compare open/completed recommendations against any subsequent satellite observations on the farm."""
    analyses = conn.execute(
        """
        SELECT id, ndvi_median, end_date, created_at, boundary_version
        FROM analyses
        WHERE farm_id = %s AND state IN ('ready', 'partial') AND ndvi_median IS NOT NULL
        ORDER BY end_date ASC, created_at ASC
        """,
        (farm_id,),
    ).fetchall()
    if not analyses:
        return

    latest_analysis = analyses[-1]
    latest_ndvi = float(latest_analysis["ndvi_median"])

    recs = conn.execute(
        """
        SELECT r.id, r.analysis_id, r.baseline_ndvi_at_issue, r.created_at,
               a.end_date AS issue_end_date, a.created_at AS issue_created_at,
               a.boundary_version AS issue_boundary_version
        FROM recommendations r
        LEFT JOIN analyses a ON a.id = r.analysis_id
        WHERE r.farm_id = %s
        """,
        (farm_id,),
    ).fetchall()

    for rec in recs:
        base_ndvi = rec.get("baseline_ndvi_at_issue")
        if base_ndvi is None or rec.get("analysis_id") == latest_analysis["id"]:
            continue
        if (
            rec.get("issue_boundary_version") is not None
            and rec["issue_boundary_version"] != latest_analysis["boundary_version"]
        ):
            continue
        # Ensure latest_analysis is genuinely newer than the analysis that issued the recommendation
        is_newer = False
        if rec.get("issue_end_date") and latest_analysis["end_date"] > rec["issue_end_date"]:
            is_newer = True
        elif rec.get("issue_created_at") and latest_analysis["created_at"] > rec["issue_created_at"]:
            is_newer = True
        if not is_newer:
            continue

        diff = latest_ndvi - float(base_ndvi)
        if diff >= OUTCOME_DELTA_THRESHOLD:
            outcome = "improving"
        elif diff <= -OUTCOME_DELTA_THRESHOLD:
            outcome = "further_deterioration"
        else:
            outcome = "no_significant_change"

        conn.execute(
            """
            UPDATE recommendations
            SET outcome_status = %s,
                latest_followup_ndvi = %s,
                outcome_checked_at = now(),
                updated_at = now()
            WHERE id = %s
            """,
            (outcome, round(latest_ndvi, 4), rec["id"]),
        )


def build_seven_question_summary(
    *,
    farm: dict[str, Any],
    analysis: dict[str, Any] | None,
    geo: dict[str, Any],
    dyn: dict[str, Any],
    disease_assessments: list[dict[str, Any]],
    expert_obs: list[dict[str, Any]],
    farmer_obs: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Answer all 7 required decision-support questions strictly from real available data."""
    if not analysis:
        return {
            "what_was_detected": "No completed satellite analysis is available for this farm yet.",
            "where_detected": farm["name"],
            "inspect_first": "Run a satellite analysis on My Farm or inspect uneven patches on foot.",
            "why_attention_needed": "Satellite imagery has not been processed for this field yet.",
            "possible_causes": ["No measured evidence yet."],
            "physical_checks": ["Walk the field edges and check soil moisture and seedling stand."],
            "what_to_do_next": "Open My Farm and fetch a clear-sky satellite analysis.",
        }

    top_zone = geo.get("highest_priority_zone")
    attention_count = int(geo.get("zones_needing_attention") or 0)
    weather = dyn.get("weather") or {}
    crop = dyn.get("crop") or (farm.get("seasons") or [{}])[0].get("crop") or "crop"
    stage = dyn.get("growth_stage") or "unknown"

    if top_zone and attention_count > 0:
        what = (
            f"{attention_count} geographical zone(s) require attention in {farm['name']} "
            f"({crop}, stage: {stage})."
        )
        where = f"{top_zone['zone_name']} ({top_zone['position']})"
        inspect_first = f"{top_zone['zone_name']} ({top_zone['position']}, priority score {top_zone['priority_score']}/100)"
        why = " ".join(top_zone.get("why_flagged") or [])
        checks = [top_zone.get("recommended_inspection") or "Inspect leaves, stems, and topsoil moisture."]
    elif top_zone:
        what = f"No urgent stress zones detected; {geo.get('total_zones', 0)} zone(s) analyzed in {farm['name']}."
        where = f"{top_zone['zone_name']} ({top_zone['position']})"
        inspect_first = f"{top_zone['zone_name']} (routine check)"
        why = "All scored zones are currently at low inspection priority."
        checks = [top_zone.get("recommended_inspection") or "Continue routine field monitoring."]
    else:
        what = "Satellite coverage was insufficient to rank geographical zones reliably."
        where = farm["name"]
        inspect_first = "Wait for a clearer satellite pass or check known low-lying spots on foot."
        why = "Clouds, shadows, or masked pixels prevented reliable zone measurements."
        checks = ["Wait for the next clear pass and perform routine field checks."]

    causes: list[str] = []
    if weather.get("available") and weather.get("dry_spell"):
        causes.append("Possible water stress (low recent 7-day rainfall with warm evapotranspiration).")
    if weather.get("available") and weather.get("heat_stress"):
        causes.append("Possible heat stress from recent high daily temperatures.")
    if top_zone:
        sm = top_zone.get("supporting_measurements") or {}
        if isinstance(sm.get("ndmi_mean"), (int, float)) and sm["ndmi_mean"] < 0.0:
            causes.append("Low canopy moisture signal (NDMI) in the priority zone.")
        if isinstance(sm.get("ndre_mean"), (int, float)) and sm["ndre_mean"] < 0.18:
            causes.append("Lower chlorophyll / greenness signal suggesting a possible nutrient check.")
    if disease_assessments:
        latest_dis = disease_assessments[0]
        pred = latest_dis.get("prediction_result") or {}
        causes.append(
            f"Separate leaf photo check ({latest_dis['crop_type']}): {pred.get('possible_disease', 'unclassified')} "
            "(not confirmed diagnosis)."
        )
    if expert_obs:
        causes.append(f"Expert observation recorded: \"{expert_obs[0]['findings']}\"")
    elif farmer_obs:
        causes.append(f"Farmer field note (unverified): \"{farmer_obs[0]['findings']}\"")
    if not causes:
        causes.append("Cause cannot be determined from satellite readings alone without physical inspection.")

    top_actions = [r["recommended_action"] for r in recommendations[:3]]
    what_next = " ".join(top_actions) if top_actions else "Log your physical inspection findings and re-check after the next satellite pass."

    return {
        "what_was_detected": what,
        "where_detected": where,
        "inspect_first": inspect_first,
        "why_attention_needed": why,
        "possible_causes": causes,
        "physical_checks": checks,
        "what_to_do_next": what_next,
    }


def generate_recommendations_for_farm(
    conn,
    farm_id: UUID,
    *,
    analysis_id: UUID | None = None,
) -> dict[str, Any]:
    """Generate/refresh evidence-based deterministic recommendations and follow-up outcomes for a farm."""
    farm = conn.execute(
        """
        SELECT f.id, f.name, f.active_boundary_version,
               ST_Y(ST_Centroid(b.polygon)) AS centroid_lat,
               ST_X(ST_Centroid(b.polygon)) AS centroid_lon
        FROM farms f
        LEFT JOIN boundaries b ON b.farm_id = f.id AND b.version = f.active_boundary_version
        WHERE f.id = %s
        """,
        (farm_id,),
    ).fetchone()
    if not farm:
        raise ValueError("Farm not found.")

    seasons = conn.execute(
        "SELECT id, crop, sowing_date, end_date FROM seasons WHERE farm_id = %s ORDER BY sowing_date DESC",
        (farm_id,),
    ).fetchall()
    farm["seasons"] = seasons

    if analysis_id is not None:
        analysis = conn.execute(
            "SELECT * FROM analyses WHERE id = %s AND farm_id = %s",
            (analysis_id, farm_id),
        ).fetchone()
    else:
        analysis = conn.execute(
            """
            SELECT * FROM analyses
            WHERE farm_id = %s AND state IN ('ready', 'partial')
            ORDER BY end_date DESC, created_at DESC
            LIMIT 1
            """,
            (farm_id,),
        ).fetchone()

    if analysis and analysis["state"] in {"ready", "partial"}:
        comp = analysis.get("comparison_summary") or {}
        if comp.get("geographical_zone_analysis") is None and analysis.get("inspection_data_path"):
            comp = build_zones_for_analysis(
                conn,
                analysis["id"],
                baseline_analysis_id=analysis.get("baseline_analysis_id"),
            )
            analysis = conn.execute("SELECT * FROM analyses WHERE id = %s", (analysis["id"],)).fetchone()

    comp = (analysis.get("comparison_summary") or {}) if analysis else {}
    geo = comp.get("geographical_zone_analysis") or {}
    dyn = comp.get("dynamic_baseline") or {}
    weather = dyn.get("weather") or {}
    geo_zones: list[dict[str, Any]] = geo.get("zones") or []
    top_zone = geo.get("highest_priority_zone")

    # Fetch recent separate observations & disease assessments
    insp_rows = conn.execute(
        """
        SELECT id, visited_at, patch_label, findings, condition_tag, recovery_status,
               observation_source, expert_name
        FROM inspections
        WHERE farm_id = %s
        ORDER BY visited_at DESC
        LIMIT 25
        """,
        (farm_id,),
    ).fetchall()
    expert_obs = [r for r in insp_rows if r.get("observation_source") == "expert"]
    farmer_obs = [r for r in insp_rows if r.get("observation_source") != "expert"]

    disease_rows = conn.execute(
        """
        SELECT id, analysis_id, zone_label, crop_type, plant_part, symptoms,
               quality_report, prediction_result, created_at
        FROM disease_assessments
        WHERE farm_id = %s
        ORDER BY created_at DESC
        LIMIT 10
        """,
        (farm_id,),
    ).fetchall()

    # Check persistent deterioration across recent ready analyses
    prior_analyses = conn.execute(
        """
        SELECT id, ndvi_median, end_date
        FROM analyses
        WHERE farm_id = %s AND state IN ('ready', 'partial') AND ndvi_median IS NOT NULL
        ORDER BY end_date DESC, created_at DESC
        LIMIT 3
        """,
        (farm_id,),
    ).fetchall()
    persistent_drop = (
        len(prior_analyses) >= 3
        and float(prior_analyses[0]["ndvi_median"]) < float(prior_analyses[1]["ndvi_median"]) - 0.04
        and float(prior_analyses[1]["ndvi_median"]) < float(prior_analyses[2]["ndvi_median"]) - 0.04
    )

    recompute_recommendation_outcomes(conn, farm_id)

    base_ndvi_issue = float(analysis["ndvi_median"]) if (analysis and analysis.get("ndvi_median") is not None) else None
    aid = analysis["id"] if analysis else None
    crop_name = dyn.get("crop") or (seasons[0]["crop"] if seasons else "crop")
    stage_name = dyn.get("growth_stage") or "unknown"
    loc_txt = (
        f"({farm['centroid_lat']:.3f}, {farm['centroid_lon']:.3f})"
        if farm.get("centroid_lat") is not None and farm.get("centroid_lon") is not None
        else farm["name"]
    )

    # Generate actionable evidence-based recommendations
    if not analysis or not geo_zones:
        _upsert_recommendation(
            conn,
            farm_id=farm_id,
            analysis_id=aid,
            disease_assessment_id=None,
            dedup_key=f"no_analysis:{farm_id}",
            related_zone=None,
            category="data_limitation",
            priority="info",
            recommended_action="Fetch a clear-sky satellite analysis on My Farm to identify priority inspection zones.",
            reason="No usable satellite raster is available yet for this farm.",
            supporting_evidence=[f"Farm: {farm['name']} {loc_txt}", f"Crop: {crop_name}"],
            expert_verification_necessary=False,
            baseline_ndvi_at_issue=None,
        )
    else:
        attention_zones = [
            z for z in geo_zones if z.get("priority_level") in (PRIORITY_HIGH, PRIORITY_MEDIUM)
        ]
        insuff_zones = [z for z in geo_zones if z.get("priority_level") == PRIORITY_INSUFFICIENT]

        # 1) Zone-level vegetation, water, nutrient, pest/disease recommendations
        for z in attention_zones[:4]:
            z_label = f"{z['zone_name']} ({z['position']})"
            z_ndvi = (z.get("measurements") or {}).get("ndvi_mean")
            z_delta = (z.get("measurements") or {}).get("delta_ndvi_mean")
            z_sig = z.get("condition_signals") or {}
            z_pri = "high" if z["priority_level"] == PRIORITY_HIGH else "medium"
            z_ev = [
                f"Priority: {z['priority_level']} (score {z['priority_score']}/100)",
                f"Crop: {crop_name} · Growth stage: {stage_name}",
            ]
            if z_ndvi is not None:
                z_ev.append(f"Zone NDVI mean: {z_ndvi:.2f}")
            if z_delta is not None:
                z_ev.append(f"Change vs earlier pass: {z_delta:+.2f}")
            if weather.get("available") and weather.get("note"):
                z_ev.append(f"Weather: {weather['note']}")
            else:
                z_ev.append("Weather snapshot unavailable; check recent local rainfall manually.")

            # Connect matching disease detection photo if uploaded for this zone or farm
            matched_dis = next(
                (d for d in disease_rows if _normalize_zone_match(d.get("zone_label"), z["zone_name"])),
                disease_rows[0] if disease_rows else None,
            )

            if z_sig.get("possible_water_stress"):
                _upsert_recommendation(
                    conn,
                    farm_id=farm_id,
                    analysis_id=aid,
                    disease_assessment_id=None,
                    dedup_key=f"water:{aid}:{z['zone_name']}",
                    related_zone=z_label,
                    category="water_stress",
                    priority=z_pri,
                    recommended_action=f"Check soil moisture at 5–10 cm depth and irrigation flow in {z_label}.",
                    reason="Vegetation stress coincides with low canopy moisture or dry/warm recent weather.",
                    supporting_evidence=z_ev,
                    expert_verification_necessary=False,
                    baseline_ndvi_at_issue=base_ndvi_issue,
                )

            if z_sig.get("possible_nutrient_stress"):
                _upsert_recommendation(
                    conn,
                    farm_id=farm_id,
                    analysis_id=aid,
                    disease_assessment_id=None,
                    dedup_key=f"nutrient:{aid}:{z['zone_name']}",
                    related_zone=z_label,
                    category="nutrient_deficiency",
                    priority=z_pri,
                    recommended_action=f"Inspect leaf yellowing in {z_label} and conduct soil testing before applying fertilizers.",
                    reason="Lower chlorophyll/greenness indicators appeared without dry-weather cues.",
                    supporting_evidence=z_ev,
                    expert_verification_necessary=False,
                    baseline_ndvi_at_issue=base_ndvi_issue,
                )

            if matched_dis is not None:
                pred = matched_dis.get("prediction_result") or {}
                p_stat = pred.get("status")
                p_name = pred.get("possible_disease") or "possible disease pattern"
                if p_stat in {"predicted", "inconclusive", "model_unavailable"}:
                    action_txt = (
                        f"{z['zone_name']} requires inspection because vegetation activity decreased or looks uneven. "
                        f"The separate leaf photo check ({matched_dis['crop_type']}) recorded '{p_name}', which is NOT a confirmed diagnosis. "
                        "Inspect affected plants and seek local agricultural expert verification before treatment."
                    )
                    _upsert_recommendation(
                        conn,
                        farm_id=farm_id,
                        analysis_id=aid,
                        disease_assessment_id=matched_dis["id"],
                        dedup_key=f"combined_disease:{aid}:{z['zone_name']}:{matched_dis['id']}",
                        related_zone=z_label,
                        category="possible_disease",
                        priority=z_pri,
                        recommended_action=action_txt,
                        reason="Combines satellite zone priority with separate leaf-image check while preserving diagnostic uncertainty.",
                        supporting_evidence=z_ev + [f"Leaf photo result: {p_name} (status: {p_stat})"],
                        expert_verification_necessary=True,
                        baseline_ndvi_at_issue=base_ndvi_issue,
                    )
            elif z_sig.get("possible_disease_indicators"):
                _upsert_recommendation(
                    conn,
                    farm_id=farm_id,
                    analysis_id=aid,
                    disease_assessment_id=None,
                    dedup_key=f"disease_photo_suggest:{aid}:{z['zone_name']}",
                    related_zone=z_label,
                    category="possible_disease",
                    priority=z_pri,
                    recommended_action=f"Inspect affected leaves and stems in {z_label} for spots or pests, and upload close-up photos in Disease Detection.",
                    reason="Unusual localized spectral anomalies appeared without dry weather; visual leaf confirmation is needed.",
                    supporting_evidence=z_ev,
                    expert_verification_necessary=True,
                    baseline_ndvi_at_issue=base_ndvi_issue,
                )
            elif not z_sig.get("possible_water_stress") and not z_sig.get("possible_nutrient_stress"):
                _upsert_recommendation(
                    conn,
                    farm_id=farm_id,
                    analysis_id=aid,
                    disease_assessment_id=None,
                    dedup_key=f"veg_decline:{aid}:{z['zone_name']}",
                    related_zone=z_label,
                    category="vegetation_decline",
                    priority=z_pri,
                    recommended_action=f"Walk to {z_label} first and check irrigation conditions, weeds, and visible leaf symptoms.",
                    reason=" ".join(z.get("why_flagged") or ["Zone ranked for priority physical inspection."]),
                    supporting_evidence=z_ev,
                    expert_verification_necessary=False,
                    baseline_ndvi_at_issue=base_ndvi_issue,
                )

        # 2) Conflicting evidence check: healthy/low-priority satellite farm but leaf photo flagged possible disease
        if not attention_zones and disease_rows:
            d0 = disease_rows[0]
            pred = d0.get("prediction_result") or {}
            if pred.get("status") in {"predicted", "inconclusive"}:
                _upsert_recommendation(
                    conn,
                    farm_id=farm_id,
                    analysis_id=aid,
                    disease_assessment_id=d0["id"],
                    dedup_key=f"conflict:{aid}:{d0['id']}",
                    related_zone=d0.get("zone_label") or (f"{top_zone['zone_name']} ({top_zone['position']})" if top_zone else None),
                    category="possible_disease",
                    priority="medium",
                    recommended_action=(
                        "Satellite zones appear steady overall, but your separate leaf photo flagged an unconfirmed symptom/disease signal. "
                        "Inspect nearby plants on foot and seek expert verification — early localized leaf symptoms may not yet appear at 10 m satellite scale."
                    ),
                    reason="Satellite monitoring and leaf-photo evidence show different signals (communicating uncertainty transparently).",
                    supporting_evidence=[
                        f"Satellite status: {len(geo_zones)} zone(s) at low priority",
                        f"Leaf photo ({d0['crop_type']}): {pred.get('possible_disease')} (unconfirmed)",
                    ],
                    expert_verification_necessary=True,
                    baseline_ndvi_at_issue=base_ndvi_issue,
                )

        # 3) Persistent deterioration across multiple satellite observations or worsening follow-ups
        worsening_followups = conn.execute(
            "SELECT count(*) AS cnt FROM recommendations WHERE farm_id = %s AND outcome_status = 'further_deterioration'",
            (farm_id,),
        ).fetchone()["cnt"]
        if persistent_drop or worsening_followups > 0:
            _upsert_recommendation(
                conn,
                farm_id=farm_id,
                analysis_id=aid,
                disease_assessment_id=None,
                dedup_key=f"persistent:{aid}",
                related_zone=f"{top_zone['zone_name']} ({top_zone['position']})" if top_zone else None,
                category="persistent_deterioration",
                priority="high",
                recommended_action="Arrange an agricultural expert (KVK / agronomist) field inspection due to ongoing deterioration across observations.",
                reason="Successive satellite observations or follow-up tracking indicate continuing vegetation decline.",
                supporting_evidence=[
                    f"Recent NDVI median series: {[round(float(a['ndvi_median']), 2) for a in prior_analyses]}",
                    f"Follow-up deteriorations recorded: {worsening_followups}",
                ],
                expert_verification_necessary=True,
                baseline_ndvi_at_issue=base_ndvi_issue,
            )

        # 4) Expert or farmer field observations integration (kept clearly separated)
        if expert_obs:
            eo = expert_obs[0]
            _upsert_recommendation(
                conn,
                farm_id=farm_id,
                analysis_id=aid,
                disease_assessment_id=None,
                dedup_key=f"expert_obs:{eo['id']}",
                related_zone=eo.get("patch_label"),
                category="pest_or_field_check",
                priority="high" if eo["condition_tag"] != "normal_growth" else "low",
                recommended_action=eo.get("follow_up") or f"Follow expert-verified guidance for {eo['condition_tag'].replace('_', ' ')}.",
                reason=f"Expert-verified field observation on {eo['visited_at'].strftime('%Y-%m-%d')}: {eo['findings']}",
                supporting_evidence=[f"Expert verification ({eo.get('expert_name') or 'agronomist'}): {eo['condition_tag']}"],
                expert_verification_necessary=False,
                baseline_ndvi_at_issue=base_ndvi_issue,
            )

        # 5) Routine monitoring when no urgent zone & no disease conflict
        if not attention_zones and not disease_rows and not persistent_drop:
            _upsert_recommendation(
                conn,
                farm_id=farm_id,
                analysis_id=aid,
                disease_assessment_id=None,
                dedup_key=f"routine:{aid}",
                related_zone=f"{top_zone['zone_name']} ({top_zone['position']})" if top_zone else None,
                category="routine_monitoring",
                priority="low",
                recommended_action="Continue routine monitoring and re-analyze after the next clear satellite pass.",
                reason="Analyzed geographical zones show steady vegetation with no urgent stress signals.",
                supporting_evidence=[
                    f"Crop: {crop_name} · Growth stage: {stage_name}",
                    f"Analyzed zones: {len(geo_zones) - len(insuff_zones)} scored, {len(insuff_zones)} insufficient data",
                ],
                expert_verification_necessary=False,
                baseline_ndvi_at_issue=base_ndvi_issue,
            )

    all_recs = conn.execute(
        """
        SELECT r.*,
               (SELECT a.end_date FROM analyses a WHERE a.id = r.analysis_id) AS issued_analysis_date
        FROM recommendations r
        WHERE r.farm_id = %s
        ORDER BY CASE r.status WHEN 'open' THEN 0 WHEN 'completed' THEN 1 ELSE 2 END,
                 CASE r.priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 WHEN 'low' THEN 3 ELSE 4 END,
                 r.created_at DESC
        LIMIT 40
        """,
        (farm_id,),
    ).fetchall()

    outcome_counts = {
        "improving": 0,
        "no_significant_change": 0,
        "further_deterioration": 0,
        "unverified_outcome": 0,
    }
    for r in all_recs:
        oc = r.get("outcome_status") or "unverified_outcome"
        if oc in outcome_counts:
            outcome_counts[oc] += 1

    seven_q = build_seven_question_summary(
        farm=farm,
        analysis=analysis,
        geo=geo,
        dyn=dyn,
        disease_assessments=disease_rows,
        expert_obs=expert_obs,
        farmer_obs=farmer_obs,
        recommendations=all_recs,
    )

    return {
        "farm_id": str(farm_id),
        "farm_name": farm["name"],
        "analysis_id": str(aid) if aid else None,
        "seven_question_summary": seven_q,
        "recommendations": [
            {
                "id": str(r["id"]),
                "farm_id": str(r["farm_id"]),
                "analysis_id": str(r["analysis_id"]) if r.get("analysis_id") else None,
                "disease_assessment_id": str(r["disease_assessment_id"]) if r.get("disease_assessment_id") else None,
                "related_zone": r.get("related_zone"),
                "category": r["category"],
                "priority": r["priority"],
                "recommended_action": r["recommended_action"],
                "reason": r["reason"],
                "supporting_evidence": r.get("supporting_evidence") or [],
                "expert_verification_necessary": bool(r["expert_verification_necessary"]),
                "disease_confirmed": False,
                "status": r["status"],
                "completed_at": r["completed_at"].isoformat() if r.get("completed_at") else None,
                "farmer_feedback": r.get("farmer_feedback"),
                "visible_symptoms": r.get("visible_symptoms"),
                "follow_up_photo_assessment_id": (
                    str(r["follow_up_photo_assessment_id"]) if r.get("follow_up_photo_assessment_id") else None
                ),
                "expert_confirmed": bool(r.get("expert_confirmed")),
                "expert_notes": r.get("expert_notes"),
                "expert_confirmed_at": r["expert_confirmed_at"].isoformat() if r.get("expert_confirmed_at") else None,
                "outcome_status": r["outcome_status"],
                "baseline_ndvi_at_issue": r.get("baseline_ndvi_at_issue"),
                "latest_followup_ndvi": r.get("latest_followup_ndvi"),
                "outcome_checked_at": r["outcome_checked_at"].isoformat() if r.get("outcome_checked_at") else None,
                "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
            }
            for r in all_recs
        ],
        "follow_up_summary": {
            "outcome_counts": outcome_counts,
            "farmer_observations_count": len(farmer_obs),
            "expert_verified_observations_count": len(expert_obs),
            "disease_photos_count": len(disease_rows),
            "separation_note": (
                "Farmer-provided observations and follow-ups are stored separately from expert-confirmed observations "
                "and never automatically treated as verified ground truth."
            ),
        },
    }


def update_recommendation_followup(
    conn,
    *,
    recommendation_id: UUID,
    owner_id: UUID,
    status: str | None = None,
    farmer_feedback: str | None = None,
    visible_symptoms: str | None = None,
    follow_up_photo_assessment_id: UUID | None = None,
    expert_confirmed: bool | None = None,
    expert_notes: str | None = None,
    outcome_status: str | None = None,
) -> dict[str, Any]:
    """Update completion, farmer feedback, optional photo link, expert confirmation, or outcome."""
    rec = conn.execute(
        """
        SELECT r.*
        FROM recommendations r
        JOIN farms f ON f.id = r.farm_id
        WHERE r.id = %s AND f.owner_id = %s
        """,
        (recommendation_id, owner_id),
    ).fetchone()
    if not rec:
        raise ValueError("Recommendation not found.")

    if follow_up_photo_assessment_id is not None:
        photo_ok = conn.execute(
            "SELECT id FROM disease_assessments WHERE id = %s AND farmer_id = %s",
            (follow_up_photo_assessment_id, owner_id),
        ).fetchone()
        if not photo_ok:
            raise ValueError("Follow-up photograph assessment not found.")

    next_status = status if status is not None else rec["status"]
    completed_at = rec.get("completed_at")
    if next_status == "completed" and completed_at is None:
        completed_at = datetime.now(timezone.utc)
    elif next_status == "open":
        completed_at = None

    next_feedback = farmer_feedback.strip() if farmer_feedback is not None else rec.get("farmer_feedback")
    next_symptoms = visible_symptoms.strip() if visible_symptoms is not None else rec.get("visible_symptoms")
    next_photo = (
        follow_up_photo_assessment_id
        if follow_up_photo_assessment_id is not None
        else rec.get("follow_up_photo_assessment_id")
    )
    next_expert_conf = expert_confirmed if expert_confirmed is not None else bool(rec.get("expert_confirmed"))
    next_expert_notes = expert_notes.strip() if expert_notes is not None else rec.get("expert_notes")
    expert_at = rec.get("expert_confirmed_at")
    if next_expert_conf and expert_at is None:
        expert_at = datetime.now(timezone.utc)
    elif not next_expert_conf:
        expert_at = None

    next_outcome = outcome_status if outcome_status is not None else rec["outcome_status"]

    updated = conn.execute(
        """
        UPDATE recommendations
        SET status = %s,
            completed_at = %s,
            farmer_feedback = %s,
            visible_symptoms = %s,
            follow_up_photo_assessment_id = %s,
            expert_confirmed = %s,
            expert_notes = %s,
            expert_confirmed_at = %s,
            outcome_status = %s,
            updated_at = now()
        WHERE id = %s
        RETURNING *
        """,
        (
            next_status,
            completed_at,
            next_feedback,
            next_symptoms,
            next_photo,
            next_expert_conf,
            next_expert_notes,
            expert_at,
            next_outcome,
            recommendation_id,
        ),
    ).fetchone()

    return {
        "id": str(updated["id"]),
        "farm_id": str(updated["farm_id"]),
        "analysis_id": str(updated["analysis_id"]) if updated.get("analysis_id") else None,
        "disease_assessment_id": str(updated["disease_assessment_id"]) if updated.get("disease_assessment_id") else None,
        "related_zone": updated.get("related_zone"),
        "category": updated["category"],
        "priority": updated["priority"],
        "recommended_action": updated["recommended_action"],
        "reason": updated["reason"],
        "supporting_evidence": updated.get("supporting_evidence") or [],
        "expert_verification_necessary": bool(updated["expert_verification_necessary"]),
        "disease_confirmed": False,
        "status": updated["status"],
        "completed_at": updated["completed_at"].isoformat() if updated.get("completed_at") else None,
        "farmer_feedback": updated.get("farmer_feedback"),
        "visible_symptoms": updated.get("visible_symptoms"),
        "follow_up_photo_assessment_id": (
            str(updated["follow_up_photo_assessment_id"]) if updated.get("follow_up_photo_assessment_id") else None
        ),
        "expert_confirmed": bool(updated.get("expert_confirmed")),
        "expert_notes": updated.get("expert_notes"),
        "expert_confirmed_at": updated["expert_confirmed_at"].isoformat() if updated.get("expert_confirmed_at") else None,
        "outcome_status": updated["outcome_status"],
        "baseline_ndvi_at_issue": updated.get("baseline_ndvi_at_issue"),
        "latest_followup_ndvi": updated.get("latest_followup_ndvi"),
        "outcome_checked_at": updated["outcome_checked_at"].isoformat() if updated.get("outcome_checked_at") else None,
        "created_at": updated["created_at"].isoformat() if updated.get("created_at") else None,
    }
