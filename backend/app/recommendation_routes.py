"""Owner-scoped routes for Phase 5 agricultural recommendations and follow-up monitoring."""
from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from app.accounts import User
from app.database import connect
from app.farms import owned
from app.recommendations import generate_recommendations_for_farm, update_recommendation_followup

router = APIRouter(tags=["Recommendations"])


class GenerateRecommendationsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    analysis_id: UUID | None = None


class FollowUpUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    status: Literal["open", "completed", "dismissed"] | None = None
    farmer_feedback: str | None = Field(default=None, max_length=1000)
    visible_symptoms: str | None = Field(default=None, max_length=500)
    follow_up_photo_assessment_id: UUID | None = None
    expert_confirmed: bool | None = None
    expert_notes: str | None = Field(default=None, max_length=1000)
    outcome_status: Literal[
        "improving",
        "no_significant_change",
        "further_deterioration",
        "unverified_outcome",
    ] | None = None


@router.get("/api/farms/{farm_id}/recommendations")
def get_farm_recommendations(farm_id: UUID, user: User):
    """Generate/refresh evidence-based recommendations, 7-question summary, and follow-up status."""
    with connect(row_factory=dict_row) as conn:
        owned(conn, farm_id, user)
        return generate_recommendations_for_farm(conn, farm_id)


@router.post("/api/farms/{farm_id}/recommendations/generate")
def regenerate_farm_recommendations(
    farm_id: UUID,
    data: GenerateRecommendationsRequest,
    user: User,
):
    """Explicitly recompute recommendations for a farm or specific analysis."""
    with connect(row_factory=dict_row) as conn:
        owned(conn, farm_id, user)
        return generate_recommendations_for_farm(conn, farm_id, analysis_id=data.analysis_id)


@router.patch("/api/recommendations/{recommendation_id}/followup")
def patch_recommendation_followup(
    recommendation_id: UUID,
    data: FollowUpUpdateRequest,
    user: User,
):
    """Record completion, farmer findings, optional follow-up photo, expert confirmation, or outcome."""
    with connect(row_factory=dict_row) as conn:
        try:
            return update_recommendation_followup(
                conn,
                recommendation_id=recommendation_id,
                owner_id=user["id"],
                status=data.status,
                farmer_feedback=data.farmer_feedback,
                visible_symptoms=data.visible_symptoms,
                follow_up_photo_assessment_id=data.follow_up_photo_assessment_id,
                expert_confirmed=data.expert_confirmed,
                expert_notes=data.expert_notes,
                outcome_status=data.outcome_status,
            )
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
