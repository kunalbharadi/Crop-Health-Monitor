"""Owner-scoped routes for separate leaf-image crop disease detection (Phase 4)."""
from __future__ import annotations

from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.accounts import User
from app.analysis_service import resolve_protected_file
from app.database import connect
from app.disease_detection import (
    ALLOWED_PLANT_PARTS,
    MAX_DISEASE_IMAGE_BYTES,
    get_disease_model_status,
    run_disease_assessment,
    save_disease_upload,
    validate_and_preprocess_leaf_image,
)
from app.farms import owned

router = APIRouter(prefix="/api/disease", tags=["Disease Detection"])

_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def _serialize_assessment(row: dict) -> dict:
    meta = row.get("image_meta") or {}
    return {
        "id": str(row["id"]),
        "farm_id": str(row["farm_id"]) if row.get("farm_id") else None,
        "farm_name": row.get("farm_name"),
        "analysis_id": str(row["analysis_id"]) if row.get("analysis_id") else None,
        "zone_label": row.get("zone_label"),
        "crop_type": row["crop_type"],
        "plant_part": row["plant_part"],
        "symptoms": row.get("symptoms"),
        "image_filename": row["image_filename"],
        "image_url": f"/api/disease/assessments/{row['id']}/image",
        "image_meta": meta,
        "quality_report": row.get("quality_report") or {},
        "prediction_result": row.get("prediction_result") or {},
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
    }


@router.get("/status")
def disease_model_status(user: User):
    """Return disease model availability, supported architectures, and missing dataset/package status."""
    return get_disease_model_status()


@router.post("/detect", status_code=201)
async def detect_crop_disease(
    user: User,
    image: UploadFile = File(...),
    crop_type: str | None = Form(default=None, max_length=80),
    plant_part: str = Form("leaf"),
    farm_id: str | None = Form(default=None),
    analysis_id: str | None = Form(default=None),
    zone_label: str | None = Form(default=None, max_length=80),
    symptoms: str | None = Form(default=None, max_length=1000),
):
    """Validate and analyze a leaf photograph separately from satellite farm analysis."""
    part = (plant_part or "leaf").strip().lower()
    if part not in ALLOWED_PLANT_PARTS:
        raise HTTPException(422, f"Unsupported plant_part '{plant_part}'. Choose from {', '.join(ALLOWED_PLANT_PARTS)}.")

    crop_clean = crop_type.strip() if crop_type and crop_type.strip() else "Auto-detected"

    parsed_farm_id: UUID | None = None
    if farm_id and farm_id.strip():
        try:
            parsed_farm_id = UUID(farm_id.strip())
        except ValueError as exc:
            raise HTTPException(422, "Invalid farm_id.") from exc

    parsed_analysis_id: UUID | None = None
    if analysis_id and analysis_id.strip():
        try:
            parsed_analysis_id = UUID(analysis_id.strip())
        except ValueError as exc:
            raise HTTPException(422, "Invalid analysis_id.") from exc

    raw_bytes = await image.read(MAX_DISEASE_IMAGE_BYTES + 1)
    if len(raw_bytes) > MAX_DISEASE_IMAGE_BYTES:
        raise HTTPException(422, "Uploaded image exceeds the 10 MB limit. Please upload a smaller leaf photo.")

    try:
        preprocessed = validate_and_preprocess_leaf_image(
            raw_bytes,
            filename=image.filename or "leaf.jpg",
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    with connect(row_factory=dict_row) as conn:
        farm_name: str | None = None
        farm_lat: float | None = None
        farm_lon: float | None = None
        if parsed_farm_id is not None:
            farm_row = owned(conn, parsed_farm_id, user)
            farm_name = farm_row["name"]
            centroid_row = conn.execute(
                "SELECT ST_Y(ST_Centroid(polygon)) AS lat, ST_X(ST_Centroid(polygon)) AS lon FROM boundaries WHERE farm_id = %s",
                (parsed_farm_id,),
            ).fetchone()
            if centroid_row is not None:
                farm_lat = centroid_row["lat"]
                farm_lon = centroid_row["lon"]
        if parsed_analysis_id is not None:
            a_row = conn.execute(
                """
                SELECT a.id, a.farm_id
                FROM analyses a
                JOIN farms f ON f.id = a.farm_id
                WHERE a.id = %s AND f.owner_id = %s
                """,
                (parsed_analysis_id, user["id"]),
            ).fetchone()
            if not a_row:
                raise HTTPException(404, "Analysis not found.")
            if parsed_farm_id is not None and a_row["farm_id"] != parsed_farm_id:
                raise HTTPException(422, "Selected analysis does not belong to the selected farm.")

        assessment_id = uuid4()
        rel_path = save_disease_upload(assessment_id, preprocessed.ext, raw_bytes)
        prediction = run_disease_assessment(
            preprocessed=preprocessed,
            crop_type=crop_clean,
            plant_part=part,
            symptoms=symptoms,
            farm_name=farm_name,
            zone_label=zone_label.strip() if zone_label and zone_label.strip() else None,
            raw_bytes=raw_bytes,
            latitude=farm_lat,
            longitude=farm_lon,
        )
        image_meta = {
            "format": preprocessed.image_format,
            "width": preprocessed.width,
            "height": preprocessed.height,
            "channels": preprocessed.channels,
            "size_bytes": preprocessed.size_bytes,
            "sha256": preprocessed.sha256,
        }

        stored_crop = (
            prediction.get("detected_crop_name") or prediction.get("crop_identified") or "Plant / leaf"
            if crop_clean == "Auto-detected"
            else crop_clean
        )

        row = conn.execute(
            """
            INSERT INTO disease_assessments (
                id, farmer_id, farm_id, analysis_id, zone_label, crop_type, plant_part,
                symptoms, image_filename, image_path, image_sha256,
                image_meta, quality_report, prediction_result
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, farmer_id, farm_id, analysis_id, zone_label, crop_type, plant_part,
                      symptoms, image_filename, image_meta, quality_report, prediction_result, created_at
            """,
            (
                assessment_id,
                user["id"],
                parsed_farm_id,
                parsed_analysis_id,
                zone_label.strip() if zone_label and zone_label.strip() else None,
                stored_crop,
                part,
                symptoms.strip() if symptoms and symptoms.strip() else None,
                image.filename or f"leaf{preprocessed.ext}",
                rel_path,
                preprocessed.sha256,
                Jsonb(image_meta),
                Jsonb(preprocessed.quality_report),
                Jsonb(prediction),
            ),
        ).fetchone()
        row["farm_name"] = farm_name
        return _serialize_assessment(row)


@router.get("/assessments")
def list_disease_assessments(
    user: User,
    farm_id: UUID | None = Query(default=None),
):
    """List the farmer's own leaf disease detection history, optionally filtered by farm."""
    with connect(row_factory=dict_row) as conn:
        if farm_id is not None:
            owned(conn, farm_id, user)
            rows = conn.execute(
                """
                SELECT da.*, f.name AS farm_name
                FROM disease_assessments da
                LEFT JOIN farms f ON f.id = da.farm_id
                WHERE da.farmer_id = %s AND da.farm_id = %s
                ORDER BY da.created_at DESC
                LIMIT 50
                """,
                (user["id"], farm_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT da.*, f.name AS farm_name
                FROM disease_assessments da
                LEFT JOIN farms f ON f.id = da.farm_id
                WHERE da.farmer_id = %s
                ORDER BY da.created_at DESC
                LIMIT 50
                """,
                (user["id"],),
            ).fetchall()
        return [_serialize_assessment(r) for r in rows]


@router.get("/assessments/{assessment_id}/image")
def get_disease_assessment_image(assessment_id: UUID, user: User):
    """Serve an uploaded leaf photograph strictly to the owning farmer."""
    with connect(row_factory=dict_row) as conn:
        row = conn.execute(
            """
            SELECT image_path, image_meta
            FROM disease_assessments
            WHERE id = %s AND farmer_id = %s
            """,
            (assessment_id, user["id"]),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Disease assessment not found.")
    path = resolve_protected_file(row["image_path"])
    if not path:
        raise HTTPException(404, "Image file is unavailable.")
    fmt = ((row.get("image_meta") or {}).get("format") or "JPEG").upper()
    media = _MEDIA_TYPES.get(f".{fmt.lower()}" if fmt != "JPEG" else ".jpg", "image/jpeg")
    return Response(content=path.read_bytes(), media_type=media)


@router.delete("/assessments/{assessment_id}", status_code=204)
def delete_disease_assessment(assessment_id: UUID, user: User):
    """Delete a saved leaf disease assessment and its stored photo for the owning farmer."""
    with connect(row_factory=dict_row) as conn:
        row = conn.execute(
            """
            DELETE FROM disease_assessments
            WHERE id = %s AND farmer_id = %s
            RETURNING image_path
            """,
            (assessment_id, user["id"]),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Disease assessment not found.")
    path = resolve_protected_file(row.get("image_path"))
    if path is not None:
        path.unlink(missing_ok=True)
    return Response(status_code=204)
