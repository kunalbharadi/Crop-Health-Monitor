"""Phase 4 tests: separate crop disease detection, image validation, quality gates, model unavailability & uncertainty."""
from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
import httpx
import numpy as np
from psycopg import sql
import pytest
from rasterio.io import MemoryFile
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app import accounts, main
from app.database import ROOT, connect
from app.disease_detection import (
    MODEL_INPUT_SIZE,
    run_disease_assessment,
    validate_and_preprocess_leaf_image,
)

PASSWORD = "a memorable testing passphrase"
SHAPE = {
    "type": "Polygon",
    "coordinates": [[[75.0, 19.0], [75.002, 19.0], [75.002, 19.002], [75.0, 19.002], [75.0, 19.0]]],
}


def _make_leaf_bytes(
    *,
    fmt: str = "PNG",
    width: int = 160,
    height: int = 160,
    dark: bool = False,
    blurry: bool = False,
    spot: bool = True,
) -> bytes:
    rng = np.random.default_rng(19)
    if dark:
        rgb = np.full((3, height, width), 8, dtype=np.uint8)
    elif blurry:
        # Smooth constant/gradual image with near-zero Laplacian variance
        grad = np.linspace(110, 118, width, dtype=np.uint8)[None, :]
        rgb = np.repeat(np.repeat(grad, height, axis=0)[None, :, :], 3, axis=0)
    else:
        r = rng.integers(35, 70, size=(height, width), dtype=np.uint8)
        g = rng.integers(120, 185, size=(height, width), dtype=np.uint8)
        b = rng.integers(30, 60, size=(height, width), dtype=np.uint8)
        if spot:
            # Add sharp brown/yellow lesion patch so sharpness & spot indicators are realistic
            r[40:90, 50:100] = rng.integers(160, 210, size=(50, 50), dtype=np.uint8)
            g[40:90, 50:100] = rng.integers(95, 130, size=(50, 50), dtype=np.uint8)
            b[40:90, 50:100] = rng.integers(25, 45, size=(50, 50), dtype=np.uint8)
        rgb = np.stack([r, g, b], axis=0)

    driver = "JPEG" if fmt.upper() in {"JPG", "JPEG"} else "PNG"
    with MemoryFile() as mf:
        with mf.open(driver=driver, height=height, width=width, count=3, dtype="uint8") as dst:
            dst.write(rgb)
        return mf.read()


@pytest.fixture
def database(monkeypatch, tmp_path):
    name = "monitor_p4dis_" + uuid4().hex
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
            monkeypatch.setenv("CHM_DISEASE_MODEL_DIR", str(tmp_path / "empty_models"))
            monkeypatch.setenv("CHM_DISEASE_DATA_DIR", str(tmp_path / "empty_datasets"))
            monkeypatch.setenv("KINDWISE_API_KEY", "")
            accounts.attempts.clear()
            yield name
            engine.dispose()
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


class Client:
    def __init__(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app),
            base_url="http://127.0.0.1:5174",
            headers={"origin": "http://127.0.0.1:5174"},
        )

    def request(self, method, url, **kwargs):
        return asyncio.run(self.client.request(method, "/api" + url, **kwargs))

    def register(self, name):
        r = self.request("POST", "/auth/register", json={"username": name, "display_name": "Farmer", "password": PASSWORD})
        assert r.status_code == 201, r.text
        self.client.headers["x-csrf-token"] = r.json()["csrf_token"]
        return r


def test_leaf_preprocessing_validation_quality_and_model_uncertainty(tmp_path, monkeypatch):
    valid_png = _make_leaf_bytes(fmt="PNG")
    prep = validate_and_preprocess_leaf_image(valid_png, filename="cotton_leaf.png")
    assert prep.image_format == "PNG"
    assert prep.tensor_chw.shape == (3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert prep.quality_report["quality_ok"] is True
    assert prep.visual_indicators["green_foliage_pct"] > 30.0
    assert prep.visual_indicators["yellow_or_brown_spot_pct"] > 5.0

    # Invalid / small / corrupt uploads raise ValueError
    with pytest.raises(ValueError, match="empty"):
        validate_and_preprocess_leaf_image(b"", filename="empty.png")
    with pytest.raises(ValueError, match="Unsupported"):
        validate_and_preprocess_leaf_image(b"not an image at all", filename="bad.txt")
    with pytest.raises(ValueError, match="too small"):
        validate_and_preprocess_leaf_image(_make_leaf_bytes(width=48, height=48, spot=False), filename="tiny.png")
    with pytest.raises(ValueError, match="corrupted"):
        validate_and_preprocess_leaf_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, filename="corrupt.png")

    # Poor quality images -> quality_ok=False -> inconclusive (never guesses a disease)
    dark_prep = validate_and_preprocess_leaf_image(_make_leaf_bytes(dark=True), filename="dark.png")
    assert dark_prep.quality_report["quality_ok"] is False
    dark_res = run_disease_assessment(preprocessed=dark_prep, crop_type="Cotton", plant_part="leaf")
    assert dark_res["status"] == "inconclusive"
    assert dark_res["prediction_probabilities"] == []
    assert dark_res["expert_verification_required"] is True

    blur_prep = validate_and_preprocess_leaf_image(_make_leaf_bytes(blurry=True), filename="blur.png")
    assert blur_prep.quality_report["quality_ok"] is False

    # Uncertain & unknown model predictions when a validated model IS available
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "ckpt.pt").write_bytes(b"stub")
    (models_dir / "manifest.json").write_text(
        '{"validated": true, "architecture": "efficientnet_b0", "model_version": "eff-v1", "checkpoint_file": "ckpt.pt", "classes": ["Healthy", "Leaf_Spot", "Unknown"]}',
        encoding="utf-8",
    )
    monkeypatch.setenv("CHM_DISEASE_MODEL_DIR", str(models_dir))
    monkeypatch.setattr(
        "app.disease_detection.get_disease_model_status",
        lambda: {
            "model_available": True,
            "status": "ready",
            "active_model": {"architecture": "efficientnet_b0", "model_version": "eff-v1", "classes": ["Healthy", "Leaf_Spot", "Unknown"]},
            "missing_dependencies": [],
            "missing_datasets": [],
            "reason": "Mock ready",
        },
    )

    # Low-confidence prediction (<0.65) -> inconclusive
    monkeypatch.setattr(
        "app.disease_detection._run_validated_model_inference",
        lambda *_a, **_kw: [
            {"label": "Leaf_Spot", "probability": 0.48},
            {"label": "Healthy", "probability": 0.32},
            {"label": "Unknown", "probability": 0.20},
        ],
    )
    uncertain = run_disease_assessment(preprocessed=prep, crop_type="Cotton", plant_part="leaf")
    assert uncertain["status"] == "inconclusive"
    assert "Uncertain" in uncertain["possible_disease"]

    # Unknown top class -> inconclusive
    monkeypatch.setattr(
        "app.disease_detection._run_validated_model_inference",
        lambda *_a, **_kw: [
            {"label": "Unknown", "probability": 0.91},
            {"label": "Healthy", "probability": 0.09},
        ],
    )
    unk = run_disease_assessment(preprocessed=prep, crop_type="Cotton", plant_part="leaf")
    assert unk["status"] == "inconclusive"

    # Confident model score -> predicted (still unconfirmed & requires expert verification)
    monkeypatch.setattr(
        "app.disease_detection._run_validated_model_inference",
        lambda *_a, **_kw: [
            {"label": "Leaf_Spot", "probability": 0.88},
            {"label": "Healthy", "probability": 0.12},
        ],
    )
    pred = run_disease_assessment(preprocessed=prep, crop_type="Cotton", plant_part="leaf")
    assert pred["status"] == "predicted"
    assert pred["expert_verification_required"] is True
    assert "(unconfirmed)" in pred["possible_disease"]


def test_disease_endpoints_persistence_separation_and_isolation(database):
    owner, other = Client(), Client()
    owner.register("p4_owner")
    other.register("p4_other")

    # 1) Model status honestly reports model_unavailable when no checkpoint/torch/datasets exist
    st = owner.request("GET", "/disease/status")
    assert st.status_code == 200, st.text
    st_body = st.json()
    assert st_body["model_available"] is False
    assert st_body["status"] == "model_unavailable"
    assert set(st_body["supported_architectures"]) == {
        "efficientnet_b0", "mobilenet_v3_large", "mobilenet_v3_small", "resnet50"
    }
    assert "efficientnet_b0" in st_body["architecture_comparison"]
    assert "plantvillage" in st_body["dataset_investigation"]
    assert "plantdoc" in st_body["dataset_investigation"]
    assert len(st_body["missing_datasets"]) >= 1

    # 2) Register farm for optional traceable linking
    farm = owner.request(
        "POST",
        "/farms",
        json={"name": "Disease Test Plot", "crop": "Cotton", "sowing_date": "2026-06-15", "boundary": SHAPE},
    ).json()
    farm_id = farm["id"]

    # 3) Invalid uploads return clean 422 errors
    bad_upload = owner.request(
        "POST",
        "/disease/detect",
        files={"image": ("notes.txt", b"hello world", "text/plain")},
        data={"crop_type": "Cotton", "plant_part": "leaf"},
    )
    assert bad_upload.status_code == 422

    bad_part = owner.request(
        "POST",
        "/disease/detect",
        files={"image": ("leaf.jpg", _make_leaf_bytes(fmt="JPEG"), "image/jpeg")},
        data={"crop_type": "Cotton", "plant_part": "root"},
    )
    assert bad_part.status_code == 422

    # 4) Valid JPEG upload linked traceably to farm & Zone A -> persists with model_unavailable (never fabricated)
    jpg_bytes = _make_leaf_bytes(fmt="JPEG")
    resp = owner.request(
        "POST",
        "/disease/detect",
        files={"image": ("leaf_spot.jpg", jpg_bytes, "image/jpeg")},
        data={
            "crop_type": "Cotton",
            "plant_part": "leaf",
            "farm_id": farm_id,
            "zone_label": "Zone A (North-West)",
            "symptoms": "Brown spots on lower leaves",
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["farm_id"] == farm_id
    assert body["zone_label"] == "Zone A (North-West)"
    assert body["image_meta"]["format"] == "JPEG"
    assert body["quality_report"]["quality_ok"] is True
    assert body["prediction_result"]["status"] == "model_unavailable"
    assert body["prediction_result"]["prediction_probabilities"] == []
    assert body["prediction_result"]["traceability"]["separate_from_satellite"] is True

    # Image retrieval & assessment list work for owner, 404 for other user
    aid = body["id"]
    assert owner.request("GET", "/disease/assessments").json()[0]["id"] == aid
    img_r = owner.request("GET", f"/disease/assessments/{aid}/image")
    assert img_r.status_code == 200 and img_r.content == jpg_bytes

    assert other.request("GET", f"/disease/assessments/{aid}/image").status_code == 404
    assert other.request("GET", f"/disease/assessments?farm_id={farm_id}").status_code == 404

    # Strict separation: uploading a leaf photo linked to a farm never creates/mutates satellite zones
    with connect() as conn:
        z_cnt = conn.execute(
            "SELECT count(*) FROM zones z JOIN analyses a ON a.id = z.analysis_id WHERE a.farm_id = %s",
            (farm_id,),
        ).fetchone()[0]
    assert z_cnt == 0

    # Photo-only upload (without user entering crop_type/plant_part/symptoms) succeeds and defaults cleanly
    photo_only = owner.request(
        "POST",
        "/disease/detect",
        files={"image": ("auto_leaf.jpg", jpg_bytes, "image/jpeg")},
    )
    assert photo_only.status_code == 201, photo_only.text
    photo_body = photo_only.json()
    assert photo_body["plant_part"] == "leaf"
    assert photo_body["crop_type"]
    assert owner.request("DELETE", f"/disease/assessments/{photo_body['id']}").status_code == 204

    # Owner can delete saved disease record (and image file), non-owner gets 404
    assert other.request("DELETE", f"/disease/assessments/{aid}").status_code == 404
    assert owner.request("GET", f"/disease/assessments/{aid}/image").status_code == 200

    del_r = owner.request("DELETE", f"/disease/assessments/{aid}")
    assert del_r.status_code == 204
    assert owner.request("GET", "/disease/assessments").json() == []
    assert owner.request("GET", f"/disease/assessments/{aid}/image").status_code == 404
    assert owner.request("DELETE", f"/disease/assessments/{aid}").status_code == 404


def test_training_script_group_split_prevents_leakage():
    import importlib.util

    script_path = ROOT / "scripts" / "train_disease_model.py"
    spec = importlib.util.spec_from_file_location("train_disease_model", script_path)
    assert spec is not None and spec.loader is not None
    tdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdm)

    records = [
        (Path("/ds/Blight/plant1.jpg"), "Blight"),
        (Path("/ds/Blight/plant1_flip.jpg"), "Blight"),
        (Path("/ds/Blight/plant1_aug2.jpg"), "Blight"),
        (Path("/ds/Blight/plant2.jpg"), "Blight"),
        (Path("/ds/Blight/plant3.jpg"), "Blight"),
        (Path("/ds/Healthy/plant4.jpg"), "Healthy"),
        (Path("/ds/Healthy/plant4_rot90.jpg"), "Healthy"),
        (Path("/ds/Healthy/plant5.jpg"), "Healthy"),
        (Path("/ds/Healthy/plant6.jpg"), "Healthy"),
    ]
    tr, va, te = tdm.group_split_records(records, seed=7)
    tr_g = {tdm.extract_plant_group_id(p) for p, _ in tr}
    va_g = {tdm.extract_plant_group_id(p) for p, _ in va}
    te_g = {tdm.extract_plant_group_id(p) for p, _ in te}
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)

    metrics = tdm.compute_classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["Healthy", "Blight"])
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert len(metrics["confusion_matrix"]) == 2


def test_kindwise_crop_health_integration_and_fallbacks(monkeypatch, tmp_path):
    import json
    from app.disease_detection import get_disease_model_status

    fake_secret = "kw_test_secret_do_not_leak_98765"
    monkeypatch.setenv("CHM_DISEASE_MODEL_DIR", str(tmp_path / "empty_models"))
    monkeypatch.setenv("CHM_DISEASE_DATA_DIR", str(tmp_path / "empty_datasets"))
    monkeypatch.setenv("KINDWISE_API_KEY", fake_secret)
    monkeypatch.setenv("KINDWISE_API_URL", "https://crop.kindwise.com/api/v1/identification")

    status = get_disease_model_status()
    assert status["model_available"] is True
    assert status["status"] == "ready"
    assert status["provider"] == "kindwise_cloud"
    assert status["kindwise_configured"] is True
    assert fake_secret not in json.dumps(status)

    leaf_bytes = _make_leaf_bytes(fmt="JPEG", width=180, height=180)
    pre = validate_and_preprocess_leaf_image(leaf_bytes, filename="cotton_spot.jpg")

    captured_requests: list[httpx.Request] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "model_version": "crop_health_1.1",
                "result": {
                    "is_plant": {"probability": 0.98},
                    "crop": {"suggestions": [{"name": "Gossypium hirsutum (Cotton)", "probability": 0.89}]},
                    "disease": {
                        "suggestions": [
                            {
                                "name": "Bacterial Leaf Blight",
                                "probability": 0.82,
                                "similar_images": [
                                    {"url_small": "https://crop.kindwise.com/ref/blight_1.jpg", "similarity": 0.81, "citation": "Ref A"},
                                    {"url_small": "http://insecure.example.com/bad.jpg", "similarity": 0.50},
                                ],
                                "details": {
                                    "cause": "Xanthomonas citri pv. malvacearum",
                                    "description": "Angular water-soaked spots on foliage.",
                                    "treatment": {
                                        "prevention": ["Remove severely infected lower leaves and improve field drainage."],
                                        "chemical": ["Copper oxychloride 50% WP @ 2.5g/L"],
                                    },
                                },
                            },
                            {"name": "Alternaria Leaf Spot", "probability": 0.14},
                        ]
                    },
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as mock_client:
        res = run_disease_assessment(
            preprocessed=pre,
            crop_type="Cotton",
            plant_part="leaf",
            symptoms="Angular brown lesions",
            farm_name="Demo Plot",
            zone_label="Zone A",
            raw_bytes=leaf_bytes,
            latitude=19.001,
            longitude=75.001,
            kindwise_client=mock_client,
        )

    assert len(captured_requests) == 1
    assert captured_requests[0].headers.get("Api-Key") == fake_secret
    req_json = json.loads(captured_requests[0].content.decode("utf-8"))
    assert req_json["images"][0].startswith("data:image/jpeg;base64,")
    assert req_json["latitude"] == pytest.approx(19.001, abs=1e-4)
    assert req_json["longitude"] == pytest.approx(75.001, abs=1e-4)

    assert res["status"] == "predicted"
    assert "(unconfirmed)" in res["possible_disease"]
    assert "Bacterial Leaf Blight" in res["possible_disease"]
    assert res["confidence"] == pytest.approx(0.82)
    assert res["expert_verification_required"] is True
    assert res["traceability"]["separate_from_satellite"] is True
    assert res["model_info"]["provider"] == "kindwise_cloud"
    # Never prescribe chemical dosage strings from external API directly
    assert "2.5g/L" not in json.dumps(res)
    assert fake_secret not in json.dumps(res)
    # Prevention tip appears cleanly without repetitive prefix; only HTTPS reference photos are kept
    assert any("Practice crop rotation" in s or "Remove severely infected lower leaves" in s for s in res["suggested_next_steps"])
    assert all("Field check (" not in s for s in res["suggested_next_steps"])
    assert len(res["reference_images"]) == 1
    assert res["reference_images"][0]["url"] == "https://crop.kindwise.com/ref/blight_1.jpg"

    # Auto-detected crop mode (no user-entered crop_type) reads plant/crop directly from Kindwise
    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as mock_client:
        auto_res = run_disease_assessment(
            preprocessed=pre,
            crop_type="Auto-detected",
            plant_part="leaf",
            raw_bytes=leaf_bytes,
            kindwise_client=mock_client,
        )
    assert auto_res["detected_crop_name"] == "Gossypium hirsutum (Cotton)"
    assert auto_res["crop_identified"] == "Gossypium hirsutum (Cotton) (89%)"

    # Low-probability Kindwise crop suggestion (e.g. heavily lesioned leaf at 1.7%) still surfaces honestly
    def low_crop_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model_version": "crop_health_1.1",
                "result": {
                    "is_plant": {"probability": 0.94},
                    "crop": {
                        "suggestions": [
                            {"name": "cotton", "scientific_name": "Gossypium barbadense", "probability": 0.0174}
                        ]
                    },
                    "disease": {"suggestions": [{"name": "anthracnose", "probability": 0.27}]},
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(low_crop_handler)) as mock_client:
        low_crop_res = run_disease_assessment(
            preprocessed=pre,
            crop_type="Auto-detected",
            plant_part="leaf",
            raw_bytes=leaf_bytes,
            kindwise_client=mock_client,
        )
    assert low_crop_res["detected_crop_name"] == "Cotton"
    assert low_crop_res["crop_identified"] == "Possible: Cotton (Gossypium barbadense) (low match · 2%)"

    # Low-confidence response -> honest inconclusive
    def low_conf_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model_version": "crop_health_1.1",
                "result": {
                    "is_plant": {"probability": 0.91},
                    "crop": {"suggestions": []},
                    "disease": {"suggestions": [{"name": "Leaf Rust", "probability": 0.42}]},
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(low_conf_handler)) as mock_client:
        uncertain_res = run_disease_assessment(
            preprocessed=pre,
            crop_type="Wheat",
            plant_part="leaf",
            raw_bytes=leaf_bytes,
            kindwise_client=mock_client,
        )
    assert uncertain_res["status"] == "inconclusive"
    assert uncertain_res["confidence_label"] == "low_uncertain"

    # Poor quality image -> blocked locally before calling Kindwise API
    dark_bytes = _make_leaf_bytes(dark=True)
    dark_pre = validate_and_preprocess_leaf_image(dark_bytes, filename="dark.png")
    called_on_dark = False

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called_on_dark
        called_on_dark = True
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(fail_if_called)) as mock_client:
        dark_res = run_disease_assessment(
            preprocessed=dark_pre,
            crop_type="Wheat",
            plant_part="leaf",
            raw_bytes=dark_bytes,
            kindwise_client=mock_client,
        )
    assert called_on_dark is False
    assert dark_res["status"] == "inconclusive"

    # Auth failure (401) -> safe model_unavailable fallback with zero secret leakage
    def auth_fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Invalid key"})

    with httpx.Client(transport=httpx.MockTransport(auth_fail_handler)) as mock_client:
        fail_res = run_disease_assessment(
            preprocessed=pre,
            crop_type="Cotton",
            plant_part="leaf",
            raw_bytes=leaf_bytes,
            kindwise_client=mock_client,
        )
    assert fail_res["status"] == "model_unavailable"
    assert "authentication failed" in fail_res["uncertainty_info"].lower()
    assert fake_secret not in json.dumps(fail_res)

    # Timeout -> safe model_unavailable fallback
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(timeout_handler)) as mock_client:
        timeout_res = run_disease_assessment(
            preprocessed=pre,
            crop_type="Cotton",
            plant_part="leaf",
            raw_bytes=leaf_bytes,
            kindwise_client=mock_client,
        )
    assert timeout_res["status"] == "model_unavailable"
    assert "timed out" in timeout_res["uncertainty_info"].lower()
    assert fake_secret not in json.dumps(timeout_res)
