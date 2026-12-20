"""Separate leaf-photo crop disease detection pipeline (Phase 4 / Spec Section 7).

Strictly separated from satellite-based farm zone analysis. Never fabricates disease
predictions or diagnostic accuracy when a validated model or image quality is lacking.
"""
from __future__ import annotations

from dataclasses import dataclass
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile

from app.database import Settings

MAX_DISEASE_IMAGE_BYTES = 10 * 1024 * 1024
MIN_IMAGE_WIDTH = 96
MIN_IMAGE_HEIGHT = 96
MAX_IMAGE_WIDTH = 8000
MAX_IMAGE_HEIGHT = 8000
MODEL_INPUT_SIZE = 224

SUPPORTED_ARCHITECTURES = ("efficientnet_b0", "mobilenet_v3_large", "mobilenet_v3_small", "resnet50")
ALLOWED_PLANT_PARTS = ("leaf", "stem", "fruit_pod", "whole_plant")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Quality thresholds
MIN_BRIGHTNESS = 28.0
MAX_BRIGHTNESS = 232.0
MIN_BLUR_LAPLACIAN_VAR = 25.0
MIN_CONTRAST_STD = 6.0
MIN_PREDICTION_CONFIDENCE = 0.65


@dataclass(frozen=True)
class PreprocessedLeafImage:
    """Validated, quality-checked, and model-ready preprocessed leaf image."""

    image_format: str
    ext: str
    width: int
    height: int
    channels: int
    size_bytes: int
    sha256: str
    tensor_chw: np.ndarray  # float32 (3, 224, 224), normalized
    visual_indicators: dict[str, float]
    quality_report: dict[str, Any]


def _detect_magic_format(raw_bytes: bytes) -> tuple[str, str] | None:
    if len(raw_bytes) < 12:
        return None
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG", ".png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG", ".jpg"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "WEBP", ".webp"
    return None


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute 2D discrete Laplacian variance to detect severely blurred photos."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def validate_and_preprocess_leaf_image(
    raw_bytes: bytes,
    filename: str = "leaf.jpg",
) -> PreprocessedLeafImage:
    """Validate format, size, resolution, corruption, and image quality; return normalized (3,224,224) tensor."""
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")
    if len(raw_bytes) > MAX_DISEASE_IMAGE_BYTES:
        raise ValueError("Uploaded image exceeds the 10 MB limit. Please upload a smaller leaf photo.")

    magic = _detect_magic_format(raw_bytes)
    if magic is None:
        raise ValueError(
            f"Unsupported or invalid image file '{filename}'. Please upload a valid JPEG, PNG, or WEBP photograph."
        )
    expected_fmt, ext = magic

    try:
        with MemoryFile(raw_bytes) as mf:
            with mf.open() as src:
                driver = (src.driver or "").upper()
                if driver not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError(f"Unsupported image format ({driver or 'unknown'}). Use JPEG, PNG, or WEBP.")
                w, h, bands = int(src.width), int(src.height), int(src.count)
                if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
                    raise ValueError(
                        f"Image resolution ({w}×{h}) is too small. Upload a clear close-up at least {MIN_IMAGE_WIDTH}×{MIN_IMAGE_HEIGHT} pixels."
                    )
                if w > MAX_IMAGE_WIDTH or h > MAX_IMAGE_HEIGHT:
                    raise ValueError(
                        f"Image resolution ({w}×{h}) exceeds maximum supported dimensions ({MAX_IMAGE_WIDTH}×{MAX_IMAGE_HEIGHT})."
                    )
                if bands < 1:
                    raise ValueError("Uploaded image has no pixel bands.")

                # Decode full/bounded resolution for quality metrics and 224x224 for CNN input
                q_scale = max(w / 512.0, h / 512.0, 1.0)
                qw = max(32, int(round(w / q_scale)))
                qh = max(32, int(round(h / q_scale)))
                q_arr = src.read(out_shape=(bands, qh, qw), resampling=Resampling.bilinear).astype(np.float32)
                m_arr = src.read(
                    out_shape=(bands, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
                    resampling=Resampling.bilinear,
                ).astype(np.float32)
    except ValueError:
        raise
    except rasterio.errors.RasterioError as exc:
        raise ValueError("Uploaded image appears corrupted or unreadable. Please try another photograph.") from exc
    except Exception as exc:
        raise ValueError("Could not decode uploaded photograph.") from exc

    def _to_rgb(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] == 1:
            return np.repeat(arr, 3, axis=0)
        return arr[:3]

    rgb_q = np.clip(_to_rgb(q_arr), 0.0, 255.0)
    rgb_m = np.clip(_to_rgb(m_arr), 0.0, 255.0)

    r, g, b = rgb_q[0], rgb_q[1], rgb_q[2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    blur_var = _laplacian_variance(gray)

    # Simple non-diagnostic surface color indicators on the uploaded photo
    denom = np.maximum(r + g + b, 1.0)
    exg = (2.0 * g - r - b) / denom
    green_fraction = float(np.mean((g > r) & (g > b) & (exg > 0.05)))
    yellow_brown_fraction = float(np.mean((r >= g * 0.85) & (r > b * 1.15) & (gray > 40.0) & (gray < 230.0)))

    warnings: list[str] = []
    blocking_issues: list[str] = []
    if mean_brightness < MIN_BRIGHTNESS:
        blocking_issues.append("Image is too dark to inspect leaf surface details.")
    elif mean_brightness > MAX_BRIGHTNESS:
        blocking_issues.append("Image is overexposed / washed out.")

    if contrast_std < MIN_CONTRAST_STD:
        blocking_issues.append("Image lacks detail (nearly uniform or blank frame).")
    elif blur_var < MIN_BLUR_LAPLACIAN_VAR:
        blocking_issues.append("Image appears blurry; hold the camera steady and refocus on the leaf.")

    if green_fraction < 0.03 and yellow_brown_fraction < 0.03:
        warnings.append("Very little plant foliage color was detected in the frame; make sure the leaf fills most of the photo.")

    quality_ok = len(blocking_issues) == 0
    quality_report = {
        "quality_ok": quality_ok,
        "mean_brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "blur_laplacian_var": round(blur_var, 2),
        "foliage_green_pct": round(green_fraction * 100.0, 2),
        "yellow_brown_pct": round(yellow_brown_fraction * 100.0, 2),
        "blocking_issues": blocking_issues,
        "warnings": warnings,
    }

    visual_indicators = {
        "green_foliage_pct": round(green_fraction * 100.0, 2),
        "yellow_or_brown_spot_pct": round(yellow_brown_fraction * 100.0, 2),
        "mean_brightness": round(mean_brightness, 1),
        "sharpness_score": round(blur_var, 1),
    }

    # Normalize to (3, 224, 224) float32 tensor with ImageNet statistics
    tensor = (rgb_m / 255.0 - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]

    return PreprocessedLeafImage(
        image_format=expected_fmt,
        ext=ext,
        width=w,
        height=h,
        channels=bands,
        size_bytes=len(raw_bytes),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        tensor_chw=tensor.astype(np.float32),
        visual_indicators=visual_indicators,
        quality_report=quality_report,
    )


def _models_dir() -> Path:
    override = os.getenv("CHM_DISEASE_MODEL_DIR")
    if override and override.strip():
        return Path(override).resolve()
    return Settings().data_dir.resolve() / "disease_models"


def _datasets_dir() -> Path:
    override = os.getenv("CHM_DISEASE_DATA_DIR")
    if override and override.strip():
        return Path(override).resolve()
    return Settings().data_dir.resolve() / "disease_datasets"


def inspect_disease_datasets() -> dict[str, Any]:
    """Check whether PlantVillage, PlantDoc, or local Indian crop datasets are present locally."""
    root = _datasets_dir()
    expected = {
        "plantvillage": root / "plantvillage",
        "plantdoc": root / "plantdoc",
        "indian_crop_field": root / "indian_crop_field",
    }
    found: dict[str, Any] = {}
    missing: list[str] = []
    for key, path in expected.items():
        if path.exists() and any(path.iterdir()):
            found[key] = {"available": True, "path": str(path)}
        else:
            found[key] = {"available": False, "path": str(path)}
            missing.append(key)
    return {
        "datasets_root": str(root),
        "datasets": found,
        "missing_datasets": missing,
        "any_dataset_available": len(missing) < len(expected),
    }


class KindwiseServiceError(RuntimeError):
    """Non-secret error raised when Kindwise Crop.health request fails."""


def _get_kindwise_config() -> tuple[str | None, str, float]:
    """Read Kindwise settings cleanly from environment/.env without exposing secrets."""
    settings = Settings()
    raw_key = settings.kindwise_api_key.get_secret_value().strip() if settings.kindwise_api_key else ""
    return (raw_key or None), settings.kindwise_api_url.strip(), float(settings.kindwise_timeout_s)


def get_disease_model_status() -> dict[str, Any]:
    """Report genuine model availability, missing dependencies/datasets, and validation status."""
    torch_ok = importlib.util.find_spec("torch") is not None
    tv_ok = importlib.util.find_spec("torchvision") is not None
    pil_ok = importlib.util.find_spec("PIL") is not None

    missing_deps = [
        pkg for pkg, ok in [("torch", torch_ok), ("torchvision", tv_ok), ("PIL", pil_ok)] if not ok
    ]
    ds_info = inspect_disease_datasets()

    models_root = _models_dir()
    manifest_path = models_root / "manifest.json"
    manifest: dict[str, Any] | None = None
    checkpoint_valid = False
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            ckpt_rel = loaded.get("checkpoint_file")
            ckpt_path = (models_root / ckpt_rel) if ckpt_rel else None
            if (
                loaded.get("validated") is True
                and loaded.get("architecture") in SUPPORTED_ARCHITECTURES
                and isinstance(loaded.get("classes"), list)
                and len(loaded["classes"]) >= 2
                and ckpt_path is not None
                and ckpt_path.exists()
            ):
                manifest = loaded
                checkpoint_valid = True
        except Exception:
            manifest = None

    local_model_available = bool(torch_ok and tv_ok and checkpoint_valid)
    kindwise_key, _, _ = _get_kindwise_config()
    kindwise_configured = kindwise_key is not None
    model_available = local_model_available or kindwise_configured

    if local_model_available and manifest is not None:
        provider = "local_pytorch"
        active_model: dict[str, Any] | None = {
            "architecture": manifest["architecture"],
            "model_version": manifest.get("model_version"),
            "classes": manifest["classes"],
            "validation_metrics": manifest.get("validation_metrics"),
            "trained_on": manifest.get("trained_on"),
        }
        reason = (
            f"Validated local {manifest['architecture']} model ({manifest.get('model_version', 'v1')}) ready "
            f"with {len(manifest['classes'])} classes."
        )
    elif kindwise_configured:
        provider = "kindwise_cloud"
        active_model = {
            "architecture": "kindwise_crop_health",
            "model_version": "crop.health/api/v1",
            "classes": ["Kindwise Crop.health multi-crop & disease taxonomy"],
            "validation_metrics": None,
            "trained_on": "Kindwise Crop.health cloud API (verify outputs locally with KVK/agronomist)",
        }
        reason = (
            "Kindwise Crop.health API key is configured on the backend. Clear leaf photographs will be "
            "analyzed via Crop.health as unconfirmed decision support."
        )
    elif not checkpoint_valid:
        provider = "unavailable"
        active_model = None
        reason = (
            "No trained local disease checkpoint or Kindwise Crop.health API key is configured yet. "
            "Set KINDWISE_API_KEY in .env or deploy a validated local checkpoint; image quality checks remain active."
        )
    else:
        provider = "unavailable"
        active_model = None
        reason = (
            f"Trained local checkpoint exists, but required deep-learning packages ({', '.join(missing_deps)}) are not installed "
            "and KINDWISE_API_KEY is not configured."
        )

    return {
        "model_available": model_available,
        "status": "ready" if model_available else "model_unavailable",
        "provider": provider,
        "kindwise_configured": kindwise_configured,
        "supported_architectures": list(SUPPORTED_ARCHITECTURES),
        "architecture_comparison": {
            "efficientnet_b0": "Recommended primary candidate (~5.3M params): strong accuracy-to-CPU tradeoff for leaf lesions.",
            "mobilenet_v3_large": "Fast CPU/edge candidate (~5.4M params): low latency for laptop/field deployment.",
            "mobilenet_v3_small": "Ultra-lightweight MobileNetV3 variant (~2.5M params) for constrained devices.",
            "resnet50": "Optional heavier benchmark (~25.6M params) for accuracy baseline comparison.",
        },
        "dataset_investigation": {
            "plantvillage": "Controlled lab leaf photos on uniform backgrounds; useful for pretraining, does NOT reflect field lighting/clutter.",
            "plantdoc": "Real-world unconstrained leaf photos; higher domain shift and background noise.",
            "indian_crop_field": "Locally collected Indian field photographs; required to validate real-field generalization before deployment.",
            "leakage_policy": "Strict plant-group splitting required so augmented/same-plant images never cross train/val/test splits.",
        },
        "active_model": active_model,
        "missing_dependencies": missing_deps,
        "missing_datasets": ds_info["missing_datasets"],
        "datasets": ds_info["datasets"],
        "separation_policy": (
            "Disease detection analyzes uploaded plant photographs separately from satellite farm-zone alerts. "
            "Possible predictions are never treated as confirmed diagnoses or applied across whole farm zones."
        ),
        "reason": reason,
    }


def _run_validated_model_inference(
    tensor_chw: np.ndarray,
    manifest: dict[str, Any],
    models_root: Path,
) -> list[dict[str, Any]]:
    """Run PyTorch model inference ONLY when torch/torchvision and a validated checkpoint exist."""
    import torch  # type: ignore
    from torchvision import models  # type: ignore

    arch = manifest["architecture"]
    classes: list[str] = list(manifest["classes"])
    num_classes = len(classes)

    if arch == "efficientnet_b0":
        net = models.efficientnet_b0(weights=None)
        net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        net = models.mobilenet_v3_large(weights=None)
        net.classifier[3] = torch.nn.Linear(net.classifier[3].in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        net = models.mobilenet_v3_small(weights=None)
        net.classifier[3] = torch.nn.Linear(net.classifier[3].in_features, num_classes)
    elif arch == "resnet50":
        net = models.resnet50(weights=None)
        net.fc = torch.nn.Linear(net.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model architecture: {arch}")

    ckpt_path = models_root / str(manifest["checkpoint_file"])
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()

    with torch.no_grad():
        x = torch.from_numpy(tensor_chw[None, ...])
        logits = net(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    ranked = sorted(
        [
            {"label": classes[i], "probability": round(float(probs[i]), 4)}
            for i in range(num_classes)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )
    return ranked[:5]


def _query_kindwise_crop_health(
    *,
    raw_bytes: bytes,
    ext: str,
    api_key: str,
    api_url: str,
    timeout_s: float,
    latitude: float | None = None,
    longitude: float | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Call Kindwise Crop.health identification endpoint cleanly without leaking the API key."""
    mime = {
        ".jpg": "image/jpeg",
        "jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        "jpeg": "image/jpeg",
        ".png": "image/png",
        "png": "image/png",
        ".webp": "image/webp",
        "webp": "image/webp",
    }.get(ext.lower(), "image/jpeg")
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    payload: dict[str, Any] = {
        "images": [f"data:{mime};base64,{encoded}"],
        "similar_images": True,
    }
    if latitude is not None and longitude is not None:
        payload["latitude"] = round(float(latitude), 5)
        payload["longitude"] = round(float(longitude), 5)

    headers = {
        "Content-Type": "application/json",
        "Api-Key": api_key,
    }
    params = {"details": "cause,common_names,description,treatment,symptoms"}

    try:
        if client is not None:
            resp = client.post(api_url, params=params, json=payload, headers=headers, timeout=timeout_s)
        else:
            with httpx.Client(timeout=timeout_s) as own_client:
                resp = own_client.post(api_url, params=params, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        raise KindwiseServiceError("Kindwise Crop.health API request timed out.") from exc
    except httpx.HTTPError as exc:
        raise KindwiseServiceError("Unable to reach Kindwise Crop.health API.") from exc

    if resp.status_code in (401, 403):
        raise KindwiseServiceError("Kindwise Crop.health authentication failed; check KINDWISE_API_KEY in .env.")
    if resp.status_code == 429:
        raise KindwiseServiceError("Kindwise Crop.health API rate limit or credit quota exceeded.")
    if resp.status_code >= 400:
        raise KindwiseServiceError(f"Kindwise Crop.health API returned HTTP {resp.status_code}.")

    try:
        data = resp.json()
    except ValueError as exc:
        raise KindwiseServiceError("Kindwise Crop.health returned an invalid JSON payload.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("result"), dict):
        raise KindwiseServiceError("Kindwise Crop.health response missed expected result structure.")
    return data


def _is_auto_crop_label(crop_type: str | None) -> bool:
    val = (crop_type or "").strip().lower()
    return val in {"", "auto", "auto-detect", "auto-detected", "unknown"}


def _format_kindwise_assessment(
    *,
    data: dict[str, Any],
    crop_type: str,
    plant_part: str,
    base_causes: list[str],
    ind: dict[str, float],
    farm_name: str | None,
    zone_label: str | None,
) -> dict[str, Any]:
    """Map Kindwise Crop.health JSON suggestions into our unconfirmed decision-support schema."""
    result = data.get("result") or {}
    is_plant_prob = (result.get("is_plant") or {}).get("probability")
    crop_suggestions = (result.get("crop") or {}).get("suggestions") or []
    disease_suggestions = (result.get("disease") or {}).get("suggestions") or []

    auto_crop = _is_auto_crop_label(crop_type)
    crop_identified = "Unidentified plant / crop" if auto_crop else crop_type
    detected_crop_name: str | None = None
    if crop_suggestions:
        top_crop = crop_suggestions[0]
        c_name_raw = str(top_crop.get("name") or "").strip()
        sci_name = str(top_crop.get("scientific_name") or "").strip()
        c_prob = float(top_crop.get("probability") or 0.0)
        if c_name_raw:
            c_name = c_name_raw[:1].upper() + c_name_raw[1:]
            detected_crop_name = c_name
            display_name = (
                f"{c_name} ({sci_name})"
                if sci_name and sci_name.lower() not in c_name.lower()
                else c_name
            )
            pct = max(1, round(c_prob * 100)) if c_prob > 0 else 0
            if c_prob >= 0.20:
                crop_identified = (
                    f"{display_name} ({pct}%)"
                    if auto_crop
                    else f"{crop_type} (visual match: {display_name} {pct}%)"
                )
            else:
                crop_identified = (
                    f"Possible: {display_name} (low match · {pct}%)"
                    if auto_crop
                    else f"{crop_type} (weak visual match: {display_name} {pct}%)"
                )

    traceability = {
        "farm_name": farm_name,
        "zone_label": zone_label,
        "separate_from_satellite": True,
    }
    model_info = {
        "status": "ready",
        "provider": "kindwise_cloud",
        "architecture": "kindwise_crop_health",
        "model_version": str(data.get("model_version") or "crop.health/api/v1"),
    }

    if is_plant_prob is not None and float(is_plant_prob) < 0.5:
        return {
            "status": "inconclusive",
            "crop_identified": "Not clearly a plant / leaf" if auto_crop else crop_identified,
            "detected_crop_name": detected_crop_name,
            "plant_part": plant_part,
            "possible_disease": "Inconclusive — image does not clearly show plant tissue",
            "prediction_probabilities": [],
            "confidence": round(float(is_plant_prob), 4),
            "confidence_label": "low_uncertain",
            "uncertainty_info": "Crop.health could not confirm a clear crop plant or leaf subject in this photograph.",
            "visual_indicators": ind,
            "possible_causes": base_causes,
            "suggested_next_steps": [
                "Retake a sharp close-up photograph showing the affected leaf or plant part against a simple background.",
                "Verify symptoms across 5–10 plants and consult a local agronomist or KVK before treatment.",
            ],
            "expert_verification_required": True,
            "expert_verification_note": "Treat this output as decision support only; verify with a local agronomist before treatment.",
            "traceability": traceability,
            "model_info": model_info,
        }

    ranked = sorted(
        [
            {
                "label": str(item.get("name") or "Unknown"),
                "probability": round(float(item.get("probability") or 0.0), 4),
            }
            for item in disease_suggestions
            if item.get("name")
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )[:5]

    if not ranked:
        return {
            "status": "inconclusive",
            "crop_identified": crop_identified,
            "plant_part": plant_part,
            "possible_disease": "Inconclusive — no clear disease candidate returned",
            "prediction_probabilities": [],
            "confidence": None,
            "confidence_label": "inconclusive",
            "uncertainty_info": "Kindwise Crop.health did not return any disease candidate with usable confidence.",
            "visual_indicators": ind,
            "possible_causes": base_causes,
            "suggested_next_steps": [
                "Inspect both sides of affected leaves and retake a close-up photo in diffuse daylight if symptoms persist.",
                "Obtain local agricultural expert verification before applying any pesticide or fertilizer dosage.",
            ],
            "expert_verification_required": True,
            "expert_verification_note": "Treat this output as decision support only; verify with a local agronomist before treatment.",
            "traceability": traceability,
            "model_info": model_info,
        }

    top = ranked[0]
    top_prob = float(top["probability"])
    is_unknown = top["label"].lower() in {"unknown", "background", "other"} or top_prob < MIN_PREDICTION_CONFIDENCE

    causes = list(base_causes)
    next_steps: list[str] = []
    top_raw = next(
        (s for s in disease_suggestions if str(s.get("name") or "") == top["label"]),
        disease_suggestions[0],
    )
    details = top_raw.get("details") if isinstance(top_raw.get("details"), dict) else {}
    if details.get("cause"):
        causes.insert(0, f"Possible causal agent (unconfirmed): {str(details['cause']).strip()}")
    if details.get("description"):
        causes.append(str(details["description"]).strip())
    if details.get("symptoms"):
        sym_val = details["symptoms"]
        if isinstance(sym_val, dict):
            joined = "; ".join(f"{k}: {v}" for k, v in sym_val.items() if v)
            if joined:
                causes.append(f"Typical symptoms: {joined}")
        elif isinstance(sym_val, str) and sym_val.strip():
            causes.append(f"Typical symptoms: {sym_val.strip()}")

    treatment = details.get("treatment") if isinstance(details.get("treatment"), dict) else {}
    for key in ("prevention", "biological"):
        entries = treatment.get(key)
        if isinstance(entries, list):
            for entry in entries[:2]:
                if isinstance(entry, str) and entry.strip():
                    next_steps.append(entry.strip())
    if treatment.get("chemical"):
        next_steps.append(
            "Chemical options are withheld from automated advice — consult a local KVK or agronomist for locally approved products and safe dosages."
        )
    next_steps.extend(
        [
            "Inspect 5–10 additional plants in the same area to see if similar symptoms appear consistently.",
            "Obtain local agricultural expert verification before applying any pesticide or fertilizer dosage.",
        ]
    )

    ref_images: list[dict[str, Any]] = []
    raw_sim = top_raw.get("similar_images")
    if isinstance(raw_sim, list):
        for sim in raw_sim:
            if not isinstance(sim, dict):
                continue
            img_url = str(sim.get("url_small") or sim.get("url") or "").strip()
            if not img_url.startswith("https://"):
                continue
            sim_val = sim.get("similarity")
            ref_images.append(
                {
                    "url": img_url,
                    "similarity": round(float(sim_val), 3) if isinstance(sim_val, (int, float)) else None,
                    "citation": str(sim.get("citation")).strip() if sim.get("citation") else None,
                }
            )
            if len(ref_images) >= 3:
                break

    return {
        "status": "inconclusive" if is_unknown else "predicted",
        "crop_identified": crop_identified,
        "detected_crop_name": detected_crop_name,
        "plant_part": plant_part,
        "possible_disease": (
            f"Uncertain / unknown pattern (top candidate: {top['label']})"
            if is_unknown
            else f"Possible: {top['label']} (unconfirmed)"
        ),
        "prediction_probabilities": ranked,
        "confidence": round(top_prob, 4),
        "confidence_label": "low_uncertain" if is_unknown else ("moderate" if top_prob < 0.85 else "high_model_score"),
        "uncertainty_info": (
            f"Visual match confidence ({round(top_prob * 100)}%) is below the {round(MIN_PREDICTION_CONFIDENCE * 100)}% reliability cutoff or matched an unknown pattern; treat as inconclusive."
            if is_unknown
            else "Visual match scores reflect similarity to reference photos and are NOT guaranteed diagnostic accuracy in open field conditions."
        ),
        "visual_indicators": ind,
        "possible_causes": causes,
        "suggested_next_steps": next_steps,
        "reference_images": ref_images,
        "expert_verification_required": True,
        "expert_verification_note": "Treat this output as decision support only; verify with a local agronomist or KVK before treatment.",
        "traceability": traceability,
        "model_info": model_info,
    }


def run_disease_assessment(
    *,
    preprocessed: PreprocessedLeafImage,
    crop_type: str,
    plant_part: str,
    symptoms: str | None = None,
    farm_name: str | None = None,
    zone_label: str | None = None,
    raw_bytes: bytes | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    kindwise_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Produce a grounded, non-fabricated disease assessment result from image checks, local checkpoint, or Kindwise Crop.health."""
    model_status = get_disease_model_status()
    q = preprocessed.quality_report
    ind = preprocessed.visual_indicators

    base_causes = [
        "Visible leaf spots, yellowing, or lesions can stem from fungal/bacterial infections, pests, nutrient imbalance, or moisture stress.",
        "Controlled dataset patterns do not always match real field lighting, dust, or mixed symptoms.",
    ]
    if symptoms and symptoms.strip():
        base_causes.insert(0, f"Reported symptom context: \"{symptoms.strip()}\"")

    # 1) Poor image quality -> always inconclusive, do not guess or send to cloud API
    display_crop = "Plant / leaf photo" if _is_auto_crop_label(crop_type) else crop_type
    if not q["quality_ok"]:
        return {
            "status": "inconclusive",
            "crop_identified": display_crop,
            "plant_part": plant_part,
            "possible_disease": "Inconclusive — image quality too low to classify",
            "prediction_probabilities": [],
            "confidence": None,
            "confidence_label": "inconclusive",
            "uncertainty_info": " ".join(q["blocking_issues"]) + " Retake a clear, well-lit close-up photo.",
            "visual_indicators": ind,
            "possible_causes": base_causes,
            "suggested_next_steps": [
                "Retake the photograph in diffuse daylight with the affected leaf filling the frame and in sharp focus.",
                "Do not apply pesticides or fertilizers based on an unclear image; verify symptoms on 5–10 nearby plants.",
            ],
            "expert_verification_required": True,
            "expert_verification_note": "Always confirm suspected crop disease with a local agronomist or Krishi Vigyan Kendra (KVK) before chemical treatment.",
            "traceability": {
                "farm_name": farm_name,
                "zone_label": zone_label,
                "separate_from_satellite": True,
            },
            "model_info": {
                "status": model_status["status"],
                "provider": model_status.get("provider", "unavailable"),
                "architecture": None,
                "model_version": None,
            },
        }

    provider = model_status.get("provider") or ("local_pytorch" if model_status.get("model_available") else "unavailable")

    # 2) Validated local PyTorch checkpoint (takes precedence when deployed)
    if provider == "local_pytorch" and model_status.get("active_model") is not None:
        models_root = _models_dir()
        manifest = json.loads((models_root / "manifest.json").read_text(encoding="utf-8"))
        ranked = _run_validated_model_inference(preprocessed.tensor_chw, manifest, models_root)
        top = ranked[0]
        top_prob = float(top["probability"])
        is_unknown = top["label"].lower() in {"unknown", "background", "other"} or top_prob < MIN_PREDICTION_CONFIDENCE

        return {
            "status": "inconclusive" if is_unknown else "predicted",
            "crop_identified": crop_type,
            "plant_part": plant_part,
            "possible_disease": (
                f"Uncertain / unknown pattern (top candidate: {top['label']})"
                if is_unknown
                else f"Possible: {top['label']} (unconfirmed)"
            ),
            "prediction_probabilities": ranked,
            "confidence": round(top_prob, 4),
            "confidence_label": "low_uncertain" if is_unknown else ("moderate" if top_prob < 0.85 else "high_model_score"),
            "uncertainty_info": (
                f"Model confidence ({round(top_prob * 100)}%) is below the {round(MIN_PREDICTION_CONFIDENCE * 100)}% reliability cutoff or matched an unknown pattern; treat as inconclusive."
                if is_unknown
                else "Model probabilities reflect similarity to training images and are NOT guaranteed diagnostic accuracy in open field conditions."
            ),
            "visual_indicators": ind,
            "possible_causes": base_causes,
            "suggested_next_steps": [
                "Inspect 5–10 additional plants in the same area to see if similar symptoms appear consistently.",
                "Obtain local agricultural expert verification before applying any pesticide or fertilizer dosage.",
            ],
            "expert_verification_required": True,
            "expert_verification_note": "Treat this output as decision support only; verify with a local agronomist before treatment.",
            "traceability": {
                "farm_name": farm_name,
                "zone_label": zone_label,
                "separate_from_satellite": True,
            },
            "model_info": {
                "status": "ready",
                "provider": "local_pytorch",
                "architecture": model_status["active_model"]["architecture"],
                "model_version": model_status["active_model"].get("model_version"),
                "validation_metrics": model_status["active_model"].get("validation_metrics"),
            },
        }

    # 3) Kindwise Crop.health API inference when API key is configured
    kindwise_key, kindwise_url, kindwise_timeout = _get_kindwise_config()
    if kindwise_key is not None and raw_bytes is not None:
        try:
            kw_data = _query_kindwise_crop_health(
                raw_bytes=raw_bytes,
                ext=preprocessed.ext,
                api_key=kindwise_key,
                api_url=kindwise_url,
                timeout_s=kindwise_timeout,
                latitude=latitude,
                longitude=longitude,
                client=kindwise_client,
            )
            return _format_kindwise_assessment(
                data=kw_data,
                crop_type=crop_type,
                plant_part=plant_part,
                base_causes=base_causes,
                ind=ind,
                farm_name=farm_name,
                zone_label=zone_label,
            )
        except KindwiseServiceError as exc:
            return {
                "status": "model_unavailable",
                "crop_identified": display_crop,
                "plant_part": plant_part,
                "possible_disease": "Unclassified — cloud disease service temporarily unavailable",
                "prediction_probabilities": [],
                "confidence": None,
                "confidence_label": "unavailable",
                "uncertainty_info": str(exc),
                "visual_indicators": ind,
                "possible_causes": base_causes,
                "suggested_next_steps": [
                    "Image passed format and sharpness validation and was saved with your symptom notes for traceability.",
                    "Inspect the underside of affected leaves for insects, spots, or mold and compare with healthy plants nearby.",
                    "Share this clear photograph with a local agronomist or KVK expert for confirmation before selecting any treatment.",
                ],
                "expert_verification_required": True,
                "expert_verification_note": (
                    "No automated disease diagnosis was completed. Never apply pesticide or fertilizer dosages without validated local expert guidance."
                ),
                "traceability": {
                    "farm_name": farm_name,
                    "zone_label": zone_label,
                    "separate_from_satellite": True,
                },
                "model_info": {
                    "status": "model_unavailable",
                    "provider": "kindwise_cloud",
                    "architecture": "kindwise_crop_health",
                    "model_version": None,
                },
            }

    # 4) No validated disease model or API key available -> honest model_unavailable response (never fabricate)
    return {
        "status": "model_unavailable",
        "crop_identified": display_crop,
        "plant_part": plant_part,
        "possible_disease": "Unclassified — validated disease classification model unavailable",
        "prediction_probabilities": [],
        "confidence": None,
        "confidence_label": "unavailable",
        "uncertainty_info": (
            model_status["reason"]
            + (
                f" Missing datasets: {', '.join(model_status['missing_datasets'])}."
                if model_status["missing_datasets"]
                else ""
            )
            + (
                f" Missing packages: {', '.join(model_status['missing_dependencies'])}."
                if model_status["missing_dependencies"]
                else ""
            )
        ),
        "visual_indicators": ind,
        "possible_causes": base_causes,
        "suggested_next_steps": [
            "Image passed format and sharpness validation and was saved with your symptom notes for traceability.",
            "Inspect the underside of affected leaves for insects, spots, or mold and compare with healthy plants nearby.",
            "Share this clear photograph with a local agronomist or KVK expert for confirmation before selecting any treatment.",
        ],
        "expert_verification_required": True,
        "expert_verification_note": (
            "No automated disease diagnosis was made. Never apply pesticide or fertilizer dosages without validated local expert guidance."
        ),
        "traceability": {
            "farm_name": farm_name,
            "zone_label": zone_label,
            "separate_from_satellite": True,
        },
        "model_info": {
            "status": "model_unavailable",
            "provider": "unavailable",
            "architecture": None,
            "model_version": None,
            "missing_dependencies": model_status["missing_dependencies"],
            "missing_datasets": model_status["missing_datasets"],
        },
    }


def save_disease_upload(assessment_id: UUID, ext: str, raw_bytes: bytes) -> str:
    """Persist uploaded leaf image under protected data_dir/disease_uploads."""
    folder = Settings().data_dir.resolve() / "disease_uploads"
    folder.mkdir(parents=True, exist_ok=True)
    safe_ext = ext if ext in {".jpg", ".png", ".webp"} else ".jpg"
    fname = f"{assessment_id}{safe_ext}"
    (folder / fname).write_bytes(raw_bytes)
    return f"disease_uploads/{fname}"
