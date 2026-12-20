# ML Audit — Remaining Issues Found (Status Updated)

This document tracks the issues identified during the **ML Real Implementation Verification & Anti-Hardcoding Audit**. Items **1–3** have now been fixed and verified; Item **4** remains informational by design.

---

## 1. [RESOLVED] Upstream Sentinel-2 Reflectance Calibration Clipping (`ndvi_median = 1.0`, `ndwi_mean = -1.0`)

- **File requiring inspection & fix:** `backend/app/geospatial.py` (lines `96–119`, function `calibrate_reflectance`)
- **Related observation (live DB):**
  - Analysis `11a2deb9-7a71-4811-914a-5d52563ffcc4` (Farm `a`): `ndvi_mean = 0.9803`, `ndvi_median = 1.0`, `ndwi_mean = -0.9958`, `ndwi_median = -1.0`.
  - Analysis `388b21e3-3442-48b1-ad1e-9900f0e5da4e` (Farm `B`): `ndvi_mean = 0.9989`, `ndvi_median = 1.0`, `ndwi = -1.0` everywhere (`std = 0.0`).
- **Why this happens (beginner explanation):**
  Sentinel-2 Processing Baseline `04.00+` applies a `-0.1` bottom-of-atmosphere offset (`raw * 0.0001 - 0.1`). When dark red (`B04`) or green (`B03`) pixels become slightly negative after subtracting `0.1`, `calibrate_reflectance` clips them to `0.0`. Whenever `red == 0` and `nir > 0`, `NDVI = (nir - 0) / (nir + 0) = 1.0` artificially; whenever `green == 0` and `nir > 0`, `NDWI = (0 - nir) / (0 + nir) = -1.0`.
- **Impact on ML:**
  `select_optimal_kmeans` and `run_adaptive_isolation_forest` genuinely execute on the saved pixels, **but** when `NDVI` is flattened near `1.0` and `NDWI` is flattened at `-1.0`, two important features lose natural crop variation.
- **Resolution applied:**
  Added `_detect_missing_boa_offset()` in `backend/app/geospatial.py` and wired it into `process_scene_for_farm()` and `_compute_20m_indices()`. When STAC advertises a negative BOA offset (e.g. `-0.1`) on zero-offset COGs (`>= 2` optical bands having `> 50%` of valid pixels fall below `0.0` under the negative offset), the mismatched negative offset is dropped (`0.0`) consistently across 10 m and 20 m bands, while genuine ESA PB 04.00+ offset rasters keep `-0.1`. Covered by `test_zero_offset_cog_does_not_saturate_ndvi_when_stac_advertises_boa_offset` in `backend/tests/test_phase3.py`.

---

## 2. [RESOLVED] Feature-Set Mismatch Between Production Zones and `ml-eval`

- **Files:**
  - `backend/app/farm_zones.py` (lines `460–479`, `build_geographical_zone_analysis`)
  - `backend/app/ml_eval.py` (line `24`, `EXTRA_FEATURE_LAYERS`; lines `990–1018`, `evaluate_ml_against_rules`)
- **What was observed:**
  - `farm_zones.py` feeds K-Means & Isolation Forest **4–5 optical features**: `["ndvi_latest", (optional "delta_ndvi"), "ndre", "ndmi", "evi", "savi"]`.
  - `ml_eval.py` (`POST /api/analyses/{id}/ml-eval`) feeds up to **8 features**, also adding `"ndwi"`, `"radar_vh_vv"`, and `"radar_change"`.
  - Because the inputs differ, running the exact same analysis (`11a2deb9-7a71-4811-914a-5d52563ffcc4`) produced `selected_k = 3` (`silhouette = 0.4349`) in `farm_zones.py` vs. `selected_k = 4` (`silhouette = 0.3012`) in `ml_eval.py`.
- **Resolution applied:**
  Updated `backend/app/farm_zones.py` (`build_geographical_zone_analysis`) to import and use the shared `EXTRA_FEATURE_LAYERS` and `MLConfig.from_env().extra_layer_min_overlap` from `backend/app/ml_eval.py`, aligning production zone ML and `ml-eval` on the exact same feature set.

---

## 3. [RESOLVED] Transient `CREATE EXTENSION postgis` Timeout in `test_phase1_ml.py`

- **File:** `backend/tests/test_phase1_ml.py` (lines `258–260`, `database` fixture)
- **What was observed:**
  During a combined 23-test pytest run (`task-835`), `test_evaluate_ml_against_rules_uses_multi_features_and_reports_missing_history` failed at setup with `OperationalError` on `CREATE EXTENSION postgis` because `statement_timeout` was not disabled before creating PostGIS in the temporary test database (unlike `backend/tests/test_phase4_disease.py`, which runs `SET statement_timeout = 0`). Running `test_phase1_ml.py` by itself passed all `6/6` tests.
- **Resolution applied:**
  Added `SET statement_timeout = 0` on both the admin connection and PostGIS extension setup connection in `backend/tests/test_phase1_ml.py` and `backend/tests/test_phase3.py`.

---

## 4. Scope Status of PCA and XGBoost (Informational / Future Roadmap)

- **PCA (`backend/app/hyperspectral_lab.py` lines `150–157`, `backend/app/ml_eval.py` lines `709–823`):**
  - Currently **Research Only**: executes only when you upload a local GeoTIFF via `POST /api/hyperspectral/analyze` in the Profile Research Lab. Not connected to live farm Sentinel-2 analyses.
- **XGBoost (`backend/app/ml_eval.py` lines `857–919`, `evaluate_xgboost_readiness`):**
  - Currently **NOT TRAINED / NOT DEPLOYED**: `xgboost` is not installed in `.venv`, and the live database only has `1` total inspection (`labeled_visits = 1`, `labeled_farms = 1`, `labeled_seasons = 0`), below the minimum thresholds (`5` farms, `25` visits, `2` seasons).
- **Proposed change (pending approval):**
  Leave PCA as Research Only and keep XGBoost deferred until multi-season labeled ground-truth inspections accumulate; optionally wire a `train_xgboost` offline experiment script once thresholds are met.
