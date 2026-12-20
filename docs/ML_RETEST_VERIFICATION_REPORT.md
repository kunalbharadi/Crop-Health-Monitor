# Post-Fix ML & Satellite Calibration Re-Test Report

**Date:** 2026-12-20  
**Scope:** Re-testing the exact components that previously showed issues (`geospatial.py` reflectance calibration, `farm_zones.py` vs. `ml_eval.py` feature alignment, and `test_phase1_ml.py` / `test_phase3.py` PostGIS setup timeouts) against **real Earth Search Sentinel-2 L2A satellite imagery** and **automated regression suites**.

---

## 1. Real Satellite Scene Re-Test (Before vs. After Fix)

- **Farm & Analysis Tested (Read-Only):** Farm `a` (`329,695.25 m²`), analysis `11a2deb9-7a71-4811-914a-5d52563ffcc4`
- **Real Satellite Scene:** `S2C_43QDA_20261209_0_L2A` (observed `2026-12-09T05:43:52Z`, `EPSG:32643`, `61×61` grid at `10 m`)
- **Log Verification:**
  - `INFO:app.geospatial:Ignoring mismatched negative BOA STAC offset on zero-offset optical raster for S2C_43QDA_20261209_0_L2A`

### A. Spectral Index Calibration Comparison

| Index | Before Fix (Pre-Fix Saved Grid) | After Fix (Re-Processed Live Scene) | Why It Changed |
|---|---|---|---|
| **NDVI** | `min=0.0928`, `mean=0.9803`, `median=1.0000`, `std=0.0830` | `min=0.0564`, `mean=0.5058`, `median=0.4921`, `max=0.8800`, `std=0.1769` | Eliminated false `-0.1` subtraction that clipped real `red` reflectance (`0.0679`) to `0.0` |
| **NDRE** | `min=0.1680`, `mean=0.8230`, `median=0.8964`, `max=1.0000` | `min=0.0509`, `mean=0.3457`, `max=0.6742`, `std=0.1261` | Eliminated `rededge1` zero-clipping inflation |
| **NDMI** | `min=-0.1880`, `mean=0.3920`, `max=0.9772` | `min=-0.0838`, `mean=0.1893`, `max=0.4962`, `std=0.1216` | True `nir08` & `swir16` ratio preserved |
| **EVI** | `mean=0.2710`, `std=0.1248` | `mean=0.2984`, `std=0.1481`, `max=0.6942` | Real blue/red/NIR reflectances preserved |
| **SAVI** | `mean=0.2886`, `std=0.1197` | `mean=0.2881`, `std=0.1266`, `max=0.6024` | Consistent soil-adjusted canopy signal |
| **NDWI** | `min=-1.0000`, `mean=-0.9958`, `median=-1.0000`, `std=0.0414` | `min=-0.8033`, `mean=-0.5232`, `median=-0.5170`, `std=0.1184` | Eliminated false `green` zero-clipping |

### B. ML Execution Results on Newly Calibrated Real Pixels (`3,388 × 6` Matrix)

Features used (shared `EXTRA_FEATURE_LAYERS` order): `['ndvi_latest', 'ndre', 'ndmi', 'evi', 'savi', 'ndwi']`.

1. **K-Means (`select_optimal_kmeans` — `2,770.45 ms`):**
   - **Candidate evaluations (`k=2..6`):**
     - `k=2`: `silhouette=0.5494`, `DBI=0.6172`, `inertia=6768.53` **(selected)**
     - `k=3`: `silhouette=0.4464`, `DBI=0.7116`, `inertia=3846.36`
     - `k=4`: `silhouette=0.4087`, `DBI=0.7621`, `inertia=2694.77`
     - `k=5`: `silhouette=0.3684`, `DBI=0.8541`, `inertia=2178.49`
     - `k=6`: `silhouette=0.3360`, `DBI=0.9106`, `inertia=1865.13`
   - **Discovered field clusters (beginner explanation):**
     - **Cluster 1 (`2,105` pixels, `62.13%`):** Lower vigor / sparser vegetation (`NDVI mean=0.3913`, `NDRE mean=0.2662`, `NDMI mean=0.1149`, `EVI mean=0.2010`).
     - **Cluster 2 (`1,283` pixels, `37.87%`):** Denser / healthier canopy (`NDVI mean=0.6938`, `NDRE mean=0.4761`, `NDMI mean=0.3113`, `EVI mean=0.4582`).
   - **Improvement vs. pre-fix:** Silhouette rose from `0.3012` (`DBI=1.0077`) to **`0.5494`** (`DBI=0.6172`) because restoring true `NDVI` and `NDWI` variance let K-Means separate sparse vs. healthy crop canopy cleanly.

2. **Isolation Forest (`run_adaptive_isolation_forest`):**
   - **`64 trees` (`1,161.49 ms`):** `adaptive_threshold=0.5923`, flagged **`109 / 3,388` (`3.22%`)** pixels (`score min=0.3805`, `median=0.4535`, `p95=0.5592`, `max=0.7070`).
   - **`128 trees` (`1,982.62 ms`):** `adaptive_threshold=0.5800`, flagged **`121 / 3,388` (`3.57%`)** pixels (`score min=0.3965`, `median=0.4573`, `p95=0.5633`, `max=0.6995`).

---

## 2. Automated Test Suite Verification

- **Command:** `.\.venv\Scripts\python.exe -m pytest backend\tests\test_phase3.py backend\tests\test_phase1_ml.py backend\tests\test_phase2_farm_zones.py backend\tests\test_phase5.py backend\tests\test_phase6.py backend\tests\test_ml_audit_controlled.py -v`
- **Result:** **24 passed** in `101.00s` (`0` errors, `0` failures), confirming:
  - `test_phase3.py`: `5/5` passed (including `test_zero_offset_cog_does_not_saturate_ndvi_when_stac_advertises_boa_offset` & `test_analysis_api_ownership_and_states` with `SET statement_timeout = 0`).
  - `test_phase1_ml.py`: `6/6` passed (including `test_evaluate_ml_against_rules_uses_multi_features_and_reports_missing_history` with `SET statement_timeout = 0`).
  - `test_phase2_farm_zones.py`: `2/2` passed (production zone ML now uses shared `EXTRA_FEATURE_LAYERS`).
  - `test_phase5.py`: `2/2` passed.
  - `test_phase6.py`: `3/3` passed.
  - `test_ml_audit_controlled.py`: `6/6` passed (controlled A–E datasets + input-output dependency + structured `ml_execution` logs).

---

## 3. Remaining Non-Code Scope Notes

- **PCA:** Still **Research Only** (runs on uploaded local GeoTIFFs in Profile Research Lab).
- **XGBoost:** Still **NOT TRAINED / NOT DEPLOYED** (`xgboost` not installed; live DB has `1` total inspection vs. thresholds `5` farms / `25` visits / `2` seasons).
- **Existing Saved DB Records:** Previously saved analyses in PostgreSQL keep their older pre-fix `grid.json`; running a fresh satellite analysis from the UI will generate newly calibrated indices and ML zone clusters.
