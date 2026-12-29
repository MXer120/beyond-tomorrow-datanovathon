# GridPulse AI — Conformal Physics-Informed Grid Carbon Forecaster & Convex Workload Scheduler

**Track:** Climate Tech × Artificial Intelligence (*Beyond Tomorrow Summit — Chapter 02*)

GridPulse AI pairs a **physics-informed, residual-anchored multi-family carbon intensity forecaster** (`GridPulse-CP`) with **online Adaptive Conformal Inference (CQR + ACI)** and an **exact HiGHS convex linear program scheduler** to shift flexible industrial energy loads (AI/HPC clusters, commercial EV depots, green hydrogen electrolyzers, cold-storage warehouses) into verified low-carbon, low-price renewable surplus windows.

Every metric below is verified strictly out-of-sample on **8,640 real hourly grid telemetry intervals** (`2026-07-01` to `2026-12-27`) fetched directly from official CC-BY 4.0 government and scientific APIs (**Bundesnetzagentur SMARD Germany**, **UK NESO Carbon Intensity API**, and **Open-Meteo Historical Weather Archive**).

![GridPulse AI Live Interactive Dashboard — Germany DE-LU](screenshots/01_dashboard_de_ai_cluster.png)

---

## Key Innovations

1. **Zero-Leakage Physics Feature Engine (`src/gridpulse/physics.py`)**:
   - **IPCC AR5 WGIII Lifecycle Carbon Factors** (`gCO₂eq/kWh`) across 9+ generation technologies.
   - **IEC Class-II Betz Cubic Wind Power Curve** (`3 m/s` cut-in, `12 m/s` rated, `25 m/s` cut-out) on `100m` hub-height wind speed + barometric pressure tendency (`dp/dt`) for approaching wind fronts.
   - **Spencer (1971) Astronomical Solar Geometry & Kasten-Young Clear-Sky GHI** evaluated deterministically at target time `t + H`, while strictly restricting all grid & weather observations to `<= t` (enforced by automated future-perturbation invariance unit tests).
2. **Adaptive Conformal Quantile Stacking (`src/gridpulse/models.py`)**:
   - Residual-anchored multi-family stacking (`Persistence` + `PhysicsRidge` + `LightGBM Quantile` + `XGBoost Quantile`) eliminating seasonal mean-shift extrapolation.
   - **Conformalized Quantile Regression (CQR)** + **H-step delayed Online Adaptive Conformal Inference (ACI)** holding empirical out-of-sample coverage within `~1 pp` of nominal `80.0%` across winter weather regime shifts where raw LightGBM collapses to `54.8%–70.7%`.
   - Isotonic-calibrated **Renewable Surplus / Curtailment Classifier** (`AUROC = 0.996` at `+1h` and `0.924` at `+6h` on DE-LU; `0.995` at `+1h` and `0.885` at `+6h` on UK GB).
3. **Risk-Aware Convex Workload Scheduler (`src/gridpulse/scheduler.py`)**:
   - Exact **HiGHS LP solver** blending median (`q50`) and upper conformal (`q90`) carbon risk with optional wholesale electricity prices (`EUR/MWh`) under strict daily MWh SLA, capacity (`P_min`, `P_max`), and hourly ramp-rate constraints.
4. **Zero-Dependency Interactive Web Prototype (`app/`)**:
   - Runs 100% locally via `python scripts/serve_demo.py` with an exact in-browser continuous LP solver, interactive hover trajectories, zero CDN dependencies, and live grid/horizon/workload/risk toggles.

---

## Verified Out-of-Sample Benchmarks (`2026-11-23` – `2026-12-27`, Strict Chronological 60/20/20 Split)

### 1. Carbon Intensity Forecasting (`GridPulse-CP Adaptive` vs Baselines)

| Grid & Horizon | Model | MAE (g/kWh) | vs 24h Pers. | Paired t | Pinball | Empirical Cov80 (Target 80%) | Winkler80 | Surplus AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DE-LU +1h** | 24h Persistence | 93.2 | 0.0% | 0.0 | 30.1 | 74.8% | 436.9 | — |
| **DE-LU +1h** | Raw LightGBM Quantile | 7.6 | +91.8% | -30.9 | 2.6 | 70.7% | 40.9 | — |
| **DE-LU +1h** | **GridPulse-CP Adaptive** | **7.7** | **+91.8%** | **-30.9** | **2.6** | **80.0%** | **40.5** | **0.996** |
| **DE-LU +6h** | 24h Persistence | 94.1 | 0.0% | 0.0 | 30.4 | 74.6% | 442.5 | — |
| **DE-LU +6h** | Raw LightGBM Quantile | 45.4 | +51.7% | -19.3 | 16.1 | 58.1% | 257.2 | — |
| **DE-LU +6h** | **GridPulse-CP Adaptive** | **44.6** | **+52.5%** | **-19.5** | **14.6** | **79.0%** | **214.2** | **0.924** |
| **DE-LU +24h*** | 24h Persistence | 94.5 | 0.0% | 0.0 | 30.5 | 74.7% | 443.0 | — |
| **DE-LU +24h*** | **GridPulse-CP Adaptive** | **104.1** | **-10.1%** | **+3.6** | **34.6** | **76.4%** | **517.7** | **0.628** |
| **UK GB +1h** | 24h Persistence | 36.1 | 0.0% | 0.0 | 12.1 | 82.7% | 182.8 | — |
| **UK GB +1h** | Raw LightGBM Quantile | 5.7 | +84.2% | -25.8 | 1.8 | 75.8% | 26.7 | — |
| **UK GB +1h** | **GridPulse-CP Adaptive** | **5.9** | **+83.7%** | **-25.7** | **1.9** | **79.9%** | **26.8** | **0.995** |
| **UK GB +6h** | 24h Persistence | 36.4 | 0.0% | 0.0 | 12.2 | 82.5% | 183.5 | — |
| **UK GB +6h** | Raw LightGBM Quantile | 28.5 | +21.8% | -6.9 | 8.8 | 67.9% | 122.4 | — |
| **UK GB +6h** | **GridPulse-CP Adaptive** | **30.1** | **+17.1%** | **-5.5** | **9.1** | **80.5%** | **123.1** | **0.885** |
| **UK GB +24h*** | 24h Persistence | 38.1 | 0.0% | 0.0 | 12.6 | 81.2% | 188.9 | — |
| **UK GB +24h*** | **GridPulse-CP Adaptive** | **47.0** | **-23.3%** | **+6.4** | **14.2** | **80.6%** | **191.2** | **0.738** |

*\*Note on `+24h` causality: Strictly telemetry-only causal features (`<= t`, zero future weather reanalysis) hit atmospheric synoptic decorrelation beyond ~12–18h, motivating Q1 2027 live ECMWF/ICON NWP forecast fusion while Online ACI still preserves calibrated `~80%` uncertainty bounds.*

### 2. Realized Out-of-Sample Industrial Decarbonization & Wholesale Cost Savings (`+6h` Forecasts)

| Industrial Workload | Grid | Realized CO₂ Cut | Oracle Capture | Annual CO₂ Avoided | Wholesale Cost Cut | Annual EUR Saved | Surplus Lift |
|---|---|---:|---:|---:|---:|---:|---:|
| **AI / HPC Cluster (48 MWh/d)** | DE-LU | **-6.82%** | 75.1% | 479 t/yr | **-11.2%** | €421,356 / yr | 1.20x |
| **Commercial EV Fleet Depot (18 MWh/d)** | DE-LU | **-9.37%** | 74.5% | 247 t/yr | **-15.4%** | €216,821 / yr | 1.27x |
| **Green H₂ PEM Electrolyzer (120 MWh/d)** | DE-LU | **-6.22%** | 75.0% | 1,094 t/yr | **-10.6%** | €990,490 / yr | 1.19x |
| **Cold-Storage Warehouse (24 MWh/d)** | DE-LU | **-5.36%** | 75.5% | 188 t/yr | **-8.6%** | €161,885 / yr | 1.16x |
| **Commercial EV Fleet Depot (18 MWh/d)** | UK GB | **-12.08%** | 53.6% | 132 t/yr | — | Carbon-only | 1.33x |
| **Green H₂ PEM Electrolyzer (120 MWh/d)** | UK GB | **-7.05%** | 51.0% | 512 t/yr | — | Carbon-only | 1.30x |

---

## Quickstart

```powershell
# 1. Run automated verification suite (7 tests: physics, zero leakage, ACI shift, LP optimality)
python -m pytest -v

# 2. Launch the live zero-dependency interactive web prototype (http://127.0.0.1:8765)
python scripts/serve_demo.py

# 3. Optional: Re-fetch 6 months of live CC-BY 4.0 government grid & weather data (~60s)
python scripts/fetch_data.py

# 4. Optional: Reproduce all 36 benchmark runs, 4 charts, screenshots, and .pptx/.pdf pitch deck
python scripts/run_benchmarks.py
python scripts/capture_screenshots.py
python scripts/build_deck.py
```

---

## Deliverables Included
- **Pitch Deck (`.pptx` + `.pdf`)**: `deliverables/GridPulse_AI_Pitch_Deck.pptx` & `deliverables/GridPulse_AI_Pitch_Deck.pdf`
- **Animated Walkthrough**: `deliverables/GridPulse_AI_Demo_Walkthrough.gif`
- **Interactive Web App**: `app/index.html` (served via `python scripts/serve_demo.py`)
- **Diagnostic Figures**: `reports/figures/fig1..fig4.png` & full JSON report `reports/benchmark_results.json`
- **Submission Guide**: `SUBMIT_COPY_PASTE.md`

## Open Data Acknowledgments
- **Bundesnetzagentur SMARD** (`https://www.smard.de`, CC-BY 4.0)
- **UK National Energy System Operator (NESO)** Carbon Intensity API (`https://api.carbonintensity.org.uk`, CC-BY 4.0)
- **Open-Meteo Historical Weather Archive** (`https://open-meteo.com`, CC-BY 4.0)
- **IPCC AR5 WGIII Annex III** lifecycle emission factors (Schlömer et al., 2014)
