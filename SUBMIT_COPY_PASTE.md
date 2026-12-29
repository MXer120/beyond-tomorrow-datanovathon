# Beyond Tomorrow Summit — Chapter 02 (Unstop `1874525`) — Turnkey Submission Kit

## Verified Eligibility & Deadlines (Live Unstop API `1874525` + `beyondtomorrowsummit.com`)

| Check | Verified Status | Exact Evidence |
|---|---|---|
| **Germany 18+ Eligible** | **YES — 100% ELIGIBLE** | Unstop API: `region="online"`, `allowed_countries="[]"`, `eligible_countries=[]`, `filters=[All]`, `enableGeoFencing=false`; Details: *"online and welcomes participants from across the world"*. |
| **Solo (Team Size 1)** | **YES — 100% ALLOWED** | Unstop API `regnRequirements`: `min_team_size=1`, `max_team_size=5` (*"Both individual and team participation are permitted"*). |
| **Entry Fee** | **`$0.00` FREE** | Unstop API `paid=0`, `payment_services=[]`; Website FAQ: *"No. Beyond Tomorrow Summit is completely free to participate."* |
| **Prizes (Pure Cash USD)** | **`$1,750` USD PURE CASH** | Rank 1: **`$1,000 USD`** cash + Cert; Rank 2: **`$500 USD`** cash + Cert; Prize 3: **`$250 USD`** cash + Cert (`prize_type="cash"`, `currencyCode="USD"`, `prizes_release_days=15`). |
| **Crowd Size (as of Dec 29, 2026)** | **237 Regs (`$7.38/reg`)** | `registerCount=237`, Round 1 Screening `submissions_count=50`, Round 2 PPT Upload `submissions_count=0`! |
| **URGENT Registration Deadline** | **Jan 2, 2027 00:00 IST** | **`Jan 1, 2027 at 19:30 CET / 18:30 UTC`** (`end_regn_dt: 2027-01-02T00:00:00+05:30`) — **REGISTER ON UNSTOP FIRST!** |
| **Round 2 PPT Upload Window** | **Dec 25 – Jan 20, 2027 10:51 IST** | Upload **`deliverables/GridPulse_AI_Pitch_Deck.pptx`** (or `.pdf`, max 50 MB). Note: Details text mentions Jan 10 for submission, so upload right after registering (before Jan 2 / Jan 10)! |
| **Round 3 Final Live Pitch** | **Jan 21 – Jan 25, 2027** | Shortlisted finalists pitch live via Google Meet; Grand Finale & Winners announced **Jan 30, 2027**. |

**Unstop Direct URL:** `https://unstop.com/hackathons/beyond-tomorrow-summit-chapter-2-datanovathon-1874525`

---

## Step-by-Step 5-Minute Submit Checklist

1. **Register Solo on Unstop BEFORE Jan 1, 2027 19:30 CET (`end_regn_dt: Jan 2 00:00 IST`)**:
   - Click **Register** on the Unstop page above, select Solo (1 member), fill profile (`name`, `email`, `mobile_no`, `organization`, `userType`), and complete Round 1 Application Screening.
2. **Prepare Public Source Link + 90-Second Demo Video (Optional / Recommended for Round 2)**:
   - Make a clean public copy or toggle visibility of this repository ONLY when ready to share publicly (already privacy-audited with `0` sensitive hits!).
   - **Pre-Rendered Broadcast 1080p Narrated Demo Ready Locally (git-ignored via `demo/`):** `demo/GridPulse_AI_Demo_1080p.mp4` (**`85.35s` (`1m 25.35s`)**, **`8.15 MB`**, `1920x1080` `30.00 fps` H.264 `yuv420p` + AAC `48 kHz` stereo `152 kbps`, `+faststart`, stripped metadata) — upload unlisted to YouTube/Loom/Drive (or re-record live via `python scripts/serve_demo.py` at `http://127.0.0.1:8765/`, or attach `deliverables/GridPulse_AI_Demo_Walkthrough.gif` as an animated preview).
3. **Upload Pitch Deck on Unstop Round 2 (`PPT of the project you created`, max 50 MB)**:
   - Upload **`deliverables/GridPulse_AI_Pitch_Deck.pptx`** (`~4.3 MB`, 10 widescreen 16:9 slides — PDF copy also ready at `deliverables/GridPulse_AI_Pitch_Deck.pdf`).
   - Paste the copy-paste fields below into the submission description / project fields!

---

## Copy-Paste Fields for Unstop / Official Submission Form

### Project Title
`GridPulse AI — Conformal Physics-Informed Grid Carbon Forecaster & Convex Industrial Workload Scheduler`

### Selected Track
`Climate Tech` *(Cross-cutting: Artificial Intelligence)*

### Short Tagline (<= 140 chars)
`Finite-sample adaptive conformal grid carbon forecasting paired with exact LP dispatch — cutting industrial CO₂ up to 12% and power bills up to 15%.`

### Problem Statement
Modern power grids with high wind and solar penetration experience extreme 8x–13x hourly swings in carbon intensity (real Jul–Dec 2026 telemetry shows Germany DE-LU swinging from 78 to 683 gCO₂/kWh and UK GB from 20.5 to 277.5 gCO₂/kWh). Flexible industrial electricity consumers — AI/HPC training clusters, commercial EV depots, green hydrogen electrolyzers, and cold-storage warehouses — still operate on flat 24/7 schedules, wasting clean renewable surplus while incurring avoidable carbon emissions and peak wholesale power costs. Standard ML point forecasts and uncalibrated tree quantiles fail precisely during autumn-to-winter weather regime shifts (raw LightGBM 80% intervals drop as low as 58.1% coverage on DE-LU +6h and 67.9% on UK GB +6h), causing naive schedulers to over-commit flexible loads right before carbon spikes.

### Project Description & Solution Overview
**GridPulse AI** is an open-source, edge-deployable AI + convex optimization platform built on 100% real public government & meteorological data (**8,640 hours** from Bundesnetzagentur SMARD Germany, UK NESO Carbon Intensity API, and Open-Meteo CC-BY 4.0 feeds, Jul 1 – Dec 27, 2026):
1. **Physics-Informed Causal Feature Engine**: Combines IPCC AR5 WGIII lifecycle emission factors, an IEC Class-II Betz cubic wind-turbine power curve on 100m hub-height wind, barometric pressure tendencies (`dp/dt`), and Spencer astronomical clear-sky solar geometry with strict zero-future-leakage guarantees (verified by perturbation invariance tests).
2. **GridPulse-CP (Adaptive Conformal Quantile Stacker)**: Stacks residual-anchored Persistence, Physics Ridge, LightGBM Quantile, and XGBoost Quantile models with Conformalized Quantile Regression (CQR) and H-step delayed Online Adaptive Conformal Inference (ACI). Cuts held-out MAE by **+91.8%** (`DE +1h`), **+52.5%** (`DE +6h`), **+83.7%** (`UK +1h`), and **+17.1%** (`UK +6h`) vs 24h persistence while maintaining **79.0%–80.6%** empirical coverage against the 80.0% nominal target across winter shift.
3. **Calibrated Renewable Surplus Classifier**: Predicts clean surplus / low-price windows with **0.996 AUROC** (`+1h`) and **0.924 AUROC** (`+6h`) on DE-LU (**0.995 / 0.885** on UK GB).
4. **Exact HiGHS Convex Workload Scheduler**: Blends median (`q50`) and conformal upper-bound (`q90`) risk with wholesale electricity prices under strict SLA MWh, power capacity, and ramp-rate limits. On held-out Dec 2026 days, cuts realized CO₂ by **-5.4% to -12.1%** (capturing up to **75.5%** of the clairvoyant oracle) and cuts DE-LU wholesale power costs by **-8.6% to -15.4%** (up to **€990k/yr** and **1,094 tCO₂/yr** for a 12 MW green H₂ electrolyzer).
5. **Interactive Zero-Dependency Web Prototype**: Operators switch grids, horizons, industrial workloads, and conformal risk weights (`λ`) with live sub-millisecond continuous LP re-optimization directly in the browser.

### Key Features & Functionality
- **Multi-Grid Real Open-Data Ingestion**: Reproducible CC-BY 4.0 loaders for Germany DE-LU (SMARD) and UK GB (NESO) + Open-Meteo 100m wind/solar/pressure archive (`$0` API cost).
- **Distribution-Free Finite-Sample Uncertainty Bands**: Online delayed-feedback ACI automatically widens intervals during sudden wind ramps/Dunkelflaute and tightens during calm regimes.
- **Dual Carbon + Economic Dispatch Optimization**: Exact HiGHS LP solver enforcing daily MWh SLAs, `P_min`/`P_max` capacity bounds, and physical ramp limits (`|p_t - p_{t-1}| <= R_max`).
- **Live Interactive Web Dashboard (`python scripts/serve_demo.py`)**: Real-time conformal trajectory charts, wholesale price/surplus overlays, and live in-browser LP slider sandbox.
- **Automated Scientific Verification (`pytest`)**: 7 passing automated tests verifying Betz wind physics, Spencer solar geometry, strict zero future leakage, ACI regime-shift recovery, and LP optimality.

### Technology Stack
- **Core AI & Scientific Computing**: Python 3.13, NumPy, Pandas, SciPy (`HiGHS` LP solver), scikit-learn (Ridge, Isotonic Calibration), LightGBM, XGBoost
- **Data Sources (CC-BY 4.0, $0 APIs)**: Bundesnetzagentur SMARD REST API, UK NESO Carbon Intensity API, Open-Meteo Historical Weather API
- **Interactive Web Prototype**: Vanilla HTML5 Canvas, CSS3 (zero CDN fonts/assets), JavaScript (in-browser O(T log T) continuous LP solver), Python stdlib HTTP server
- **Testing & Deliverables**: Pytest (7/7 passing), Matplotlib, PyMuPDF, Pillow, Pure-Python OOXML `.pptx` builder

---

## 90-Second Live Demo Video Script (Optional Round 2 Recording)

- **0:00–0:15 (Hook & Problem)**: Open Slide 1 / Web App (`http://127.0.0.1:8765/`). *"Real European power grids swing 8 to 13x in carbon intensity every week. GridPulse AI turns 100% open grid telemetry into calibrated conformal forecasts and exact convex industrial schedules."*
- **0:15–0:40 (Live DE-LU Demo)**: Show Germany DE-LU `+6h` (`AI / HPC Cluster`). Point to the white actual line staying cleanly inside the teal 80% adaptive conformal ribbon (`79.0%` coverage vs `58.1%` for raw LightGBM) and green optimal dispatch bars shifting automatically into amber surplus/low-price valleys.
- **0:40–1:05 (Live Interactive LP Sandbox)**: Drag the **Conformal Risk Weight (`λ`)** slider and switch Workload to **Green H₂ PEM Electrolyzer (`120 MWh/d`)** — show instantaneous sub-millisecond re-optimization saving **`1,094 tCO₂/yr`** and **`€990k/yr`** in real held-out December 2026 wholesale electricity costs!
- **1:05–1:20 (Multi-Grid Generalization)**: Click **United Kingdom GB** (`EV Fleet Depot`) — show seamless multi-grid generalization (`-12.1%` CO₂ cut, `80.5%` empirical coverage, `0.885` surplus AUROC).
- **1:20–1:30 (Feasibility & Close)**: Mention `65 ms` per 1,000 CPU forecasts, `$0` open APIs, and 7/7 passing automated causality & LP tests. *"GridPulse AI — ready to decarbonize flexible industrial energy today."*
