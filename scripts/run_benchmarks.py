"""Run complete out-of-sample multi-grid benchmarks, workload scheduler evaluation, and charts.

Strictly chronological 60/20/20 Train / Conformal-Calibration / Held-Out-Test splits
on real 2026-07-01..2026-12-27 Bundesnetzagentur SMARD (DE-LU) + UK NESO (GB) + Open-Meteo data.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridpulse.models import HorizonBenchmarkResult, run_chronological_horizon_benchmark  # noqa: E402
from gridpulse.physics import build_causal_features  # noqa: E402
from gridpulse.scheduler import (  # noqa: E402
    INDUSTRIAL_PROFILES,
    evaluate_scheduler_out_of_sample,
)

# Clean colorblind-safe scientific palette (no harsh neon, high contrast)
PALETTE = {
    "bg": "#FFFFFF",
    "panel": "#F8FAFC",
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "teal": "#0D9488",
    "emerald": "#059669",
    "blue": "#2563EB",
    "indigo": "#4F46E5",
    "amber": "#D97706",
    "rose": "#DC2626",
    "slate": "#64748B",
}


def setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "text.color": PALETTE["ink"],
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
        }
    )


def load_grid_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df.set_index("timestamp_utc").sort_index()


def make_fig1_trajectories(
    de_res_6h: HorizonBenchmarkResult, uk_res_6h: HorizonBenchmarkResult, out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12.2, 6.8), dpi=240, sharex=False)
    specs = [
        (axes[0], de_res_6h, "Germany DE-LU (SMARD) — +6h Held-Out Conformal Forecast", PALETTE["teal"]),
        (axes[1], uk_res_6h, "United Kingdom GB (NESO) — +6h Held-Out Conformal Forecast", PALETTE["blue"]),
    ]
    for ax, res, title, col in specs:
        tf_all = res.test_frame.copy()
        tf_all["_ts"] = pd.to_datetime(tf_all["target_time_utc"], utc=True)
        # Pick the most recent contiguous 7-day stretch (no >3h API outages)
        diffs = tf_all["_ts"].diff().dt.total_seconds().fillna(3600.0)
        seg_ids = (diffs > 3 * 3600.0).cumsum()
        seg_counts = seg_ids.value_counts()
        good_segs = seg_counts[seg_counts >= 120].index.tolist()
        best_seg = max(good_segs) if good_segs else seg_ids.iloc[-1]
        tf = tf_all[seg_ids == best_seg].tail(168).copy()
        ts = tf["_ts"]
        ax.fill_between(
            ts,
            tf["gp_q10"],
            tf["gp_q90"],
            color=col,
            alpha=0.18,
            label="GridPulse-CP Adaptive 80% Conformal Band (q10–q90)",
        )
        ax.plot(ts, tf["actual_ci"], color=PALETTE["ink"], lw=1.6, label="Realized Actual Grid CO₂ (g/kWh)")
        ax.plot(ts, tf["gp_q50"], color=col, lw=1.5, ls="--", label="GridPulse-CP Median Forecast (q50)")
        ax.plot(ts, tf["persist_q50"], color=PALETTE["slate"], lw=1.0, ls=":", alpha=0.8, label="24h Persistence Baseline")

        # Mark surplus / low-carbon optimal dispatch windows
        surplus = tf["curtail_actual"].to_numpy() == 1
        if surplus.any():
            ymin, ymax = ax.get_ylim()
            ax.fill_between(
                ts,
                0,
                tf["actual_ci"].max() * 1.08,
                where=surplus,
                color=PALETTE["emerald"],
                alpha=0.09,
                label="Verified Clean / Surplus Window",
            )

        m = res.metrics_by_model["GridPulse_CP_Adaptive"]
        badge = f"MAE: {m['mae']:.1f} g/kWh ({m['mae_gain_pct_vs_persist']:+.1f}% vs Pers.) | Cov80: {m['cov80']*100:.1f}%"
        ax.set_title(title, loc="left", pad=8)
        ax.text(
            0.995,
            1.04,
            badge,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=col,
        )
        ax.set_ylabel("Carbon Intensity\n(gCO₂eq / kWh)")
        ax.grid(True, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)

    plt.tight_layout(h_pad=1.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig2_benchmarks(results: Dict[str, Dict[int, HorizonBenchmarkResult]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=240)

    # Panel A: MAE across horizons (+1h, +6h, +24h) on Germany DE-LU
    ax = axes[0]
    horizons = [1, 6, 24]
    models = [
        ("Persistence_24h", "24h Persistence", PALETTE["slate"]),
        ("PhysicsRidge", "Physics Ridge", PALETTE["amber"]),
        ("LightGBM_Quantile", "LightGBM Q", PALETTE["blue"]),
        ("XGBoost_Quantile", "XGBoost Q", PALETTE["indigo"]),
        ("GridPulse_CP_Adaptive", "GridPulse-CP (Ours)", PALETTE["teal"]),
    ]
    x = np.arange(len(horizons))
    w = 0.155
    for idx, (mk, label, col) in enumerate(models):
        vals = [results["DE"][h].metrics_by_model[mk]["mae"] for h in horizons]
        bars = ax.bar(x + (idx - 2) * w, vals, width=w, color=col, label=label, edgecolor="none")
        if mk == "GridPulse_CP_Adaptive":
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.5,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color=col,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(["+1h Ahead", "+6h Ahead", "+24h Ahead"], fontweight="bold")
    ax.set_ylabel("Held-Out MAE (gCO₂eq / kWh, lower = better)")
    ax.set_title("A. Germany DE-LU Multi-Horizon Accuracy", loc="left", pad=10)
    ax.grid(True, axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)

    # Panel B: Empirical 80% Conformal Coverage across DE & UK (+1h, +6h, +24h)
    ax2 = axes[1]
    labels_b = ["DE +1h", "DE +6h", "DE +24h", "UK +1h", "UK +6h", "UK +24h"]
    pairs = [("DE", 1), ("DE", 6), ("DE", 24), ("UK", 1), ("UK", 6), ("UK", 24)]
    xb = np.arange(len(pairs))
    cov_lgb = [results[g][h].metrics_by_model["LightGBM_Quantile"]["cov80"] * 100.0 for g, h in pairs]
    cov_cqr = [results[g][h].metrics_by_model["GridPulse_CQR_Static"]["cov80"] * 100.0 for g, h in pairs]
    cov_aci = [results[g][h].metrics_by_model["GridPulse_CP_Adaptive"]["cov80"] * 100.0 for g, h in pairs]

    wb = 0.25
    ax2.bar(xb - wb, cov_lgb, width=wb, color=PALETTE["slate"], alpha=0.85, label="Raw LightGBM Quantiles")
    ax2.bar(xb, cov_cqr, width=wb, color=PALETTE["blue"], alpha=0.85, label="GridPulse Static CQR")
    bars_aci = ax2.bar(xb + wb, cov_aci, width=wb, color=PALETTE["teal"], label="GridPulse-CP Online ACI")
    ax2.axhline(80.0, color=PALETTE["rose"], ls="--", lw=1.4, label="Target 80.0% Nominal Coverage")
    for b, v in zip(bars_aci, cov_aci):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.2,
            f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["teal"],
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontweight="bold")
    ax2.set_ylim(45, 102)
    ax2.set_ylabel("Empirical Out-of-Sample Coverage (%)")
    ax2.set_title("B. Finite-Sample Uncertainty Calibration Under Shift", loc="left", pad=10)
    ax2.grid(True, axis="y", alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig3_scheduler(sched_de: List[Dict[str, Any]], sched_uk: List[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=240)

    # Panel A: Realized CO2 Reduction (%) across 4 industrial profiles (DE-LU vs UK GB)
    ax = axes[0]
    names = [s["profile_name"].replace("Industrial ", "").replace("Commercial ", "") for s in sched_de]
    x = np.arange(len(names))
    w = 0.25
    de_cp = [s["co2_reduction_cp_pct"] for s in sched_de]
    de_orc = [s["co2_reduction_oracle_pct"] for s in sched_de]
    uk_cp = [s["co2_reduction_cp_pct"] for s in sched_uk]

    b1 = ax.bar(x - w, de_cp, width=w, color=PALETTE["teal"], label="DE-LU GridPulse-CP (Realized)")
    b2 = ax.bar(x, uk_cp, width=w, color=PALETTE["blue"], label="UK GB GridPulse-CP (Realized)")
    ax.bar(x + w, de_orc, width=w, color=PALETTE["slate"], alpha=0.45, label="DE-LU Oracle Upper Bound")
    for b, v in zip(b1, de_cp):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"-{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["teal"])
    for b, v in zip(b2, uk_cp):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"-{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["blue"])

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right", fontsize=8.8)
    ax.set_ylabel("Realized CO₂ Reduction vs Uniform (%)")
    ax.set_title("A. Realized Out-of-Sample Carbon Reduction", loc="left", pad=10)
    ax.set_ylim(0, max(de_orc + uk_cp) * 1.25)
    ax.grid(True, axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.2)

    # Panel B: Dual Economic + Carbon Impact on DE-LU (Annualized EUR Saved & Tonnes CO2 Avoided)
    ax2 = axes[1]
    eur_k = [float(s["annual_eur_saved"] or 0.0) / 1000.0 for s in sched_de]
    tonnes = [float(s["annual_tonnes_co2_saved"]) for s in sched_de]

    w2 = 0.30
    bars_e = ax2.bar(x - 0.19, eur_k, width=w2, color=PALETTE["emerald"], label="Annualized Cost Savings (k EUR / yr)")
    ax2_r = ax2.twinx()
    bars_t = ax2_r.bar(x + 0.19, tonnes, width=w2, color=PALETTE["indigo"], alpha=0.85, label="Annualized CO₂ Avoided (tonnes / yr)")

    for b, v in zip(bars_e, eur_k):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + max(eur_k) * 0.025, f"€{v:.0f}k", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["emerald"])
    for b, v in zip(bars_t, tonnes):
        ax2_r.text(b.get_x() + b.get_width() / 2.0, v + max(tonnes) * 0.025, f"{v:.0f}t", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["indigo"])

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=12, ha="right", fontsize=8.8)
    ax2.set_ylabel("Annualized Wholesale Cost Savings (k EUR/yr)", color=PALETTE["emerald"])
    ax2_r.set_ylabel("Annualized CO₂ Avoided (tonnes/yr)", color=PALETTE["indigo"])
    ax2.set_ylim(0, max(eur_k) * 1.24)
    ax2_r.set_ylim(0, max(tonnes) * 1.24)
    ax2.set_title("B. Dual Decarbonization + Wholesale Cost Savings (DE-LU)", loc="left", pad=10)
    ax2.grid(True, axis="y", alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.2)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig4_physics_features(
    de_res_6h: HorizonBenchmarkResult, uk_res_6h: HorizonBenchmarkResult, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=240)

    # Panel A: Top Physics & Grid Feature Drivers (DE-LU +6h)
    ax = axes[0]
    top_f = de_res_6h.top_features[:10][::-1]
    labels = [f[0] for f in top_f]
    vals = [f[1] * 100.0 for f in top_f]
    colors = [
        PALETTE["teal"] if any(k in lb for k in ("wx_", "solar", "betz", "ghi", "pressure", "vre")) else PALETTE["blue"]
        for lb in labels
    ]
    bars = ax.barh(labels, vals, color=colors, height=0.65)
    for b, v in zip(bars, vals):
        ax.text(v + 0.25, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Relative Split Gain Share (%)")
    ax.set_title("A. Top Causal & Physics Drivers (DE-LU +6h)", loc="left", pad=10)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.grid(True, axis="x", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Renewable Surplus / Curtailment Probability Calibration & Skill
    ax2 = axes[1]
    for label, res, col in [
        ("Germany DE-LU (Surplus: VRE>=45% or <=45 EUR)", de_res_6h, PALETTE["teal"]),
        ("UK GB (Surplus: VRE Share >= 55%)", uk_res_6h, PALETTE["blue"]),
    ]:
        tf = res.test_frame
        probs = tf["curtail_prob"].to_numpy()
        actual = tf["curtail_actual"].to_numpy()
        bins = np.linspace(0.0, 1.0, 7)
        bx, by = [], []
        for i in range(len(bins) - 1):
            mask = (probs >= bins[i]) & (probs < bins[i + 1] + (0.01 if i == len(bins) - 2 else 0.0))
            if mask.sum() >= 5:
                bx.append(float(np.mean(probs[mask])))
                by.append(float(np.mean(actual[mask])))
        cm = res.curtailment_metrics
        ax2.plot(bx, by, marker="o", lw=2.0, color=col, label=f"{label} (AUROC={cm['auroc']:.3f})")
    ax2.plot([0, 1], [0, 1], ls="--", color=PALETTE["slate"], lw=1.2, label="Perfect Calibration")
    ax2.set_xlabel("Predicted Surplus / Curtailment Probability")
    ax2.set_ylabel("Observed Event Frequency")
    ax2.set_title("B. Calibrated Renewable Surplus Classifier (+6h)", loc="left", pad=10)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.grid(True, alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    setup_mpl()

    data_dir = ROOT / "data" / "processed"
    reports_dir = ROOT / "reports"
    fig_dir = reports_dir / "figures"
    app_data_dir = ROOT / "app" / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir.mkdir(parents=True, exist_ok=True)

    df_de = load_grid_csv(data_dir / "de_grid_hourly.csv")
    df_uk = load_grid_csv(data_dir / "uk_grid_hourly.csv")

    # Save compact 14-day held-out sample CSV (< 90 KB) for offline CI/pytest without raw 6-mo CSVs
    sample_path = ROOT / "data" / "sample_de_dec2026.csv"
    df_de.tail(336).round(3).to_csv(sample_path, index_label="timestamp_utc")

    grids = {"DE": df_de, "UK": df_uk}
    horizons = [1, 6, 24]
    results: Dict[str, Dict[int, HorizonBenchmarkResult]] = {"DE": {}, "UK": {}}

    for g_code, df in grids.items():
        for h in horizons:
            X, y_c, y_curt, meta = build_causal_features(df, horizon_hours=h, grid_code=g_code)
            res = run_chronological_horizon_benchmark(
                X, y_c, y_curt, meta, grid_code=g_code, horizon_hours=h
            )
            results[g_code][h] = res
            print(
                f"\n=== {g_code} +{h}h (Train={res.n_train} | Calib={res.n_calib} | Test={res.n_test} | "
                f"{res.test_start_utc[:10]}..{res.test_end_utc[:10]} | {res.inference_ms_per_1000:.1f} ms/1k) ==="
            )
            for mk, m in res.metrics_by_model.items():
                print(
                    f"  {mk:23s} MAE={m['mae']:6.2f} ({m.get('mae_gain_pct_vs_persist', 0):+5.1f}%, t={m.get('paired_t_vs_persist', 0):+6.2f}) | "
                    f"RMSE={m['rmse']:6.2f} | Pinball={m['pinball_mean']:5.2f} | Cov80={m['cov80']*100:5.1f}% | Winkler={m['winkler80']:6.1f}"
                )
            print(f"  Curtailment Classifier: {res.curtailment_metrics}")

    # Evaluate HiGHS Convex Scheduler on +6h held-out forecasts (realistic operational day-ahead/intraday dispatch)
    sched_de = [
        evaluate_scheduler_out_of_sample(
            results["DE"][6].test_frame, p, lambda_conformal=0.35, beta_cost=0.25
        )
        for p in INDUSTRIAL_PROFILES
    ]
    sched_uk = [
        evaluate_scheduler_out_of_sample(
            results["UK"][6].test_frame, p, lambda_conformal=0.35, beta_cost=0.0
        )
        for p in INDUSTRIAL_PROFILES
    ]

    print("\n=== REALIZED OUT-OF-SAMPLE SCHEDULER IMPACT (+6h FORECASTS) ===")
    for label, s_list in [("DE-LU (Carbon + Cost)", sched_de), ("UK GB (Carbon Only)", sched_uk)]:
        print(f"-- {label} --")
        for s in s_list:
            eur_str = f" | Cost -{s['cost_savings_pct']:.1f}% (€{s['annual_eur_saved']:,.0f}/yr)" if s["cost_savings_pct"] is not None else ""
            print(
                f"  {s['profile_name']:32s} CO2 -{s['co2_reduction_cp_pct']:5.2f}% "
                f"(Oracle -{s['co2_reduction_oracle_pct']:5.2f}%, Capture {s['oracle_capture_pct']:4.1f}%) | "
                f"{s['annual_tonnes_co2_saved']:6.1f} tCO2/yr | Surplus {s['surplus_absorption_lift_x']:.2f}x{eur_str}"
            )

    # Generate all 4 crisp publication-grade diagnostic figures
    make_fig1_trajectories(results["DE"][6], results["UK"][6], fig_dir / "fig1_forecast_trajectories.png")
    make_fig2_benchmarks(results, fig_dir / "fig2_model_benchmarks.png")
    make_fig3_scheduler(sched_de, sched_uk, fig_dir / "fig3_scheduler_impact.png")
    make_fig4_physics_features(results["DE"][6], results["UK"][6], fig_dir / "fig4_physics_feature_importance.png")

    # Serialize full benchmark JSON
    summary_json: Dict[str, Any] = {
        "project": "GridPulse AI",
        "version": "1.0.0",
        "data_window_utc": {"start": "2026-07-01", "end": "2026-12-27", "total_hours_per_grid": 4320},
        "data_sources": {
            "DE": "Bundesnetzagentur SMARD (CC-BY 4.0) + Open-Meteo Historical Archive (CC-BY 4.0)",
            "UK": "UK NESO Official Carbon Intensity API (CC-BY 4.0) + Open-Meteo Historical Archive (CC-BY 4.0)",
        },
        "benchmarks": {
            g: {
                f"h{h}": {
                    "horizon_hours": h,
                    "n_train": results[g][h].n_train,
                    "n_calib": results[g][h].n_calib,
                    "n_test": results[g][h].n_test,
                    "test_start_utc": results[g][h].test_start_utc,
                    "test_end_utc": results[g][h].test_end_utc,
                    "inference_ms_per_1000": results[g][h].inference_ms_per_1000,
                    "stacker_weights": results[g][h].stacker_weights,
                    "metrics_by_model": results[g][h].metrics_by_model,
                    "curtailment_metrics": results[g][h].curtailment_metrics,
                    "top_features": results[g][h].top_features,
                }
                for h in horizons
            }
            for g in ("DE", "UK")
        },
        "scheduler_impact": {
            "DE": sched_de,
            "UK": sched_uk,
        },
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }

    (reports_dir / "benchmark_results.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    # Export compact interactive payload for live Web App (final 14 days = 336 hours per grid x 3 horizons)
    web_payload: Dict[str, Any] = {
        "meta": summary_json["data_window_utc"],
        "sources": summary_json["data_sources"],
        "profiles": [
            {
                "id": p.id,
                "name": p.name,
                "total_mwh": p.total_mwh_per_day,
                "max_mw": p.max_power_mw,
                "min_mw": p.min_power_mw,
                "ramp_mw": p.ramp_mw_per_hour,
                "desc": p.description,
            }
            for p in INDUSTRIAL_PROFILES
        ],
        "benchmarks": summary_json["benchmarks"],
        "scheduler_impact": summary_json["scheduler_impact"],
        "series": {},
    }
    for g in ("DE", "UK"):
        web_payload["series"][g] = {}
        for h in horizons:
            tf = results[g][h].test_frame.tail(336).copy()
            web_payload["series"][g][f"h{h}"] = {
                "t": [str(x)[:16] for x in tf["target_time_utc"]],
                "actual": [round(float(v), 1) for v in tf["actual_ci"]],
                "q10": [round(float(v), 1) for v in tf["gp_q10"]],
                "q50": [round(float(v), 1) for v in tf["gp_q50"]],
                "q90": [round(float(v), 1) for v in tf["gp_q90"]],
                "persist": [round(float(v), 1) for v in tf["persist_q50"]],
                "curt_p": [round(float(v), 3) for v in tf["curtail_prob"]],
                "curt_y": [int(v) for v in tf["curtail_actual"]],
                "vre": [round(float(v) * 100.0, 1) for v in tf["vre_share_target"]],
                "price": [
                    None if pd.isna(v) else round(float(v), 2) for v in tf["price_eur_mwh"]
                ],
            }

    payload_path = app_data_dir / "dashboard_payload.json"
    payload_path.write_text(json.dumps(web_payload, separators=(",", ":")), encoding="utf-8")
    print(f"\nSaved benchmark_results.json + 4 figures + dashboard_payload.json ({payload_path.stat().st_size / 1024:.1f} KB) in {summary_json['runtime_sec']}s")


if __name__ == "__main__":
    main()
