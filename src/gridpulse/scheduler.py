"""Convex Risk-Aware Carbon & Cost Workload Scheduler (HiGHS LP Solver).

Optimizes flexible industrial, compute, EV fleet, and electrolyzer dispatch over a
horizon window using GridPulse-CP conformal upper bounds (q90) to hedge forecast
tail risk while capturing negative/low-price renewable surplus hours.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog


@dataclass(frozen=True)
class WorkloadProfile:
    id: str
    name: str
    total_mwh_per_day: float
    max_power_mw: float
    min_power_mw: float
    ramp_mw_per_hour: float
    description: str


INDUSTRIAL_PROFILES: List[WorkloadProfile] = [
    WorkloadProfile(
        id="ai_cluster",
        name="AI / HPC Training Cluster",
        total_mwh_per_day=48.0,
        max_power_mw=6.0,
        min_power_mw=0.5,
        ramp_mw_per_hour=5.5,
        description="Checkpointed GPU training jobs with 24h completion SLA",
    ),
    WorkloadProfile(
        id="ev_depot",
        name="Commercial EV Fleet Depot",
        total_mwh_per_day=18.0,
        max_power_mw=3.0,
        min_power_mw=0.0,
        ramp_mw_per_hour=3.0,
        description="Smart-charging electric buses and urban delivery vans",
    ),
    WorkloadProfile(
        id="green_h2",
        name="Green H2 PEM Electrolyzer",
        total_mwh_per_day=120.0,
        max_power_mw=12.0,
        min_power_mw=1.0,
        ramp_mw_per_hour=6.0,
        description="Flexible hydrogen production absorbing surplus renewables",
    ),
    WorkloadProfile(
        id="cold_storage",
        name="Industrial Cold-Storage Warehouse",
        total_mwh_per_day=24.0,
        max_power_mw=2.5,
        min_power_mw=0.4,
        ramp_mw_per_hour=1.5,
        description="Thermal flywheel pre-cooling during clean low-carbon windows",
    ),
]


def solve_dispatch_lp(
    effective_cost: np.ndarray,
    total_mwh: float,
    max_power_mw: float,
    min_power_mw: float = 0.0,
    ramp_mw_per_hour: Optional[float] = None,
) -> np.ndarray:
    """Solve exact hourly dispatch LP minimizing sum_t p_t * effective_cost_t.

    Constraints:
    - sum_t p_t == total_mwh
    - min_power_mw <= p_t <= max_power_mw
    - Optional ramp constraint: |p_t - p_{t-1}| <= ramp_mw_per_hour
    """
    c = np.asarray(effective_cost, dtype=np.float64)
    T = len(c)
    min_p = float(min_power_mw)
    max_p = float(max_power_mw)

    if total_mwh < min_p * T - 1e-9 or total_mwh > max_p * T + 1e-9:
        raise ValueError(
            f"Infeasible energy target {total_mwh} MWh for T={T}h with bounds [{min_p}, {max_p}] MW"
        )

    A_eq = np.ones((1, T), dtype=np.float64)
    b_eq = np.array([float(total_mwh)], dtype=np.float64)
    bounds = [(min_p, max_p) for _ in range(T)]

    A_ub = None
    b_ub = None
    if ramp_mw_per_hour is not None and ramp_mw_per_hour < (max_p - min_p):
        rows = []
        rhs = []
        for t in range(1, T):
            r_up = np.zeros(T, dtype=np.float64)
            r_up[t] = 1.0
            r_up[t - 1] = -1.0
            rows.append(r_up)
            rhs.append(float(ramp_mw_per_hour))

            r_dn = np.zeros(T, dtype=np.float64)
            r_dn[t] = -1.0
            r_dn[t - 1] = 1.0
            rows.append(r_dn)
            rhs.append(float(ramp_mw_per_hour))
        A_ub = np.vstack(rows)
        b_ub = np.asarray(rhs, dtype=np.float64)

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed: {res.message}")
    return np.asarray(res.x, dtype=np.float64)


def evaluate_scheduler_out_of_sample(
    test_frame: pd.DataFrame,
    profile: WorkloadProfile,
    lambda_conformal: float = 0.35,
    beta_cost: float = 0.0,
) -> Dict[str, float]:
    """Evaluate realized out-of-sample CO2, cost, and curtailment across all complete 24h test days.

    Compares 4 policies on identical held-out days:
    1. Uniform Flat (24/7 constant load)
    2. Point-Forecast Optimal (uses q50 only, lambda=0)
    3. GridPulse-CP Conformal Risk-Aware (blends (1-lambda)*q50 + lambda*q90)
    4. Clairvoyant Oracle (theoretical upper bound using true realized carbon)
    """
    df = test_frame.copy()
    df["day"] = pd.to_datetime(df["target_time_utc"], utc=True).dt.floor("D")
    has_price = df["price_eur_mwh"].notna().mean() > 0.90

    policies = ["uniform", "point_q50", "gridpulse_cp", "oracle"]
    daily_co2_kg: Dict[str, List[float]] = {k: [] for k in policies}
    daily_cost_eur: Dict[str, List[float]] = {k: [] for k in policies}
    daily_surplus_mwh: Dict[str, List[float]] = {k: [] for k in policies}

    n_days = 0
    for _, grp in df.groupby("day"):
        if len(grp) != 24:
            continue
        n_days += 1
        actual_ci = grp["actual_ci"].to_numpy(dtype=np.float64)  # g/kWh == kg/MWh
        q50 = grp["gp_q50"].to_numpy(dtype=np.float64)
        q90 = grp["gp_q90"].to_numpy(dtype=np.float64)
        surplus_mask = grp["curtail_actual"].to_numpy(dtype=np.float64)
        prices = grp["price_eur_mwh"].to_numpy(dtype=np.float64) if has_price else np.zeros(24)

        p_unif = np.full(24, profile.total_mwh_per_day / 24.0, dtype=np.float64)

        # Normalized carbon + optional cost objective
        c_scale = max(float(np.mean(q50)), 50.0)
        p_scale = max(float(np.mean(np.abs(prices))), 30.0) if has_price else 1.0

        obj_point = (1.0 - beta_cost) * (q50 / c_scale) + (beta_cost * (prices / p_scale) if has_price else 0.0)
        ci_risk = (1.0 - lambda_conformal) * q50 + lambda_conformal * q90
        obj_cp = (1.0 - beta_cost) * (ci_risk / c_scale) + (beta_cost * (prices / p_scale) if has_price else 0.0)
        obj_oracle = (1.0 - beta_cost) * (actual_ci / c_scale) + (beta_cost * (prices / p_scale) if has_price else 0.0)

        scheds = {
            "uniform": p_unif,
            "point_q50": solve_dispatch_lp(
                obj_point, profile.total_mwh_per_day, profile.max_power_mw, profile.min_power_mw, profile.ramp_mw_per_hour
            ),
            "gridpulse_cp": solve_dispatch_lp(
                obj_cp, profile.total_mwh_per_day, profile.max_power_mw, profile.min_power_mw, profile.ramp_mw_per_hour
            ),
            "oracle": solve_dispatch_lp(
                obj_oracle, profile.total_mwh_per_day, profile.max_power_mw, profile.min_power_mw, profile.ramp_mw_per_hour
            ),
        }

        for k, p_vec in scheds.items():
            # g/kWh * MWh == kg CO2
            daily_co2_kg[k].append(float(np.dot(p_vec, actual_ci)))
            daily_surplus_mwh[k].append(float(np.dot(p_vec, surplus_mask)))
            if has_price:
                daily_cost_eur[k].append(float(np.dot(p_vec, prices)))

    unif_co2 = np.asarray(daily_co2_kg["uniform"])
    pt_co2 = np.asarray(daily_co2_kg["point_q50"])
    cp_co2 = np.asarray(daily_co2_kg["gridpulse_cp"])
    orc_co2 = np.asarray(daily_co2_kg["oracle"])

    co2_red_cp_pct = float(100.0 * (1.0 - np.sum(cp_co2) / max(np.sum(unif_co2), 1e-9)))
    co2_red_pt_pct = float(100.0 * (1.0 - np.sum(pt_co2) / max(np.sum(unif_co2), 1e-9)))
    co2_red_orc_pct = float(100.0 * (1.0 - np.sum(orc_co2) / max(np.sum(unif_co2), 1e-9)))
    oracle_capture_pct = float(100.0 * co2_red_cp_pct / max(co2_red_orc_pct, 1e-6))

    # Annualized tonnes CO2 avoided (extrapolated transparently from held-out daily mean * 365)
    annual_tonnes_co2_saved = float((np.mean(unif_co2) - np.mean(cp_co2)) * 365.0 / 1000.0)
    tail_p90_unif = float(np.quantile(unif_co2, 0.90))
    tail_p90_pt = float(np.quantile(pt_co2, 0.90))
    tail_p90_cp = float(np.quantile(cp_co2, 0.90))

    surplus_unif = float(np.mean(daily_surplus_mwh["uniform"]))
    surplus_cp = float(np.mean(daily_surplus_mwh["gridpulse_cp"]))

    res = {
        "profile_id": profile.id,
        "profile_name": profile.name,
        "n_test_days": n_days,
        "daily_mwh": profile.total_mwh_per_day,
        "uniform_mean_kg_co2_day": round(float(np.mean(unif_co2)), 1),
        "point_mean_kg_co2_day": round(float(np.mean(pt_co2)), 1),
        "gridpulse_cp_mean_kg_co2_day": round(float(np.mean(cp_co2)), 1),
        "oracle_mean_kg_co2_day": round(float(np.mean(orc_co2)), 1),
        "co2_reduction_cp_pct": round(co2_red_cp_pct, 2),
        "co2_reduction_point_pct": round(co2_red_pt_pct, 2),
        "co2_reduction_oracle_pct": round(co2_red_orc_pct, 2),
        "oracle_capture_pct": round(oracle_capture_pct, 1),
        "annual_tonnes_co2_saved": round(annual_tonnes_co2_saved, 1),
        "p90_tail_co2_uniform_kg": round(tail_p90_unif, 1),
        "p90_tail_co2_point_kg": round(tail_p90_pt, 1),
        "p90_tail_co2_cp_kg": round(tail_p90_cp, 1),
        "surplus_mwh_day_uniform": round(surplus_unif, 2),
        "surplus_mwh_day_cp": round(surplus_cp, 2),
        "surplus_absorption_lift_x": round(surplus_cp / max(surplus_unif, 1e-6), 2),
    }

    if has_price:
        u_eur = np.asarray(daily_cost_eur["uniform"])
        cp_eur = np.asarray(daily_cost_eur["gridpulse_cp"])
        cost_save_pct = float(100.0 * (1.0 - np.sum(cp_eur) / max(np.sum(u_eur), 1e-9)))
        annual_eur_saved = float((np.mean(u_eur) - np.mean(cp_eur)) * 365.0)
        res["uniform_mean_eur_day"] = round(float(np.mean(u_eur)), 2)
        res["gridpulse_cp_mean_eur_day"] = round(float(np.mean(cp_eur)), 2)
        res["cost_savings_pct"] = round(cost_save_pct, 2)
        res["annual_eur_saved"] = round(annual_eur_saved, 0)
    else:
        res["uniform_mean_eur_day"] = None
        res["gridpulse_cp_mean_eur_day"] = None
        res["cost_savings_pct"] = None
        res["annual_eur_saved"] = None

    return res
