"""Automated verification suite for GridPulse AI (physics, causality, conformal bounds, LP)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridpulse.models import (  # noqa: E402
    GridPulseConformalStacker,
    evaluate_probabilistic_forecast,
    pinball_loss,
)
from gridpulse.physics import (  # noqa: E402
    betz_wind_capacity_factor,
    build_causal_features,
    compute_grid_carbon_and_physics,
    compute_solar_geometry,
)
from gridpulse.scheduler import (  # noqa: E402
    INDUSTRIAL_PROFILES,
    solve_dispatch_lp,
)


def test_betz_wind_turbine_power_curve_physics() -> None:
    speeds = np.array([0.0, 2.5, 3.0, 7.5, 12.0, 18.0, 25.0, 27.5, 32.0])
    cf = betz_wind_capacity_factor(speeds)
    assert cf[0] == 0.0 and cf[1] == 0.0 and cf[2] == 0.0
    assert 0.10 < cf[3] < 0.20  # ((7.5-3)/9)^3 = 0.125
    assert np.isclose(cf[3], 0.125, atol=1e-9)
    assert cf[4] == 1.0 and cf[5] == 1.0 and cf[6] == 1.0
    assert 0.45 <= cf[7] <= 0.55
    assert cf[8] == 0.0


def test_spencer_solar_geometry_seasonal_and_diurnal() -> None:
    summer_noon = pd.DatetimeIndex(["2026-06-21T11:30:00Z"])
    summer_night = pd.DatetimeIndex(["2026-06-21T23:30:00Z"])
    winter_noon = pd.DatetimeIndex(["2026-12-21T11:30:00Z"])

    g_sn = compute_solar_geometry(summer_noon)
    g_sm = compute_solar_geometry(summer_night)
    g_wn = compute_solar_geometry(winter_noon)

    assert g_sm["clear_sky_ghi_wm2"].iloc[0] == 0.0
    assert g_sn["clear_sky_ghi_wm2"].iloc[0] > 700.0
    assert g_sn["clear_sky_ghi_wm2"].iloc[0] > 3.0 * g_wn["clear_sky_ghi_wm2"].iloc[0]


def test_strict_zero_future_leakage_causal_features() -> None:
    idx = pd.date_range("2026-08-01", periods=300, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "Solar": np.clip(10000 * np.sin(np.arange(300) * np.pi / 12.0), 0, None),
            "Wind onshore": 12000 + 3000 * rng.standard_normal(300),
            "Fossil gas": 8000 + 1000 * rng.standard_normal(300),
            "Fossil hard coal": 5000 + 500 * rng.standard_normal(300),
            "Load": 50000 + 4000 * rng.standard_normal(300),
            "price_eur_mwh": 65.0 + 30.0 * rng.standard_normal(300),
            "wx_north_wind_speed_100m": np.clip(28.0 + 8.0 * rng.standard_normal(300), 1.0, 90.0),
            "wx_north_surface_pressure": 1013.0 + 5.0 * rng.standard_normal(300),
            "wx_south_cloud_cover": np.clip(50.0 + 25.0 * rng.standard_normal(300), 0.0, 100.0),
        },
        index=idx,
    )
    df = compute_grid_carbon_and_physics(df, grid_code="DE")

    # Corrupt ALL rows strictly after cutoff t = 220
    cutoff = idx[220]
    df_perturbed = df.copy()
    mask_future = df_perturbed.index > cutoff
    for col in ["carbon_intensity_g_kwh", "vre_share", "renewable_share", "residual_load_mw", "price_eur_mwh", "wx_north_wind_speed_100m"]:
        df_perturbed.loc[mask_future, col] = 99999.0

    X_orig, _, _, _ = build_causal_features(df, horizon_hours=6, grid_code="DE")
    X_pert, _, _, _ = build_causal_features(df_perturbed, horizon_hours=6, grid_code="DE")

    common_past = X_orig.index[X_orig.index <= cutoff].intersection(X_pert.index)
    assert len(common_past) > 30
    np.testing.assert_allclose(
        X_orig.loc[common_past].to_numpy(),
        X_pert.loc[common_past].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_adaptive_conformal_aci_restores_coverage_under_shift() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test = 300, 500
    # Base model under-covers during test variance shock (3x noise shift)
    y_cal = 250.0 + 15.0 * rng.standard_normal(n_cal)
    p_cal = (np.full(n_cal, 240.0), np.full(n_cal, 250.0), np.full(n_cal, 260.0))

    y_test = 250.0 + 45.0 * rng.standard_normal(n_test)
    p_test = (np.full(n_test, 240.0), np.full(n_test, 250.0), np.full(n_test, 260.0))

    stacker = GridPulseConformalStacker(horizon_hours=6, target_alpha=0.20, aci_gamma=0.04)
    stacker.fit_calibration([p_cal, p_cal], y_cal)

    s_lo, s_med, s_hi = stacker.predict_static_cqr([p_test, p_test])
    a_lo, a_med, a_hi, _ = stacker.predict_adaptive_online([p_test, p_test], y_test_stream=y_test)

    # Non-crossing monotonic quantiles everywhere
    assert np.all(a_lo <= a_med + 1e-9)
    assert np.all(a_med <= a_hi + 1e-9)
    assert np.all(a_lo >= 0.0)

    static_cov = float(np.mean((y_test >= s_lo) & (y_test <= s_hi)))
    aci_cov = float(np.mean((y_test >= a_lo) & (y_test <= a_hi)))
    # Under 3x shock, static CQR severely under-covers while ACI tracks close to 80%
    assert static_cov < 0.55
    assert 0.72 <= aci_cov <= 0.88


def test_highs_lp_scheduler_constraints_and_optimality() -> None:
    rng = np.random.default_rng(99)
    ci = 120.0 + 240.0 * rng.random(24)
    for prof in INDUSTRIAL_PROFILES:
        p_opt = solve_dispatch_lp(
            effective_cost=ci,
            total_mwh=prof.total_mwh_per_day,
            max_power_mw=prof.max_power_mw,
            min_power_mw=prof.min_power_mw,
            ramp_mw_per_hour=prof.ramp_mw_per_hour,
        )
        # Exact energy conservation
        assert np.isclose(np.sum(p_opt), prof.total_mwh_per_day, atol=1e-6)
        # Capacity bounds
        assert np.all(p_opt >= prof.min_power_mw - 1e-6)
        assert np.all(p_opt <= prof.max_power_mw + 1e-6)
        # Ramp-rate constraint
        assert np.all(np.abs(np.diff(p_opt)) <= prof.ramp_mw_per_hour + 1e-6)
        # Strictly beats uniform constant load
        p_unif = np.full(24, prof.total_mwh_per_day / 24.0)
        assert float(np.dot(p_opt, ci)) < float(np.dot(p_unif, ci))


def test_pinball_and_metrics_math() -> None:
    y = np.array([100.0, 200.0, 300.0, 400.0])
    m = evaluate_probabilistic_forecast(y, y - 10.0, y, y + 10.0)
    assert m["mae"] == 0.0
    assert m["cov80"] == 1.0
    assert pinball_loss(y, y, 0.50) == 0.0


def test_offline_sample_csv_feature_pipeline() -> None:
    sample_csv = ROOT / "data" / "sample_de_dec2026.csv"
    if not sample_csv.exists():
        pytest.skip("Sample CSV not generated yet")
    df = pd.read_csv(sample_csv, parse_dates=["timestamp_utc"])
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.set_index("timestamp_utc").sort_index()
    X, y_c, y_curt, meta = build_causal_features(df, horizon_hours=6, grid_code="DE")
    assert len(X) >= 100
    assert not X.isna().any().any()
    assert (y_c > 0).all()
