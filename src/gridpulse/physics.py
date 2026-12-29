"""Physics-informed solar geometry, Betz wind turbine curve, IPCC emission factors, and causal features.

All emission factors follow IPCC AR5/WGIII median lifecycle gCO2eq/kWh values
(Schlomer et al., 2014, Annex III Table A.III.2).
Strictly causal feature engineering: all grid & weather observations are strictly <= t;
only deterministic calendar and astronomical solar geometry are evaluated at t + H.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Median lifecycle carbon intensity (gCO2eq / kWh) per generation technology
IPCC_EMISSION_FACTORS_G_PER_KWH: Dict[str, float] = {
    "Fossil brown coal / lignite": 1050.0,
    "Fossil hard coal": 820.0,
    "Fossil oil": 650.0,
    "Fossil gas": 490.0,
    "Fossil coal-derived gas": 760.0,
    "Waste": 330.0,
    "Others": 380.0,
    "Biomass": 230.0,
    "Geothermal": 38.0,
    "Hydro Run-of-River": 24.0,
    "Hydro water reservoir": 24.0,
    "Hydro pumped storage": 24.0,
    "Solar": 41.0,
    "Wind onshore": 11.0,
    "Wind offshore": 12.0,
    "Nuclear": 12.0,
}

RENEWABLE_SOURCES = {
    "Solar",
    "Wind onshore",
    "Wind offshore",
    "Hydro Run-of-River",
    "Hydro water reservoir",
    "Biomass",
    "Geothermal",
}

VRE_SOURCES = {"Solar", "Wind onshore", "Wind offshore"}

FOSSIL_SOURCES = {
    "Fossil brown coal / lignite",
    "Fossil hard coal",
    "Fossil oil",
    "Fossil gas",
    "Fossil coal-derived gas",
}

GRID_COORDS: Dict[str, Tuple[float, float]] = {
    "DE": (51.1657, 10.4515),
    "UK": (53.4000, -1.8000),
}


def betz_wind_capacity_factor(wind_speed_ms: np.ndarray) -> np.ndarray:
    """Physics-based IEC Class-II turbine cubic power curve (cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s).

    Input wind speed in m/s (or km/h automatically converted if caller passes m/s;
    Open-Meteo defaults to km/h so caller converts km/h -> m/s via / 3.6).
    """
    v = np.asarray(wind_speed_ms, dtype=np.float64)
    cf = np.zeros_like(v)
    ramp = (v >= 3.0) & (v < 12.0)
    cf[ramp] = ((v[ramp] - 3.0) / 9.0) ** 3
    rated = (v >= 12.0) & (v <= 25.0)
    cf[rated] = 1.0
    # Soft storm cut-out taper 25..30 m/s
    cutout = (v > 25.0) & (v < 30.0)
    cf[cutout] = np.clip(1.0 - (v[cutout] - 25.0) / 5.0, 0.0, 1.0)
    return cf


def compute_solar_geometry(
    timestamps_utc: pd.DatetimeIndex,
    lat_deg: float = 51.1657,
    lon_deg: float = 10.4515,
) -> pd.DataFrame:
    """Compute exact astronomical solar elevation and clear-sky GHI proxy (W/m^2).

    Uses Spencer (1971) Fourier series for declination and equation of time,
    plus Kasten-Young (1989) air-mass optical transmittance.
    """
    doy = timestamps_utc.day_of_year.to_numpy(dtype=np.float64)
    hour_utc = (
        timestamps_utc.hour.to_numpy(dtype=np.float64)
        + timestamps_utc.minute.to_numpy(dtype=np.float64) / 60.0
    )

    gamma = 2.0 * math.pi * (doy - 1.0 + (hour_utc - 12.0) / 24.0) / 365.25

    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )

    tst = (hour_utc * 60.0 + eqtime + 4.0 * lon_deg) % 1440.0
    ha_rad = np.deg2rad(tst / 4.0 - 180.0)
    lat_rad = math.radians(lat_deg)

    cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(ha_rad)
    cos_zenith_pos = np.clip(cos_zenith, 0.0, 1.0)
    zenith_deg = np.rad2deg(np.arccos(np.clip(cos_zenith, -1.0, 1.0)))
    elev_deg = 90.0 - zenith_deg

    ecc = 1.000110 + 0.034221 * np.cos(gamma) + 0.001280 * np.sin(gamma)
    i0 = 1361.0 * ecc

    air_mass = np.where(
        cos_zenith_pos > 1e-4,
        1.0 / (cos_zenith_pos + 0.50572 * np.power(np.clip(96.07995 - zenith_deg, 1.0, 96.0), -1.6364)),
        38.0,
    )
    clear_sky_ghi = np.where(
        cos_zenith_pos > 1e-4,
        i0 * cos_zenith_pos * (0.70 ** np.power(np.clip(air_mass, 0.9, 25.0), 0.678)),
        0.0,
    )
    clear_sky_ramp = (
        np.gradient(clear_sky_ghi) if len(clear_sky_ghi) >= 2 else np.zeros_like(clear_sky_ghi)
    )

    return pd.DataFrame(
        {
            "solar_elev_deg": elev_deg,
            "solar_cos_zenith": cos_zenith_pos,
            "clear_sky_ghi_wm2": clear_sky_ghi,
            "clear_sky_ramp_wm2": clear_sky_ramp,
        },
        index=timestamps_utc,
    )


def compute_grid_carbon_and_physics(df_gen: pd.DataFrame, grid_code: str = "DE") -> pd.DataFrame:
    """Compute lifecycle carbon intensity (gCO2eq/kWh), VRE share, residual load, and solar geometry."""
    out = df_gen.copy()
    lat, lon = GRID_COORDS.get(grid_code, (51.1657, 10.4515))

    total_pos_mw = np.zeros(len(out), dtype=np.float64)
    total_co2_kg_per_h = np.zeros(len(out), dtype=np.float64)
    ren_mw = np.zeros(len(out), dtype=np.float64)
    vre_mw = np.zeros(len(out), dtype=np.float64)
    fossil_mw = np.zeros(len(out), dtype=np.float64)

    for col in out.columns:
        if col in IPCC_EMISSION_FACTORS_G_PER_KWH:
            vals = np.clip(np.nan_to_num(out[col].to_numpy(dtype=np.float64), nan=0.0), 0.0, None)
            ef = IPCC_EMISSION_FACTORS_G_PER_KWH[col]
            total_pos_mw += vals
            total_co2_kg_per_h += vals * ef
            if col in RENEWABLE_SOURCES:
                ren_mw += vals
            if col in VRE_SOURCES:
                vre_mw += vals
            if col in FOSSIL_SOURCES:
                fossil_mw += vals

    if total_pos_mw.max() > 100.0:
        out["total_gen_mw"] = total_pos_mw
        out["renewable_mw"] = ren_mw
        out["vre_mw"] = vre_mw
        out["fossil_mw"] = fossil_mw
        out["carbon_intensity_g_kwh"] = np.where(
            total_pos_mw > 100.0, total_co2_kg_per_h / np.maximum(total_pos_mw, 1e-6), np.nan
        )
        out["renewable_share"] = np.where(
            total_pos_mw > 100.0, ren_mw / np.maximum(total_pos_mw, 1e-6), np.nan
        )
        out["vre_share"] = np.where(
            total_pos_mw > 100.0, vre_mw / np.maximum(total_pos_mw, 1e-6), np.nan
        )

    if "Load" in out.columns and "vre_mw" in out.columns:
        load = out["Load"].to_numpy(dtype=np.float64)
        out["residual_load_mw"] = load - out["vre_mw"].to_numpy(dtype=np.float64)
    elif "fossil_mw" in out.columns:
        out["residual_load_mw"] = out["fossil_mw"]

    geom = compute_solar_geometry(out.index, lat_deg=lat, lon_deg=lon)
    for c in geom.columns:
        out[c] = geom[c].to_numpy()

    if "price_eur_mwh" in out.columns:
        # Clean renewable surplus / low-price dispatch window (VRE >= 45% or Day-Ahead <= 45 EUR/MWh)
        vre_s = out["vre_share"].fillna(0.0) if "vre_share" in out.columns else pd.Series(0.0, index=out.index)
        out["is_curtailment_risk"] = ((out["price_eur_mwh"] <= 45.0) | (vre_s >= 0.45)).astype(np.int32)
        out["is_negative_price"] = (out["price_eur_mwh"] < 0.0).astype(np.int32)

    return out


def build_causal_features(
    df: pd.DataFrame,
    horizon_hours: int,
    grid_code: str = "DE",
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Build strictly causal hourly features at issue time t predicting target at t + horizon_hours.

    ZERO FUTURE LEAKAGE:
    - Every grid measurement (carbon intensity, generation mix, load, price) is strictly <= t.
    - Every meteorological observation (wind speed, radiation, pressure, cloud cover) is strictly <= t.
    - Only deterministic calendar and astronomical solar geometry are computed at target time t + H.
    """
    H = int(horizon_hours)
    lat, lon = GRID_COORDS.get(grid_code, (51.1657, 10.4515))

    y_carbon = df["carbon_intensity_g_kwh"].shift(-H)
    if "price_eur_mwh" in df.columns:
        # Clean renewable surplus / low-price dispatch window (VRE >= 45% or Day-Ahead <= 45 EUR/MWh)
        vre_col = df["vre_share"].fillna(0.0)
        surplus_now = ((df["price_eur_mwh"] <= 45.0) | (vre_col >= 0.45)).astype(np.float64)
        y_curtail = surplus_now.shift(-H)
    elif "is_curtailment_risk" in df.columns:
        y_curtail = df["is_curtailment_risk"].shift(-H)
    else:
        y_curtail = (df["vre_share"].shift(-H) >= 0.55).astype(np.float64)

    target_idx = df.index + pd.Timedelta(hours=H)
    target_geom = compute_solar_geometry(target_idx, lat_deg=lat, lon_deg=lon)
    target_geom.index = df.index
    now_geom = compute_solar_geometry(df.index, lat_deg=lat, lon_deg=lon)

    feats: Dict[str, np.ndarray] = {}

    # 1. Deterministic target-time calendar harmonics
    hour_f = target_idx.hour.to_numpy(dtype=np.float64)
    dow_f = target_idx.day_of_week.to_numpy(dtype=np.float64) + hour_f / 24.0
    doy_f = target_idx.day_of_year.to_numpy(dtype=np.float64) + hour_f / 24.0

    for k in (1, 2, 3):
        feats[f"t_hour_sin_{k}"] = np.sin(2.0 * math.pi * k * hour_f / 24.0)
        feats[f"t_hour_cos_{k}"] = np.cos(2.0 * math.pi * k * hour_f / 24.0)
    for k in (1, 2):
        feats[f"t_dow_sin_{k}"] = np.sin(2.0 * math.pi * k * dow_f / 7.0)
        feats[f"t_dow_cos_{k}"] = np.cos(2.0 * math.pi * k * dow_f / 7.0)
    feats["t_is_weekend"] = np.asarray(target_idx.day_of_week >= 5, dtype=np.float64)

    # 2. Target-time deterministic solar physics
    feats["t_solar_elev_deg"] = target_geom["solar_elev_deg"].to_numpy()
    feats["t_clear_sky_ghi"] = target_geom["clear_sky_ghi_wm2"].to_numpy()
    feats["t_clear_sky_ramp"] = target_geom["clear_sky_ramp_wm2"].to_numpy()
    feats["delta_clear_sky_ghi"] = (
        target_geom["clear_sky_ghi_wm2"].to_numpy() - now_geom["clear_sky_ghi_wm2"].to_numpy()
    )

    # 3. Strictly causal carbon intensity & renewable share lags (<= t)
    ci = df["carbon_intensity_g_kwh"]
    vre_s = df["vre_share"]
    ren_s = df["renewable_share"]

    for lh in (0, 1, 2, 3, 6, 12, 24, 48, 72, 168):
        feats[f"ci_lag_{lh}h"] = ci.shift(lh).to_numpy()
    for lh in (0, 1, 3, 6, 24, 168):
        feats[f"vre_share_lag_{lh}h"] = vre_s.shift(lh).to_numpy()
        feats[f"ren_share_lag_{lh}h"] = ren_s.shift(lh).to_numpy()

    # Target-aligned same-hour-yesterday and same-hour-last-week (strictly <= t!)
    if H <= 24:
        b24 = 24 - H
        feats["ci_same_hour_yesterday"] = ci.shift(b24).to_numpy()
        feats["vre_same_hour_yesterday"] = vre_s.shift(b24).to_numpy()
    if H <= 168:
        b168 = 168 - H
        feats["ci_same_hour_lastweek"] = ci.shift(b168).to_numpy()
        feats["vre_same_hour_lastweek"] = vre_s.shift(b168).to_numpy()

    # 4. Ramp rates & rolling volatility regimes (strictly <= t)
    for dh in (1, 3, 6, 24):
        feats[f"ci_diff_{dh}h"] = (ci - ci.shift(dh)).to_numpy()
        feats[f"vre_diff_{dh}h"] = (vre_s - vre_s.shift(dh)).to_numpy()
    for wh in (6, 24, 72, 168):
        feats[f"ci_roll_mean_{wh}h"] = ci.rolling(wh, min_periods=max(2, wh // 2)).mean().to_numpy()
        feats[f"ci_roll_std_{wh}h"] = ci.rolling(wh, min_periods=max(2, wh // 2)).std().to_numpy()
        feats[f"vre_roll_mean_{wh}h"] = vre_s.rolling(wh, min_periods=max(2, wh // 2)).mean().to_numpy()
        feats[f"vre_roll_std_{wh}h"] = vre_s.rolling(wh, min_periods=max(2, wh // 2)).std().to_numpy()

    # 5. Grid-specific generation & load physics (strictly <= t)
    if "residual_load_mw" in df.columns:
        rl = df["residual_load_mw"]
        for lh in (0, 1, 3, 6, 24):
            feats[f"resload_lag_{lh}h"] = rl.shift(lh).to_numpy()
        feats["resload_ramp_3h"] = (rl - rl.shift(3)).to_numpy()
        feats["resload_roll_24h"] = rl.rolling(24, min_periods=12).mean().to_numpy()
        if H <= 24:
            feats["resload_same_hour_yesterday"] = rl.shift(24 - H).to_numpy()

    for col_name, key in [
        ("Wind onshore", "wind_on"),
        ("Wind offshore", "wind_off"),
        ("Solar", "solar"),
        ("Fossil gas", "gas"),
        ("Fossil brown coal / lignite", "lignite"),
        ("Load", "load"),
        ("mix_wind", "mix_wind"),
        ("mix_solar", "mix_solar"),
        ("mix_gas", "mix_gas"),
        ("mix_nuclear", "mix_nuclear"),
        ("mix_imports", "mix_imports"),
    ]:
        if col_name in df.columns:
            s = df[col_name]
            feats[f"{key}_now"] = s.to_numpy()
            feats[f"{key}_ramp_3h"] = (s - s.shift(3)).to_numpy()
            feats[f"{key}_roll_24h"] = s.rolling(24, min_periods=12).mean().to_numpy()

    if "price_eur_mwh" in df.columns:
        pr = df["price_eur_mwh"]
        feats["price_now"] = pr.to_numpy()
        feats["price_lag_24h"] = pr.shift(24).to_numpy()
        feats["price_roll_24h"] = pr.rolling(24, min_periods=12).mean().to_numpy()
        feats["price_roll_min_24h"] = pr.rolling(24, min_periods=12).min().to_numpy()
        if H <= 24:
            feats["price_same_hour_yesterday"] = pr.shift(24 - H).to_numpy()

    # 6. Meteorological Betz-curve wind & barometric pressure physics (strictly <= t!)
    for pfx in ("wx_north", "wx_south"):
        w100_col = f"{pfx}_wind_speed_100m"
        if w100_col in df.columns:
            # Open-Meteo wind speeds are in km/h -> convert to m/s
            v_ms = df[w100_col].to_numpy(dtype=np.float64) / 3.6
            betz_cf = betz_wind_capacity_factor(v_ms)
            betz_s = pd.Series(betz_cf, index=df.index)
            feats[f"{pfx}_wind100_ms"] = v_ms
            feats[f"{pfx}_betz_cf"] = betz_cf
            feats[f"{pfx}_betz_ramp_3h"] = (betz_s - betz_s.shift(3)).to_numpy()
            feats[f"{pfx}_betz_ramp_6h"] = (betz_s - betz_s.shift(6)).to_numpy()
            feats[f"{pfx}_betz_roll_24h"] = betz_s.rolling(24, min_periods=12).mean().to_numpy()

        pres_col = f"{pfx}_surface_pressure"
        if pres_col in df.columns:
            ps = df[pres_col]
            feats[f"{pfx}_pressure"] = ps.to_numpy()
            # Barometric tendency dp/dt predicts approaching Atlantic wind storms!
            feats[f"{pfx}_pressure_diff_6h"] = (ps - ps.shift(6)).to_numpy()
            feats[f"{pfx}_pressure_diff_12h"] = (ps - ps.shift(12)).to_numpy()

        sw_col = f"{pfx}_shortwave_radiation"
        cc_col = f"{pfx}_cloud_cover"
        if sw_col in df.columns:
            sw = df[sw_col]
            feats[f"{pfx}_sw_now"] = sw.to_numpy()
            feats[f"{pfx}_sw_roll_6h"] = sw.rolling(6, min_periods=3).mean().to_numpy()
        if cc_col in df.columns:
            cc = df[cc_col]
            feats[f"{pfx}_cloud_now"] = cc.to_numpy()
            # Clear-sky physics interaction: observed sky clarity * target astronomical GHI
            clarity = np.clip(1.0 - cc.rolling(6, min_periods=1).mean().to_numpy() / 100.0, 0.05, 1.0)
            feats[f"{pfx}_phys_solar_forecast"] = clarity * target_geom["clear_sky_ghi_wm2"].to_numpy()

        t2_col = f"{pfx}_temperature_2m"
        if t2_col in df.columns:
            t2 = df[t2_col]
            feats[f"{pfx}_temp2m"] = t2.to_numpy()
            # Heating degree proxy (cold snaps drive gas/coal heating load!)
            feats[f"{pfx}_hdd_proxy"] = np.clip(18.0 - t2.to_numpy(), 0.0, None)

    X = pd.DataFrame(feats, index=df.index)
    valid = X.notna().all(axis=1) & y_carbon.notna() & y_curtail.notna()

    meta_dict = {
        "issue_time_utc": df.index[valid],
        "target_time_utc": target_idx[valid],
        "vre_share_target": df["vre_share"].shift(-H)[valid].to_numpy(),
        "price_target_eur_mwh": (
            df["price_eur_mwh"].shift(-H)[valid].to_numpy()
            if "price_eur_mwh" in df.columns
            else np.full(int(valid.sum()), np.nan)
        ),
        "neso_official_forecast": (
            df["neso_official_forecast"].shift(-H)[valid].to_numpy()
            if "neso_official_forecast" in df.columns
            else np.full(int(valid.sum()), np.nan)
        ),
    }
    meta = pd.DataFrame(meta_dict, index=df.index[valid])
    return X.loc[valid].copy(), y_carbon.loc[valid].copy(), y_curtail.loc[valid].astype(np.int32).copy(), meta
