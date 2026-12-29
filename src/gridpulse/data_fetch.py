"""Reproducible public open-data fetcher for GridPulse AI.

Fetches 100% free, unauthenticated, publicly licensed grid & meteorological time series:
1. Germany (DE-LU) hourly generation mix, load, and Day-Ahead wholesale price (EUR/MWh)
   from Bundesnetzagentur SMARD (https://www.smard.de, CC-BY 4.0).
2. United Kingdom (GB) 30-min official actual/forecast carbon intensity (gCO2/kWh) and
   generation mix from UK NESO Carbon Intensity API (https://api.carbonintensity.org.uk, CC-BY 4.0).
3. Hourly hub-height (100m) wind speed, gusts, shortwave solar irradiance, DNI, pressure,
   and 2m temperature from Open-Meteo Historical Weather Archive (CC-BY 4.0).
"""

from __future__ import annotations

import datetime as dt
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .physics import compute_grid_carbon_and_physics

USER_AGENT = "GridPulseAI-Research/1.0 (+https://github.com)"

# Bundesnetzagentur SMARD public hourly filter IDs (DE / DE-LU)
SMARD_FILTERS: Dict[str, Tuple[int, str]] = {
    "Load": (410, "DE"),
    "Solar": (4068, "DE"),
    "Wind onshore": (4067, "DE"),
    "Wind offshore": (1225, "DE"),
    "Biomass": (4066, "DE"),
    "Hydro Run-of-River": (1226, "DE"),
    "Fossil brown coal / lignite": (1223, "DE"),
    "Fossil hard coal": (4069, "DE"),
    "Fossil gas": (4071, "DE"),
    "price_eur_mwh": (4169, "DE-LU"),
}


def _http_get_json(url: str, timeout: int = 20, retries: int = 3) -> dict:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def fetch_open_meteo_hourly(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    prefix: str = "wx",
) -> pd.DataFrame:
    """Fetch hourly meteorological variables from Open-Meteo archive (UTC)."""
    vars_list = (
        "shortwave_radiation,direct_normal_irradiance,wind_speed_100m,"
        "wind_speed_10m,wind_gusts_10m,temperature_2m,surface_pressure,cloud_cover"
    )
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}"
        f"&hourly={vars_list}&timezone=UTC"
    )
    payload = _http_get_json(url, timeout=25)
    hourly = payload["hourly"]
    idx = pd.to_datetime(hourly["time"], utc=True)
    data = {}
    for k, v in hourly.items():
        if k == "time":
            continue
        data[f"{prefix}_{k}"] = pd.to_numeric(v, errors="coerce")
    return pd.DataFrame(data, index=idx)


def fetch_smard_de_hourly(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch Bundesnetzagentur SMARD hourly DE generation, load, and DE-LU day-ahead price."""
    t_start = pd.Timestamp(start_date, tz="UTC")
    t_end = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23)
    start_ms = int((t_start - pd.Timedelta(days=8)).timestamp() * 1000)
    end_ms = int((t_end + pd.Timedelta(days=8)).timestamp() * 1000)

    series_map: Dict[str, pd.Series] = {}
    for col_name, (fid, region) in SMARD_FILTERS.items():
        idx_url = f"https://www.smard.de/app/chart_data/{fid}/{region}/index_hour.json"
        idx_obj = _http_get_json(idx_url, timeout=20)
        ts_list = [ts for ts in idx_obj.get("timestamps", []) if start_ms <= ts <= end_ms]
        rows: List[Tuple[int, float]] = []
        for ts in ts_list:
            chunk_url = f"https://www.smard.de/app/chart_data/{fid}/{region}/{fid}_{region}_hour_{ts}.json"
            chunk = _http_get_json(chunk_url, timeout=20)
            for t_ms, val in chunk.get("series", []):
                if val is not None:
                    rows.append((t_ms, float(val)))
        if not rows:
            continue
        s_idx = pd.to_datetime([r[0] for r in rows], unit="ms", utc=True)
        s = pd.Series([r[1] for r in rows], index=s_idx, name=col_name)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        # SMARD generation/load hourly series are in MWh (= average MW over the hour)
        series_map[col_name] = s

    df = pd.DataFrame(series_map).sort_index()
    df = df.loc[(df.index >= t_start) & (df.index <= t_end)].copy()

    # Interpolate isolated 1-2h missing values cleanly while preserving real patterns
    df = df.resample("1h").mean()
    df = df.interpolate(method="time", limit=3)

    # Compute exact IPCC lifecycle carbon intensity & physics
    df = compute_grid_carbon_and_physics(df)

    # Merge Open-Meteo real weather from 2 German hubs (North Sea Wind + Central/South Solar)
    wx_north = fetch_open_meteo_hourly(53.85, 8.70, start_date, end_date, prefix="wx_north")
    wx_south = fetch_open_meteo_hourly(48.78, 11.43, start_date, end_date, prefix="wx_south")
    df = df.join(wx_north, how="left").join(wx_south, how="left")
    return df


def fetch_uk_neso_hourly(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch UK NESO official Carbon Intensity + generation mix (aggregated cleanly to hourly UTC)."""
    cur = dt.date.fromisoformat(start_date)
    end = dt.date.fromisoformat(end_date)

    ci_rows = []
    gen_rows = []
    while cur <= end:
        nxt = min(cur + dt.timedelta(days=28), end + dt.timedelta(days=1))
        s_iso = f"{cur.isoformat()}T00:00Z"
        e_iso = f"{nxt.isoformat()}T00:00Z"

        ci_data = _http_get_json(f"https://api.carbonintensity.org.uk/intensity/{s_iso}/{e_iso}", timeout=20)
        for item in ci_data.get("data", []):
            inten = item.get("intensity", {})
            ci_rows.append(
                {
                    "ts": item["from"],
                    "carbon_intensity_g_kwh": inten.get("actual"),
                    "neso_official_forecast": inten.get("forecast"),
                }
            )

        gen_data = _http_get_json(f"https://api.carbonintensity.org.uk/generation/{s_iso}/{e_iso}", timeout=20)
        for item in gen_data.get("data", []):
            rec = {"ts": item["from"]}
            for g in item.get("generationmix", []):
                rec[f"mix_{g['fuel']}"] = g.get("perc", 0.0)
            gen_rows.append(rec)

        cur = nxt

    df_ci = pd.DataFrame(ci_rows)
    df_ci["ts"] = pd.to_datetime(df_ci["ts"], utc=True)
    df_ci = df_ci.drop_duplicates("ts").set_index("ts").sort_index()

    df_gen = pd.DataFrame(gen_rows)
    df_gen["ts"] = pd.to_datetime(df_gen["ts"], utc=True)
    df_gen = df_gen.drop_duplicates("ts").set_index("ts").sort_index()

    df = df_ci.join(df_gen, how="left")
    # Resample 30-min settlement periods to hourly means aligned with Open-Meteo
    df = df.resample("1h").mean()
    t_start = pd.Timestamp(start_date, tz="UTC")
    t_end = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23)
    df = df.loc[(df.index >= t_start) & (df.index <= t_end)].copy()
    df = df.interpolate(method="time", limit=3)

    # Derived renewable/VRE shares (0..1)
    wind_p = df.get("mix_wind", pd.Series(0.0, index=df.index)).fillna(0.0)
    solar_p = df.get("mix_solar", pd.Series(0.0, index=df.index)).fillna(0.0)
    hydro_p = df.get("mix_hydro", pd.Series(0.0, index=df.index)).fillna(0.0)
    biomass_p = df.get("mix_biomass", pd.Series(0.0, index=df.index)).fillna(0.0)
    gas_p = df.get("mix_gas", pd.Series(0.0, index=df.index)).fillna(0.0)
    nuclear_p = df.get("mix_nuclear", pd.Series(0.0, index=df.index)).fillna(0.0)

    df["vre_share"] = (wind_p + solar_p) / 100.0
    df["renewable_share"] = (wind_p + solar_p + hydro_p + biomass_p) / 100.0
    df["zero_carbon_share"] = (wind_p + solar_p + hydro_p + nuclear_p) / 100.0
    df["fossil_share"] = (gas_p + df.get("mix_coal", pd.Series(0.0, index=df.index)).fillna(0.0)) / 100.0
    # High-renewable surplus regime on GB grid (wind+solar >= 55% of total generation)
    df["is_curtailment_risk"] = (df["vre_share"] >= 0.55).astype(np.int32)

    # Merge Open-Meteo real weather for UK North Sea Wind & Southern Solar
    wx_wind = fetch_open_meteo_hourly(55.50, -1.60, start_date, end_date, prefix="wx_north")
    wx_solar = fetch_open_meteo_hourly(51.30, -1.50, start_date, end_date, prefix="wx_south")
    df = df.join(wx_wind, how="left").join(wx_solar, how="left")
    return df


def save_clean_datasets(
    out_dir: Path,
    start_date: str = "2026-07-01",
    end_date: str = "2026-12-27",
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    de_df = fetch_smard_de_hourly(start_date, end_date)
    de_path = out_dir / "de_grid_hourly.csv"
    de_df.round(4).to_csv(de_path, index_label="timestamp_utc")

    uk_df = fetch_uk_neso_hourly(start_date, end_date)
    uk_path = out_dir / "uk_grid_hourly.csv"
    uk_df.round(4).to_csv(uk_path, index_label="timestamp_utc")
    return de_path, uk_path
