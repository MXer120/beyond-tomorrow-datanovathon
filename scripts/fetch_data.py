"""Fetch real 6-month multi-grid datasets (Germany SMARD + UK NESO + Open-Meteo)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridpulse.data_fetch import save_clean_datasets  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    out_dir = ROOT / "data" / "processed"
    print("Fetching real 2026-07-01..2026-12-27 DE-LU (SMARD) + GB (NESO) + Open-Meteo data...")
    de_path, uk_path = save_clean_datasets(out_dir, start_date="2026-07-01", end_date="2026-12-27")
    for label, p in [("Germany DE-LU (SMARD)", de_path), ("UK GB (NESO)", uk_path)]:
        df = pd.read_csv(p)
        print(
            f"{label}: {len(df)} hourly rows, {len(df.columns)} cols, "
            f"{p.stat().st_size / 1024:.1f} KB, "
            f"CI mean={df['carbon_intensity_g_kwh'].mean():.1f} gCO2/kWh "
            f"(min={df['carbon_intensity_g_kwh'].min():.1f}, max={df['carbon_intensity_g_kwh'].max():.1f})"
        )


if __name__ == "__main__":
    main()
