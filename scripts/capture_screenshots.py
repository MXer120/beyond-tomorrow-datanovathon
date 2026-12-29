"""Start local GridPulse AI web server temporarily, capture headless-Chrome screenshots, and stop server."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOTS_DIR = ROOT / "screenshots"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def wait_for_server(url: str, timeout: float = 10.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Server did not respond at {url}")


def capture_url(url: str, out_png: Path, width: int = 1440, height: int = 1120) -> None:
    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        "--virtual-time-budget=2500",
        f"--screenshot={out_png}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Chrome capture failed for {url}: {res.stderr}")


def main() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    port = 8767
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "serve_demo.py"), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        wait_for_server(f"{base}/index.html")
        targets = [
            ("01_dashboard_de_ai_cluster.png", f"{base}/index.html?grid=DE&h=h6&profile=ai_cluster", 1440, 1340),
            ("02_dashboard_de_green_h2.png", f"{base}/index.html?grid=DE&h=h1&profile=green_h2", 1440, 1340),
            ("03_dashboard_uk_ev_depot.png", f"{base}/index.html?grid=UK&h=h6&profile=ev_depot", 1440, 1340),
        ]
        for fname, url, w, h in targets:
            out_png = SHOTS_DIR / fname
            capture_url(url, out_png, w, h)
            print(f"Captured {out_png.name} ({out_png.stat().st_size / 1024:.1f} KB)")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
        print("Stopped temporary local demo server cleanly.")


if __name__ == "__main__":
    main()
