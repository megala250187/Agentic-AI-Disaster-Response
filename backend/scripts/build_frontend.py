"""Validate and bundle frontend/web static assets into frontend/dist."""

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB_SRC = ROOT / "frontend" / "web"
DIST_DIR = ROOT / "frontend" / "dist"


def build_frontend() -> Path:
    """Verify web assets exist, contain no secret patterns, and copy to frontend/dist."""
    required = ["index.html", "styles.css", "app.js"]
    for name in required:
        file_path = WEB_SRC / name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing required frontend asset: {file_path}")
        content = file_path.read_text(encoding="utf-8")
        if re.search(r"AIza[0-9A-Za-z\-_]{20,}", content):
            raise ValueError(f"Potential API key literal found in {name}")

    html = (WEB_SRC / "index.html").read_text(encoding="utf-8")
    if "leaflet" not in html.lower():
        raise ValueError("index.html must include Leaflet map dependency")

    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    for name in required:
        shutil.copy2(WEB_SRC / name, DIST_DIR / name)

    return DIST_DIR


if __name__ == "__main__":
    out = build_frontend()
    print(f"Frontend build succeeded: {out}")
