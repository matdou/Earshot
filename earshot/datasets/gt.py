"""Optional post-hoc ground-truth loader (`<site_dir>/gt.json`).

Kept strictly outside `earshot/search/` so localization algorithms remain 100% blind.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_gt(site_dir: Path) -> tuple[float, float] | None:
    """Return `(lat, lon)` from `<site_dir>/gt.json` if present, else `None`."""
    p = Path(site_dir) / "gt.json"
    if not p.exists():
        return None
    obj = json.loads(p.read_text(encoding="utf-8"))
    if "lat" in obj and "lon" in obj:
        return float(obj["lat"]), float(obj["lon"])
    return None
