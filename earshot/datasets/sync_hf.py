"""Sync the private Earshot dataset (`matdou/earshot-data`) from Hugging Face into the paths the code expects.

Everything the report's experiments read (`data/...`) and the private ground-truth JSONs (`out/batch2_*.json`) are
downloaded and placed where the scripts look for them; nothing has to be moved by hand.

Usage:
  uv run hf auth login                                       # or: export HF_TOKEN=...
  uv run python -m earshot.datasets.sync_hf                  # download everything (~14 GB)
  uv run python -m earshot.datasets.sync_hf --only nyc batch2
  uv run python -m earshot.datasets.sync_hf --list
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from typing import Callable

from huggingface_hub import snapshot_download

REPO_ID = "matdou/earshot-data"

# Private ground-truth files stored next to the batch-2 recordings on HF; scripts read them from out/.
BATCH2_OUT_JSON = {"batch2_pinpoints.json", "batch2_localized.json", "batch2_landmarks.json"}


def _under(dst: str) -> Callable[[Path], Path]:
    return lambda rel: Path(dst) / rel


def _batch2(rel: Path) -> Path:
    """HF `batch2_20261212/` is flat; split it into the three places the code reads from."""
    if len(rel.parts) == 1 and rel.name in BATCH2_OUT_JSON:
        return Path("out") / rel.name
    if len(rel.parts) == 1 and rel.name.startswith("adsb_") and rel.suffix == ".parquet":
        return Path("data/batch2_adsb") / rel.name
    return Path("data/youtube_live_b2") / rel  # site folders (chunks + manifest.jsonl), sites_approx.json, notes


# key -> (HF top-level folder, function mapping a path inside that folder to its local path)
DATASETS: dict[str, tuple[str, Callable[[Path], Path]]] = {
    "winterpark": ("winterpark_20261202", _under("data/winterpark")),
    "manhattan":  ("manhattan_street_20261107", _under("data/manhattan")),
    "a2o":        ("a2o", _under("data/a2o")),
    "conus":      ("conus_adsb", _under("data/conus")),
    "wp_dec7":    ("winterpark_20261207", _under("data/youtube_live/winterpark_eagle_fl")),
    "nyc":        ("nyc_railcam_20251021", _under("data/youtube")),
    "batch2":     ("batch2_20261212", _batch2),
}


def sync(keys: list[str], repo_id: str = REPO_ID) -> None:
    patterns = [f"{DATASETS[k][0]}/*" for k in keys]
    print(f"Downloading {len(keys)} dataset(s) from {repo_id}: {', '.join(keys)}")
    cache_dir = Path(snapshot_download(repo_id=repo_id, repo_type="dataset", allow_patterns=patterns))

    for k in keys:
        hf_sub, route = DATASETS[k]
        src = cache_dir / hf_sub
        if not src.exists():
            print(f"  [skip] {hf_sub} not found in snapshot")
            continue
        n_copied = 0
        for item in src.rglob("*"):
            if not item.is_file():
                continue
            target = route(item.relative_to(src))
            if target.exists() and target.stat().st_size == item.stat().st_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            n_copied += 1
        print(f"  [ok] {k:<12} ({n_copied} new file(s))")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(DATASETS), help="Subset of datasets to sync")
    ap.add_argument("--repo", default=REPO_ID, help=f"HF dataset repo (default: {REPO_ID})")
    ap.add_argument("--list", action="store_true", help="List available dataset keys and exit")
    args = ap.parse_args()

    if args.list:
        for k, (hf_sub, _) in DATASETS.items():
            print(f"  {k:<12} HF: {hf_sub}")
        return

    sync(args.only if args.only else list(DATASETS.keys()), repo_id=args.repo)


if __name__ == "__main__":
    main()
