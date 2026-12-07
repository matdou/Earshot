"""Sync the private Earshot dataset (`matdou/earshot-data`) from Hugging Face into local `data/`.

Usage:
  uv run hf auth login
  uv run python -m earshot.datasets.sync_hf                  # download everything (~3.7 GB)
  uv run python -m earshot.datasets.sync_hf --only winterpark manhattan
  uv run python -m earshot.datasets.sync_hf --list
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download

REPO_ID = "matdou/earshot-data"

# Map clean HF top-level folders -> exact local data/ paths expected by earshot & experiments
FOLDER_MAP: dict[str, tuple[str, Path]] = {
    "winterpark": ("winterpark_20261202", Path("data/winterpark")),
    "manhattan":  ("manhattan_street_20261107", Path("data/manhattan")),
    "a2o":        ("a2o", Path("data/a2o")),
    "conus":      ("conus_adsb", Path("data/conus")),
    "wp_dec7":    ("winterpark_20261207", Path("data/youtube_live/winterpark_eagle_fl")),
    "sac_dec7":   ("sacramento_flyway_20261207", Path("data/youtube_live/sacramento_flyway_ca")),
    "ohio_dec7":  ("ohio_backyard_20261207", Path("data/youtube_live/ohio_backyard_oh")),
}


def sync(keys: list[str], repo_id: str = REPO_ID) -> None:
    patterns = [f"{FOLDER_MAP[k][0]}/*" for k in keys]
    print(f"Downloading {len(keys)} dataset(s) from {repo_id}: {', '.join(keys)}")
    cache_dir = Path(snapshot_download(repo_id=repo_id, repo_type="dataset", allow_patterns=patterns))

    for k in keys:
        hf_sub, dst = FOLDER_MAP[k]
        src = cache_dir / hf_sub
        if not src.exists():
            print(f"  [skip] {hf_sub} not found in snapshot")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        n_copied = 0
        for item in src.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src)
                target = dst / rel
                if target.exists() and target.stat().st_size == item.stat().st_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
                n_copied += 1
        print(f"  [ok] {k:<12} -> {dst} ({n_copied} new file(s))")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(FOLDER_MAP), help="Subset of datasets to sync")
    ap.add_argument("--repo", default=REPO_ID, help=f"HF dataset repo (default: {REPO_ID})")
    ap.add_argument("--list", action="store_true", help="List available dataset keys and exit")
    args = ap.parse_args()

    if args.list:
        for k, (hf_sub, dst) in FOLDER_MAP.items():
            print(f"  {k:<12} HF: {hf_sub:<30} -> local: {dst}")
        return

    keys = args.only if args.only else list(FOLDER_MAP.keys())
    sync(keys, repo_id=args.repo)


if __name__ == "__main__":
    main()
