"""Blind place + start search (track-before-detect): the batch entry point used by the evaluation scripts.
The method lives in earshot/locate.py; for everyday use see `python -m earshot --help`.

Usage: python scripts/tbd_search.py SPEC.npz LOUDNESS.npz DAY.parquet --center LAT LON --half-km 30
           --t-from UNIX --t-to UNIX --dur S --out DIR [--truth LAT LON --true-start UNIX]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot.locate import *  # noqa: E402,F401,F403  (other scripts import the method's functions from here)
from earshot.locate import N_PROXY, N_REFINE, N_SHORT, search  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("loudness")
    ap.add_argument("day")
    ap.add_argument("--center", nargs=2, type=float, required=True)
    ap.add_argument("--half-km", type=float, default=30.0)
    ap.add_argument("--t-from", type=float, required=True)
    ap.add_argument("--t-to", type=float, required=True)
    ap.add_argument("--dur", type=float, required=True, help="recording length (s)")
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--t-step", type=float, default=10.0)
    ap.add_argument("--n-short", type=int, default=N_SHORT)
    ap.add_argument("--map", choices=("curve", "slope"), default="curve",
                    help="shortlist evidence: flyby curve templates (default) or steepness bands")
    ap.add_argument("--n-refine", type=int, default=N_REFINE)
    ap.add_argument("--n-proxy", type=int, default=N_PROXY,
                    help="also search locally around the best N shortlist picks by first-pass (proxy) rank")
    ap.add_argument("--truth", nargs=2, type=float)
    ap.add_argument("--true-start", type=float)
    ap.add_argument("--out", required=True)
    ap.add_argument("--elev", type=float, help="ground elevation in metres; otherwise fetch terrain")
    ap.add_argument("--no-cache", action="store_true", help="recompute instead of resuming checkpoints")
    ap.add_argument("--keep-cache", action="store_true", help="keep the checkpoints after a successful run")
    return ap.parse_args()


def main():
    search(parse_args())


if __name__ == "__main__":
    main()
