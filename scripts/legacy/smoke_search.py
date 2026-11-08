"""Smoke test for event-based search on synthetic straight-line flights.

Usage: python scripts/legacy/smoke_search.py
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from earshot.traffic import Segment
from earshot.sim import SimConfig, simulate, perturb_catalog
from earshot.search import SearchConfig, locate


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rng = np.random.default_rng(0)
    segs = []
    for k, (hd, off, h, v) in enumerate([(90, 700, 500, 55), (20, -1200, 900, 65), (200, 3000, 400, 50), (300, -5000, 800, 60)]):
        t = np.arange(0, 400.0)
        a = np.deg2rad(hd)
        along = v * (t - 200)
        x = along * np.sin(a) + off * np.cos(a)
        y = along * np.cos(a) - off * np.sin(a)
        segs.append(Segment(f"f{k}", "C172", 1e9 + t + 60 * k, np.stack([x, y, np.full_like(t, h)], 1), "adsb"))
    O = np.array([300.0, -200.0, 1.5])
    t0 = 1e9 + 60; t1 = t0 + 300
    cfg = SimConfig()
    rec = simulate(segs, O, t0, t1, cfg, rng)
    print("curves", [(c.source, len(c.t)) for c in rec.curves])
    cat = perturb_catalog(segs, cfg, rng)
    tic = time.time()
    out = locate(rec.curves, cat, t0, t1, 10000.0, SearchConfig(), probe=O[:2])
    print("time", time.time() - tic)
    print("err m", np.linalg.norm(out["xy"] - O[:2]), out["score"], out["probe_score"], out["modes"][:4])


if __name__ == "__main__":
    main()
