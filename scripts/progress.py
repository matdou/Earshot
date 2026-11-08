"""Progress of running searches: one line per tbd_search run (case or negative) with stage and %.

Reads OUT/timings.json, written after every stage by earshot.runtime.StageCache, and OUT/tbd.json (the end).
Usage: python scripts/progress.py [--hours 12] [--all]     (runs touched in the last N hours)
       watch -n 30 python scripts/progress.py        (live)
"""
import argparse
import glob
import json
import os
import re
import time

# rough share of a run's time: load + shortlist ~10 %, scoring the shortlist ~10 %, local search ~80 %
W_LOAD, W_SCORE, W_REFINE = 0.10, 0.10, 0.80
N_REFINE = 10  # as in scripts/tbd_search.py: only the best 10 of the shortlist get a local search


def progress(stages):
    score = [s for s in stages if s["stage"].startswith("score candidate")]
    refine = [s for s in stages if s["stage"].startswith("refine candidate")]
    frac, label = W_LOAD if any(s["stage"] == "shortlist proxy" for s in stages) else 0.0, "loading"
    if score:
        i, n = map(int, re.findall(r"(\d+)/(\d+)", score[-1]["stage"])[0])
        frac, label = W_LOAD + W_SCORE * i / n, f"scoring {i}/{n}"
    if refine:
        i = int(re.findall(r"(\d+)/", refine[-1]["stage"])[0])
        n = N_REFINE
        frac, label = W_LOAD + W_SCORE + W_REFINE * min(i, n) / n, f"local search {i}/{n}"
    return frac, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--all", action="store_true", help="also list finished runs")
    a = ap.parse_args()
    now = time.time()
    paths = glob.glob("results/e5c/case*/tbd/timings.json") + glob.glob("results/negatives/*/timings.json")
    rows = []
    for p in paths:
        age = now - os.path.getmtime(p)
        if age > a.hours * 3600:
            continue
        d = os.path.dirname(p)
        t = json.load(open(p))
        done = os.path.exists(f"{d}/tbd.json") and os.path.getmtime(f"{d}/tbd.json") >= os.path.getmtime(p) - 60
        frac, label = (1.0, "done") if done else progress(t["stages"])
        el = t["elapsed_seconds"]
        eta = f"~{el / frac * (1 - frac) / 60:.0f} min left" if 0.1 < frac < 1 else ""
        rows.append((d, frac, label, el, age, eta))
    for d, frac, label, el, age, eta in sorted(rows, key=lambda r: (r[1] == 1.0, r[0])):
        if frac == 1.0 and not a.all:
            continue
        stale = "  (no update for %.0f min: stopped?)" % (age / 60) if frac < 1 and age > 600 else ""
        bar = "#" * int(frac * 20)
        print(f"{d:55s} [{bar:20s}] {frac * 100:3.0f}%  {label:18s} {el / 60:5.1f} min {eta}{stale}")
    print(f"\n{sum(r[1] == 1.0 for r in rows)}/{len(rows)} runs done (touched in the last {a.hours:g} h)")


if __name__ == "__main__":
    main()
