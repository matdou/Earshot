"""Calibrate the "located" verdict on the full-pipeline null runs.

Compares the winning score and lead (margin over the runner-up) of the true e5 cases with those of the null runs
(every answer wrong: window 4 h off, or another day's traffic), and prints for each case its empirical p-value,
p_emp = (1 + #nulls with score >= s) / (N + 1), plus the counts a score floor or a lead floor would give.

Usage: python scripts/history/null_calibration.py results/e5c_runs/cases_dense_v5_probe.jsonl \
           results/e5c_runs/negatives_v5_probe.json [--e5 results/e5c] [--correct-m 1000]
"""
import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("nulls")
    ap.add_argument("--e5", default="results/e5c")
    ap.add_argument("--correct-m", type=float, default=1000.0, help="error under which a case counts as correct")
    a = ap.parse_args()
    nulls = [r for r in json.load(open(a.nulls)) if r["verdict"] != "error"]
    ns = np.array([r["best_score"] for r in nulls])
    nm = np.array([r["margin"] for r in nulls])
    N = len(nulls)
    print(f"{N} null runs: score max {ns.max():.1f}, 90th pct {np.percentile(ns, 90):.1f}, median {np.median(ns):.1f};"
          f" lead max {nm.max():.1f}; old verdict 'located' in {sum(r['verdict'] == 'located' for r in nulls)}")
    for r in sorted(nulls, key=lambda r: -r["best_score"])[:5]:
        print(f"  null {r['name']:45s} score {r['best_score']:5.1f} lead {r['margin']:5.1f} {r['verdict']} p {r['p']:.3f}")
    rows = []
    for line in open(a.cases):
        c = json.loads(line)
        d = glob.glob(f"{a.e5}/case{c['case']:03d}_*/tbd/tbd.json")
        if not d:
            continue
        t = json.load(open(d[0]))
        s, m = t["best"]["score"], t["margin"]
        rows.append(dict(case=c["case"], region=c["region"], score=s, lead=m, err=c.get("err_m"),
                         dt=c.get("start_err_s"), verdict=c["verdict"], p=c["p"],
                         ok=c.get("err_m") is not None and c["err_m"] < a.correct_m,
                         p_emp_score=(1 + (ns >= s).sum()) / (N + 1), p_emp_lead=(1 + (nm >= m).sum()) / (N + 1)))
    rows.sort(key=lambda r: -r["score"])
    print(f"\n{'case':18s} {'score':>6s} {'lead':>6s} {'err_m':>8s} {'dt_s':>6s} ok  old verdict (p)      p_emp score  p_emp lead")
    for r in rows:
        print(f"{r['case']:03d} {r['region']:14s} {r['score']:6.1f} {r['lead']:6.1f} {r['err'] or float('nan'):8.0f} "
              f"{r['dt'] if r['dt'] is not None else float('nan'):6.0f} {'Y' if r['ok'] else '.'}   "
              f"{r['verdict']:10s} ({r['p']:.3f})   {r['p_emp_score']:.3f}        {r['p_emp_lead']:.3f}")
    print("\nfloor on score: located (correct / wrong) among cases, false located among nulls")
    for f in (10, 15, 19, 20, 25):
        loc = [r for r in rows if r["score"] > f]
        print(f"  score > {f:4.1f}: cases {sum(r['ok'] for r in loc)} / {sum(not r['ok'] for r in loc)}, nulls {(ns > f).sum()} of {N}")
    print("floor on score and lead together (score > max null score and lead > max null lead):")
    loc = [r for r in rows if r["score"] > ns.max() and r["lead"] > nm.max()]
    print(f"  cases {sum(r['ok'] for r in loc)} / {sum(not r['ok'] for r in loc)} (correct / wrong)")


if __name__ == "__main__":
    main()
