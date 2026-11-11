"""Summary of the v6 re-scoring (scripts/history/rescore_v6.py): verdicts of the true cases and nulls, and the honesty
check of the likelihood ratios at random wrong hypotheses.

Usage: python scripts/history/summarize_v6.py results/v6/rescore_*.json
"""
import json
import sys

import numpy as np


def main():
    rows = [r for f in sys.argv[1:] for r in json.load(open(f))]
    true = sorted([r for r in rows if r["kind"] == "true"], key=lambda r: r["name"])
    null = sorted([r for r in rows if r["kind"] == "null"], key=lambda r: -r["score"])
    thr = rows[0]["threshold"]
    print(f"threshold (ln N + ln 20) = {thr:.1f}\n")
    print(f"{'true case':26s} {'v6 score':>8s} {'p':>8s} {'verdict':10s} {'err_m':>7s} {'dt':>5s} {'truth':>6s}   v5 (score)")
    for r in true:
        print(f"{r['name']:26s} {r['score']:8.1f} {r['p']:8.2g} {r['verdict']:10s} {r['err_m']:7.0f} {r['start_err_s']:5.0f} "
              f"{r['truth_score']:6.1f}   {r['v5_verdict']} ({r['v5_score']:.1f})")
    ok = [r for r in true if r["err_m"] < 1000]
    loc = [r for r in true if r["verdict"] == "located"]
    print(f"\ncorrect (< 1 km) {len(ok)} of {len(true)}; located {len(loc)} (wrong among them: "
          f"{sum(r['err_m'] >= 1000 for r in loc)})")
    print(f"\nnulls: {len(null)}; located {sum(r['verdict'] == 'located' for r in null)}, "
          f"ambiguous {sum(r['verdict'] == 'ambiguous' for r in null)}; v5 located {sum(r['v5_verdict'] == 'located' for r in null)}")
    for r in null[:6]:
        print(f"  {r['name']:44s} v6 {r['score']:6.1f} (p {r['p']:.2g}, {r['verdict']})   v5 {r['v5_score']:5.1f} {r['v5_verdict']}")
    llr = np.array([x for r in rows for x in r["random_llr"]])
    print(f"\nhonesty check, {len(llr)} random wrong hypotheses ({len(rows)} recordings):")
    print(f"  mean LR {np.mean(np.exp(llr)):.3f} (should be <= ~1), median llr {np.median(llr):.2f}, max llr {llr.max():.1f}")
    for t in (1, 2, 3, 4, 5):
        print(f"  P(llr >= {t}) = {np.mean(llr >= t):.4f}   bound e^-{t} = {np.exp(-t):.4f}")
    per = [(r["name"], np.mean(np.exp(r["random_llr"]))) for r in rows]
    per.sort(key=lambda z: -z[1])
    print("  highest mean LR per recording: " + ", ".join(f"{n} {m:.2f}" for n, m in per[:4]))


if __name__ == "__main__":
    main()
