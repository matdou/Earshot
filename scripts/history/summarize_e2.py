"""Summarise E2 trial files: exposure, accuracy, abstention. Usage: python scripts/history/summarize_e2.py DIR [DIR...]"""
import sys

import numpy as np
import pandas as pd


def summarize(path):
    d = pd.read_json(f"{path}/trials.jsonl", lines=True)
    d["heard"] = d.status == "answered"
    d["ok1"] = (d.err_m < 1000) & d.heard
    d["ok200"] = (d.err_m < 200) & d.heard
    d["dmax"] = d.decoy_scores.apply(lambda v: max(v) if isinstance(v, list) and v else np.nan)
    print(f"== {path}  ({len(d)} simulated recordings)")
    g = d.groupby("L").apply(lambda g: pd.Series(dict(
        n=len(g), adsb_flybys=g.n_matchable.mean(), p_ge1=(g.n_matchable >= 1).mean(), p_ge2=(g.n_matchable >= 2).mean(),
        ok_1km=g.ok1.mean(), ok_200m=g.ok200.mean(),
        ok_1km_given_ge1=g[g.n_matchable >= 1].ok1.mean(), ok_1km_given_ge2=g[g.n_matchable >= 2].ok1.mean(),
        med_err_ge2=g[(g.n_matchable >= 2) & g.ok1].err_m.median())), include_groups=False)
    print(g.round(2).to_string())
    for m in [0, 10, 20]:
        acc = d.heard & (d.score > d.dmax + m)
        print(f"  abstain unless score > best decoy + {m}: answered {acc.mean():.2f}, correct@1km among answered "
              f"{d[acc].ok1.mean() if acc.any() else float('nan'):.2f} (n={acc.sum()})")
    return d


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
