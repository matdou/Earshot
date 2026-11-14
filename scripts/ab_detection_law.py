"""A/B test of the propeller detection law on the public sites. A: the law fitted on rendered audio (the score's
default; results/eclipse_joint). B: a logit in log r fitted on the real flybys of the other sites
(results/real_flybys/flybys.csv), same maximum range. Each site is rerun with B (scripts/eclipse_joint.py) and
both are judged by the same rule: the place chosen without an hour ranks in the best 5 % of that hour's map.
--law altitude: B is a logit in log r + log altitude (alt_m = height above the recorder at closest approach,
floored at 50 m, in km; key c of the law file, earshot.evidence.p_prop). --all also writes law_all.json, the law
fitted on every flyby (for the false-claim check on rendered cases).
Resumable. Usage: python scripts/ab_detection_law.py [--sites 912,...] [--procs 4] [--law logr|altitude] [--all] [--out results/ab_law]"""
import argparse, json, os, subprocess, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from fit_real_detection import fit  # noqa: E402
from earshot import locate as L  # noqa: E402

SITES = "912,756,917,910,755,921,786,426,762,175,231,281,757,377"


def hours(path):
    j = json.load(open(path))
    return [q["p"] for q in j["leave_one_out"]], j["all"]["from_reported_m"], j["clock_s"]


def law_of(f, kind):
    """The law fitted on flybys f: logit in log r (a, b), or in log r + log altitude (a, b, c)."""
    X = [np.ones(len(f)), np.log(f.range_m.values / 1000.0)]
    if kind == "altitude":
        X.append(np.log(np.maximum(f.alt_m.values, 50.0) / 1000.0))
    b, se, ll = fit(np.stack(X, 1), f.found.values.astype(float))
    law = dict(a=float(b[0]), b=float(b[1]), p_max=0.95, r_max=L.PROP_R, n=len(f), loglik=float(ll), se=[float(v) for v in se])
    if kind == "altitude":
        law["c"] = float(b[2])
    return law


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sites", default=SITES); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--law", choices=("logr", "altitude"), default="logr"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="results/ab_law"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv("results/real_flybys/flybys.csv"); rows = []
    if a.all:
        json.dump(law_of(d, a.law), open(f"{a.out}/law_all.json", "w"))
    for site in [int(x) for x in a.sites.split(",")]:
        pa, da, clock = hours(f"results/eclipse_joint/ESID_{site:04d}.json")
        law = f"{a.out}/law_{site}.json"; json.dump(law_of(d[d.site != site], a.law), open(law, "w"))
        out = f"{a.out}/ESID_{site:04d}.json"
        if not os.path.exists(out):
            subprocess.run([sys.executable, f"{HERE}/eclipse_joint.py", "--site", str(site), "--clock", str(clock), "--procs", str(a.procs),
                            "--out", a.out], env={**os.environ, "EARSHOT_PROP_LAW": law}, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pb, db, _ = hours(out); ha, hb = sum(p <= 0.05 for p in pa), sum(p <= 0.05 for p in pb)
        rows.append(dict(site=site, hours_a=ha, hours_b=hb, placed_a=ha >= 3, placed_b=hb >= 3, from_reported_a_m=da, from_reported_b_m=db,
                         ranks_a=pa, ranks_b=pb))
        print(f"{site}: A {ha}/4 hours ({da:.0f} m from reported)  B {hb}/4 hours ({db:.0f} m)   [{len(rows)} of {len(a.sites.split(','))}]", flush=True)
    json.dump(dict(placed_a=sum(r["placed_a"] for r in rows), placed_b=sum(r["placed_b"] for r in rows), hours_a=sum(r["hours_a"] for r in rows),
                   hours_b=sum(r["hours_b"] for r in rows), sites=rows), open(f"{a.out}/summary.json", "w"), indent=1)
    print(f"placed: A {sum(r['placed_a'] for r in rows)}, B {sum(r['placed_b'] for r in rows)} of {len(rows)}; hours confirmed: A {sum(r['hours_a'] for r in rows)}, B {sum(r['hours_b'] for r in rows)}")


if __name__ == "__main__":
    main()
