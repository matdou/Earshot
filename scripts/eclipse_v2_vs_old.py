"""Eclipse sites: detector v2 against the old detector's results (Jules' scripts/archive/eclipse_joint.py and
real_flybys.py, final law arm A of results/ab_law_alt292/summary.json), on the same sites and the same rule.

Sites: hour confirmed when the place chosen without it ranks in the best 5 % of its own map; site placed when >= 3 of
its 4 hours are. Old: ranks_a of ab_law_alt292 (+-5 km at 250 m, score = old likelihood, clock found within +-30 s).
v2: results/eclipse_compare/fine_place_<esid>.json (+-3 km at 250 m, score = passes heard, clock +-10 s around the
site's clock scan; p_mid, ties counted half).
Passes: the old 292 real flybys (results/real_flybys/flybys.csv, propeller aircraft and helicopters, found = z > 4 from
the place chosen without the hour) against v2 on the same aircraft (site, hex, hour) at the volunteers' point and the
file's clock (results/detect_v2/passes_v2_eclipse.parquet, thresholds 5 % false alarm per class).
Output: results/eclipse_v2/sites.csv, flybys.csv, summary.json (offsets in m, no coordinates).
Usage: python -I scripts/eclipse_v2_vs_old.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/eclipse_v2"
BANDS = [0, 1000, 2000, 3000, 4000, 5000, 7000]


def main():
    old = {s["site"]: s for s in json.load(open(ROOT / "results/ab_law_alt292/summary.json"))["sites"]}
    rows = []
    for e, s in sorted(old.items()):
        f = ROOT / f"results/eclipse_compare/fine_place_{e}.json"
        v = json.load(open(f)) if f.exists() else None
        g = v["found_gt"] if v else {}
        rows.append(dict(esid=e, old_hours=s["hours_a"], old_placed=int(s["placed_a"]), old_from_reported_m=s["from_reported_a_m"],
                         v2_hours=v["hours_confirmed"] if v else np.nan, v2_placed=int(v["placed"]) if v else np.nan,
                         v2_from_reported_m=round(float(np.hypot(g["dx_m"], g["dy_m"]))) if v else np.nan,
                         v2_clock_center_s=v["clock_center_s"] if v else np.nan, v2_passes=v["passes"] if v else np.nan,
                         v2_heard_best=v["heard_best"] if v else np.nan))
    S = pd.DataFrame(rows)
    # passes: the old real flybys, matched to v2 by site, aircraft and hour
    fb = pd.read_csv(ROOT / "results/real_flybys/flybys.csv")
    fb["hour_i"] = fb.hour.map({"A": 0, "B": 1, "C": 2, "D": 3})
    P = pd.read_parquet(ROOT / "results/detect_v2/passes_v2_eclipse.parquet")
    thr = {c: float(np.nanpercentile(np.concatenate(P[P.cls == c].z_wrong.values), 95)) for c in P.cls.unique()}
    P["v2_heard"] = [np.isfinite(z) and z > thr[c] for z, c in zip(P.z, P.cls)]
    P["site"], P["hour_i"] = P.unit.astype(int), (P.th_s // 3600).astype(int)
    m = fb.merge(P.groupby(["site", "hex", "hour_i"]).agg(v2_heard=("v2_heard", "max"), v2_slant_m=("slant_m", "min"),
                                                          v2_cls=("cls", "first")).reset_index(), on=["site", "hex", "hour_i"], how="left")
    m["v2_tested"] = m.v2_heard.notna()
    m["band"] = pd.cut(m.range_m, BANDS, right=False).astype(str)
    by = m.groupby("band", observed=True).agg(passes=("found", "size"), old_found=("found", "sum"), v2_tested=("v2_tested", "sum"),
                                              v2_heard=("v2_heard", lambda x: int(x.fillna(False).sum()))).reset_index()
    ran = S.v2_hours.notna()
    summ = dict(sites=len(S), sites_run_v2=int(ran.sum()),
                old=dict(placed=int(S.old_placed[ran].sum()), hours=int(S.old_hours[ran].sum())),
                v2=dict(placed=int(S.v2_placed[ran].sum()), hours=int(S.v2_hours[ran].sum())),
                both_placed=int(((S.old_placed == 1) & (S.v2_placed == 1)).sum()),
                old_only=S.esid[(S.old_placed == 1) & (S.v2_placed == 0)].tolist(),
                v2_only=S.esid[(S.old_placed == 0) & (S.v2_placed == 1)].tolist(),
                thresholds_v2=thr,
                flybys=dict(old_passes=len(m), old_found=int(m.found.sum()), v2_tested=int(m.v2_tested.sum()),
                            v2_heard=int(m.v2_heard.fillna(False).sum()),
                            note="v2 only tests passes within 5 km horizontally, slant < 5 km, <= 3 km high (earshot.contrast.FAR)",
                            by_distance=by.to_dict("records")))
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "sites.csv", index=False)
    m.drop(columns=["bg_logpow", "elev_deg"], errors="ignore").to_csv(OUT / "flybys.csv", index=False)
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=str)
    print(S.to_string(index=False))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
