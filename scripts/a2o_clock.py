"""Clock offset of the A2O recordings: scan one offset c for every aircraft (no per-aircraft slack), -10..+10 s in
0.5 s steps, at the exact sensor positions, with the contrast detector (current version, all classes).

Per hour with raw audio (data/a2o/raw), every close low pass is tested at clock offsets c (the ADS-B time aligned
with the audio is start + c). heard = z > the class threshold of this version (results/bench, as a2o_place).
Score(c) = number of passes heard, summed over all hours, per site (4 sensors) and per sensor.
Per recording (sensor and day), the clock of each hour is found on the OTHER hours of that recording (leave one hour
out, as the nyc20 clocks): best offset of their summed score; hours without another hour of the same recording get 0.
Output: results/a2o_clock/scan.csv (score per offset: all, per site, per sensor), per_hour.csv (score per hour and
offset), loho_clocks.json ({hour: offset s}, used by scripts/bench_detection.py), summary.json.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/a2o_clock.py [--procs 4]
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import a2o_locate as A  # noqa: E402
import a2o_place as PL  # noqa: E402
import bench_detection as B  # noqa: E402
from earshot import datasets as DS  # noqa: E402
from earshot import contrast as CT  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "results/a2o_clock"
C = np.arange(-10.0, 10.0 + 1e-6, 0.5)


def hour(job):
    stem, version, thr = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    CT.use(version)
    sp, segs, O, start = DS.a2o(stem, clock=False)
    n = np.zeros(len(C))
    for seg, sl, th in CT.passes(segs, O, start, float(sp.t[-1])):
        cls = CT.detector_class(seg.type)
        if cls not in thr:
            continue
        st = CT.SETTINGS[cls]
        w = CT._window(sp, seg, O, start, st["window"], st.get("half"))
        if w is None:
            continue
        s = sp.blurred(st["blur"]) if st.get("blur") else sp
        F0, nh = CT.f0_grid(cls, seg.type)
        Z = np.asarray(CT.contrast_z_numba(s, w[0], w[1], F0, nh, -C), float)  # slack s = clock -s, so -C gives clock +C
        with np.errstate(all="ignore"):
            z = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1)
        n += z > thr[cls]
    print(stem, int(n.max()), flush=True)
    return stem, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    thr = PL.thresholds(a.version)
    jobs = [(j[1], a.version, thr) for j in B.jobs_for("a2o", [a.version])]
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(hour, jobs, chunksize=1)
    sites = {s["site"]: s["region"] for s in json.load(open(A.DATA / "sites_exact.json"))["sites"]}
    D = {"all": sum(n for _, n in res)}
    for st, n in res:
        sen = int(st.split("_")[0])
        D[f"site{sites[sen]}"] = D.get(f"site{sites[sen]}", 0) + n
        D[f"sensor{sen}"] = D.get(f"sensor{sen}", 0) + n
    T = pd.DataFrame({"offset_s": C, **D})
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "scan.csv", index=False)
    pd.DataFrame({st: n for st, n in res}, index=C).rename_axis("offset_s").to_csv(OUT / "per_hour.csv")
    loho = {}
    for st, n in res:
        rec = st.rsplit("_", 1)[0]  # sensor_day
        others = [m for s2, m in res if s2 != st and s2.rsplit("_", 1)[0] == rec]
        tot = sum(others) if others else None
        loho[st] = float(C[int(np.argmax(tot))]) if tot is not None and np.max(tot) > 0 else 0.0
    json.dump(loho, open(OUT / "loho_clocks.json", "w"), indent=1)
    best = float(C[int(np.argmax(T["all"]))])
    loso = {}
    for k in [c for c in T.columns if c.startswith("site")]:
        rest = T["all"] - T[k]
        loso[k] = dict(best_without=float(C[int(np.argmax(rest))]), best_alone=float(C[int(np.argmax(T[k]))]), heard_at_best_alone=int(T[k].max()))
    summ = dict(version=a.version, loho_clock_median_s=float(np.median(list(loho.values()))),
                loho_clock_share_within_2s=float(np.mean(np.abs(list(loho.values())) <= 2)), best_offset_s=best, heard_at_best=int(T["all"].max()),
                heard_at_0=int(T["all"][np.argmin(np.abs(C))]), leave_one_site_out=loso)
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
