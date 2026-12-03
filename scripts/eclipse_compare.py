"""Eclipse sites: the places found by the earlier joint search (results/real_flybys/places.json of the
jules/progress-report branch) against ours (results/eclipse_search, detector v2) and the volunteers' point, all judged
with detector v2 on the same 4 h of audio.

Per site and per point (volunteers' point, earlier search, ours): every close low pass (within 5 km) is tested at
clock offsets -30..+30 s (0.5 s) and at 24 wrong offsets (150-900 s either side); thresholds per class = 95th
percentile of z at the wrong offsets of all three points (one threshold per site, so the points are judged alike);
score(c) = passes heard at clock c.
Output: results/eclipse_compare/summary.csv, curves_<esid>.npz (offsets in m east/north of the volunteers' point; no
coordinates); drafts/figures/fig_eclipse_compare.png.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_compare.py PLACES.json [--sites 912,921] [--procs 4] [--plot-only]
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eclipse_search as E  # noqa: E402
from earshot import contrast as CT  # noqa: E402
from earshot.adsb import flights, load_box  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "results/eclipse_compare"
NEAR = np.arange(-30.0, 30.0 + 1e-6, 0.5)
WRONG = np.concatenate([-np.linspace(150, 900, 12), np.linspace(150, 900, 12)])
SITES = "912,921,756,910,917,755"
PLACES = {}


def ours(esid):
    f = E.OUT / f"site_{esid}_{E.HOURS}h.json"
    j = json.load(open(f)) if f.exists() else {}
    if "clock_s" not in j:
        return None
    return float(j["best_dx_m"]), float(j["best_dy_m"]), float(j["clock_s"])


def site(esid):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    S = pd.read_csv(E.DATA / "sites.csv").set_index("esid").loc[esid]
    wav = sorted((E.DATA / f"ESID_{esid}").glob(f"*_{E.HOURS}h.opus"))[0]
    x = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-ar", str(CT.FS), "-f", "f32le", "-"],
                                     capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    t0 = datetime.strptime(wav.name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    sp = CT.Spec(x)
    del x
    lat, lon = float(S.lat), float(S.lon)
    lo, hi = t0 - 3600.0, t0 + float(sp.t[-1]) + 3600.0
    segs = flights(load_box(str(E.ADSB), lat, lon, 12.0, lo, hi), lat, lon, 12.0, lo, hi,
                   ground_m=float(elevation(lat, lon)), keep=("prop", "rotor", "unknown", "jet"))
    J = PLACES[str(esid)]
    pts = {"volunteers": (0.0, 0.0), "earlier": tuple(J["all"])}
    o = ours(esid)
    if o is not None:
        pts["ours"] = o[:2]
    shifts = np.concatenate([NEAR, WRONG])
    per = {}
    for name, (dx, dy) in pts.items():
        O = np.array([dx, dy, 1.5])
        rows = []
        for seg, sl, th in CT.passes(segs, O, t0, float(sp.t[-1]), **E.FAR):
            c = CT.detector_class(seg.type)
            if c in ("jet", "prop", "rotor"):
                z = E.zrow(sp, seg, O, t0, c, shifts)
                if z is not None:
                    rows.append((c, z))
        per[name] = rows
    allrows = [r for rows in per.values() for r in rows]
    thr = {}
    for c in {c for c, _ in allrows}:
        w = np.concatenate([z[len(NEAR):] for k, z in allrows if k == c])
        thr[c] = float(np.percentile(w[np.isfinite(w)], 95))
    out, curves = [], {}
    for name, rows in per.items():
        n = np.zeros(len(NEAR)) if not rows else sum((z[:len(NEAR)] > thr[c]).astype(float) for c, z in rows)
        wrong = np.zeros(len(WRONG)) if not rows else sum((z[len(NEAR):] > thr[c]).astype(float) for c, z in rows)
        curves[name] = n
        ib = int(np.argmax(n))
        out.append(dict(esid=esid, point=name, dx_m=pts[name][0], dy_m=pts[name][1], from_volunteers_m=round(float(np.hypot(*pts[name]))),
                        passes=len(rows), best_clock_s=float(NEAR[ib]), heard_best=int(n[ib]), heard_at_0=int(n[len(NEAR) // 2]),
                        heard_wrong_mean=round(float(wrong.mean()), 2), heard_wrong_max=int(wrong.max()),
                        earlier_clock_s=float(J["clock_s"]) if name == "earlier" else np.nan))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"curves_{esid}.npz", offsets=NEAR, **curves, **{f"pt_{k}": np.array(v) for k, v in pts.items()})
    print(out, flush=True)
    return out


def plot(sites):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = pd.read_csv(OUT / "summary.csv")
    col = {"volunteers": "#7f8c8d", "earlier": "#257de0", "ours": "#f47230"}
    lab = {"volunteers": "volunteers' point", "earlier": "earlier search (joint, props)", "ours": "ours (v2)"}
    fig, axs = plt.subplots(len(sites), 2, figsize=(10, 3.1 * len(sites)), gridspec_kw=dict(width_ratios=[1, 1.5]), squeeze=False)
    for (axm, axc), esid in zip(axs, sites):
        f = OUT / f"curves_{esid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        g = E.OUT / f"grid_{esid}.npy"
        if g.exists():
            G = np.load(g)
            step = 6000.0 / (G.shape[0] - 1)
            im = axm.imshow(G.T, origin="lower", extent=[-3000 - step / 2, 3000 + step / 2] * 2, cmap="Greys")
            fig.colorbar(im, ax=axm, fraction=0.04, label="heard (our search)")
        for k in ("volunteers", "earlier", "ours"):
            if f"pt_{k}" in z:
                x, y = z[f"pt_{k}"]
                axm.plot(x, y, "o", ms=9, mfc=col[k], mec="white", label=lab[k])
                r = D[(D.esid == esid) & (D.point == k)].iloc[0]
                axc.plot(z["offsets"], z[k], color=col[k], lw=1.6,
                         label=f"{lab[k]}: {r.heard_best} heard at {r.best_clock_s:+.1f} s (wrong clocks: mean {r.heard_wrong_mean}, max {r.heard_wrong_max})")
        axm.set_xlim(-3200, 3200)
        axm.set_ylim(-3200, 3200)
        axm.set_aspect("equal")
        axm.set_title(f"ESID {esid}: places (m east / north of the volunteers' point)", fontsize=8, loc="left")
        axm.tick_params(labelsize=7)
        axc.set_title(f"ESID {esid}: passes heard (v2) vs clock offset, at each place", fontsize=8, loc="left")
        axc.set_xlabel("clock offset (s)", fontsize=8)
        axc.tick_params(labelsize=7)
        axc.legend(frameon=False, fontsize=6.5, loc="upper left")
        axc.set_ylim(0, None)
    axs[0][0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    (ROOT / "drafts/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "drafts/figures/fig_eclipse_compare.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("places")
    ap.add_argument("--sites", default=SITES)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    PLACES.update(json.load(open(a.places)))
    sites = [int(s) for s in a.sites.split(",") if s]
    if not a.plot_only:
        with mp.get_context("fork").Pool(a.procs) as pool:
            res = pool.map(site, sites, chunksize=1)
        D = pd.DataFrame(sum(res, []))
        D.to_csv(OUT / "summary.csv", index=False)
        print(D.to_string(index=False))
    plot(sites)


if __name__ == "__main__":
    main()
