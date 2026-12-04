"""Eclipse sites: placement by a fitted likelihood of detector v2's z (no threshold, no hand-set weights).

Model, per aircraft class c, of z (v2 contrast at one clock for the whole map, the site's clock centre):
  wrong pass   p0(z | c)            = density of z at the 24 wrong clock offsets (kernel density)
  true pass    p1(z | slant, c)     = pi(s) * N(z; m0 + m1 log s, sd) + (1 - pi(s)) * p0(z | c)
               pi(s) = logistic(a + b log s), s = slant at closest approach in km
  i.e. a true pass is heard with a probability that falls with distance; when heard its z is normal, otherwise
  it looks like a wrong pass. Fitted by maximum likelihood on the passes at the volunteers' point of the OTHER
  sites (leave one site out); p0 from the wrong offsets of the same other sites.
Score of a cell = sum over the passes of that cell of log p1(z | slant from that cell) - log p0(z): distant passes
add ~0 by themselves (pi small), a close pass predicted but not seen lowers the score (log(1 - pi) < 0).
Posterior over the grid: exp(score), normalised; 90 % region = smallest set of cells holding 90 % of it.
Tests: leave one hour out as scripts/eclipse_finegrid.py (p_mid <= 0.05, placed at >= 3 of 4 hours), whether the
volunteers' point is inside the 90 % region, the region's area.
Input: the rows cached by scripts/eclipse_finegrid.py --tag place (+-3 km at 250 m); no audio recomputed.
Output: results/eclipse_v2/lik_<esid>.json, lik_summary.csv, lik_fits.json; offsets in m, no coordinates.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_place_lik.py [--sites 175,231] [--procs 2]
"""
import argparse
import json
import multiprocessing as mp
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from earshot import contrast as CT  # noqa: E402
from earshot import datasets as DS  # noqa: E402

PLACE = ROOT / "results/eclipse_compare"
OUT = ROOT / "results/eclipse_v2/archive"
CACHE = DS.ECLIPSE / "lik_cache"
NEAR = np.arange(-10.0, 10.0 + 1e-6, 0.5)  # clock offsets of the cached rows (scripts/eclipse_finegrid.py NEAR)
I0 = int(np.argmin(np.abs(NEAR)))
CLASSES = ("jet", "prop", "rotor")


def table(esid):
    """Per cell and pass: class, slant from that cell (m), z at the map's clock, z at the wrong offsets, hour.
    Cached in data/eclipse_pilot/lik_cache (finding the passes of 625 cells is the slow part)."""
    f = CACHE / f"{esid}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    warnings.simplefilter("ignore")
    j = json.load(open(PLACE / f"fine_place_{esid}.json"))
    c0 = j["clock_center_s"]
    D = np.arange(-j["half_m"], j["half_m"] + 1e-6, j["grid_m"])
    cache = DS.ECLIPSE / "fine_cache" / f"{esid}_{j['half_m']:.0f}_{j['grid_m']:.0f}_c{c0:+g}"
    sp, segs, _, t0 = DS.eclipse(esid)
    t0 += c0
    T = dict(esid=esid, D=D, cells={})
    for a, dx in enumerate(D):
        rows = pickle.load(open(cache / f"row_{a:02d}.pkl", "rb"))
        for b, dy in enumerate(D):
            O = np.array([dx, dy, 1.5])
            info = []
            for seg, s, th in CT.passes(segs, O, t0, float(sp.t[-1]), **CT.FAR):
                c = CT.detector_class(seg.type)
                if c in CT.CLASSES:
                    st = CT.SETTINGS[c]
                    if CT._window(sp, seg, O, t0, st["window"], st.get("half")) is not None:
                        info.append((f"{seg.hex}@{seg.t[0]:.0f}", s))
            assert len(info) == len(rows[b]), (esid, a, b)
            T["cells"][(a, b)] = [(i, k, s, float(z[I0]), np.asarray(z[len(NEAR):], float), int(th // 3600))
                                  for (i, s), (k, z, th) in zip(info, rows[b])]
    CACHE.mkdir(parents=True, exist_ok=True)
    pickle.dump(T, open(f, "wb"))
    return T


class Model:
    """p0 (kernel density of wrong-offset z) and the heard/not-heard mixture for true passes, one per class."""

    def __init__(self, tables):
        self.p0, self.par, self.n = {}, {}, {}
        for c in CLASSES:
            true, wrong = [], []
            for T in tables:
                n = len(T["D"])
                for _, k, s, z, zw, _ in T["cells"][(n // 2, n // 2)]:
                    if k == c and np.isfinite(z):
                        true.append((s / 1000.0, z))
                for (a, b), lst in T["cells"].items():
                    if a % 4 == 0 and b % 4 == 0:  # a sample of cells is plenty for the wrong offsets
                        wrong += [w for _, k, *_, zw, _ in lst if k == c for w in zw[np.isfinite(zw)]]
            self.n[c] = len(true)
            if len(true) < 20 or len(wrong) < 200:
                continue
            w = np.array(wrong)
            kde = stats.gaussian_kde(w)
            self.p0[c] = (kde, 1.0 / len(w))  # floor: a density below one sample per unit z can't be estimated
            S, Z = np.array(true).T
            p0z = self._p0(c, Z)
            mu0, sd0 = float(np.median(w)), float(np.std(w))

            def nll(q):
                a, b, m0, m1, lsd = q
                pi = 1.0 / (1.0 + np.exp(-(a + b * np.log(S))))
                g = stats.norm.pdf(Z, m0 + m1 * np.log(S), np.exp(lsd))
                return -np.sum(np.log(pi * g + (1 - pi) * p0z + 1e-300))

            best = None
            for start in ([0.0, -1.0, mu0 + 3 * sd0, 0.0, np.log(2 * sd0)], [-1.0, -2.0, mu0 + 6 * sd0, -1.0, np.log(4 * sd0)]):
                r = optimize.minimize(nll, start, method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-4, fatol=1e-6))
                if best is None or r.fun < best.fun:
                    best = r
            self.par[c] = best.x

    def _p0(self, c, z):
        kde, floor = self.p0[c]
        return kde(np.atleast_1d(z)) + floor

    def llr(self, c, s_m, z):
        if c not in self.par or not np.isfinite(z):
            return 0.0
        a, b, m0, m1, lsd = self.par[c]
        ls = np.log(s_m / 1000.0)
        pi = 1.0 / (1.0 + np.exp(-(a + b * ls)))
        ratio = stats.norm.pdf(z, m0 + m1 * ls, np.exp(lsd)) / self._p0(c, z)[0]
        return float(np.log(pi * ratio + 1 - pi))

    def describe(self):
        out = {}
        for c, (a, b, m0, m1, lsd) in self.par.items():
            pi = lambda s: float(1 / (1 + np.exp(-(a + b * np.log(s)))))  # noqa: E731
            out[c] = dict(n_true=self.n[c], heard_at_0_5km=round(pi(0.5), 3), heard_at_1km=round(pi(1), 3),
                          heard_at_2km=round(pi(2), 3), heard_at_4km=round(pi(4), 3), z_heard_at_1km=round(float(m0), 2),
                          z_slope_per_log_km=round(float(m1), 2), z_sd=round(float(np.exp(lsd)), 2))
        return out


def p_mid(H, v):
    return float((1 + (H > v).sum() + 0.5 * ((H == v).sum() - 1)) / (H.size + 1))


def region90(S):
    P = np.exp(S - S.max())
    P /= P.sum()
    o = np.sort(P.ravel())[::-1]
    k = int(np.searchsorted(np.cumsum(o), 0.9) + 1)
    return P, P >= o[k - 1], k


def site(args):
    esid, others = args
    warnings.simplefilter("ignore")
    T = table(esid)
    M = Model([table(o) for o in others])
    D = T["D"]
    n = len(D)
    L = {cell: [(i, h, M.llr(k, s, z)) for i, k, s, z, _, h in lst] for cell, lst in T["cells"].items()}
    hours = sorted({h for lst in L.values() for _, h, _ in lst})

    def smap(keep):
        H = np.zeros((n, n))
        for (a, b), lst in L.items():
            H[a, b] = sum(v for _, h, v in lst if keep(h))
        return H

    loho = []
    for h in hours:
        Hin, Hout = smap(lambda x: x != h), smap(lambda x: x == h)
        a, b = np.unravel_index(int(np.argmax(Hin)), Hin.shape)
        loho.append(dict(hour=h, dx_m=float(D[a]), dy_m=float(D[b]), p_mid=round(p_mid(Hout, Hout[a, b]), 4),
                         p_mid_volunteers=round(p_mid(Hout, Hout[n // 2, n // 2]), 4)))
    H = smap(lambda x: True)
    P, R, k = region90(H)
    a, b = np.unravel_index(int(np.argmax(H)), H.shape)
    conf = sum(x["p_mid"] <= 0.05 for x in loho)
    step = float(D[1] - D[0])
    res = dict(esid=esid, fitted_on=others, hours=len(loho), hours_confirmed=conf, placed=bool(len(loho) >= 4 and conf >= 3),
               best_dx_m=float(D[a]), best_dy_m=float(D[b]), best_from_volunteers_m=round(float(np.hypot(D[a], D[b]))),
               volunteers_in_90=bool(R[n // 2, n // 2]), area90_km2=round(k * step * step / 1e6, 2),
               posterior_at_volunteers_cell=float(P[n // 2, n // 2]), leave_one_hour_out=loho, model=M.describe())
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"lik_{esid}.json", "w"), indent=1)
    np.save(OUT / f"lik_{esid}_map.npy", H.astype(np.float32))
    print(esid, "placed" if res["placed"] else "not placed", conf, "of", len(loho), [x["p_mid"] for x in loho],
          f"| in 90 %: {res['volunteers_in_90']}, area {res['area90_km2']} km2, best {res['best_from_volunteers_m']} m", flush=True)
    return res


def summary():
    old = {s["site"]: s for s in json.load(open(ROOT / "results/ab_law_alt292/summary.json"))["sites"]}
    rows = []
    for f in sorted(OUT.glob("lik_*.json")):
        if not f.stem.split("_")[-1].isdigit():
            continue
        r = json.load(open(f))
        e = r["esid"]
        b = json.load(open(OUT / f"place_{e}.json")) if (OUT / f"place_{e}.json").exists() else {}
        o = old.get(e, {})
        rows.append(dict(esid=e, lik_hours=r["hours_confirmed"], of=r["hours"], lik_placed=r["placed"], lik_in90=r["volunteers_in_90"],
                         lik_area90_km2=r["area90_km2"], lik_best_m=r["best_from_volunteers_m"], B_hours=b.get("hours_confirmed"),
                         B_placed=b.get("placed"), old_hours=o.get("hours_a"), old_placed=o.get("placed_a")))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "lik_summary.csv", index=False)
    print(f"{len(S)} sites: likelihood {int(S.lik_placed.sum())} placed, {int(S.lik_hours.sum())} hours, "
          f"volunteers' point in the 90 % region at {int(S.lik_in90.sum())}, median area {S.lik_area90_km2.median()} km2; "
          f"B {int(S.B_placed.fillna(False).sum())} placed, {int(S.B_hours.fillna(0).sum())} hours; "
          f"old {int(S.old_placed.fillna(False).sum())} placed, {int(S.old_hours.fillna(0).sum())} hours")
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    have = sorted(int(f.stem.split("_")[-1]) for f in PLACE.glob("fine_place_*.json"))
    sites = [int(s) for s in a.sites.split(",") if s] or have
    ctx = mp.get_context("fork")
    with ctx.Pool(a.procs) as pool:  # build the per-site tables first (each fit needs the others')
        pool.map(table, have, chunksize=1)
    with ctx.Pool(a.procs) as pool:
        pool.map(site, [(s, [o for o in have if o != s]) for s in sites], chunksize=1)
    json.dump({"all_sites": Model([table(o) for o in have]).describe()}, open(OUT / "lik_fits.json", "w"), indent=1)
    print(summary().to_string(index=False))


if __name__ == "__main__":
    main()
