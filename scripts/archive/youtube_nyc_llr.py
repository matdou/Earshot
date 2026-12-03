"""Likelihood-ratio score vs count score for finding a stream's clock (nyc20, true position, no per-aircraft offset).

For every close low pass i tested at clock c (cached clock scans of youtube_nyc_clockscan, +-30 min), Y_i = z > the
stream's slack-0 class threshold. Score of clock c:
  count   N(c) = sum Y_i
  LLR     L(c) = sum Y_i log(p_i / a) + (1 - Y_i) log((1 - p_i) / (1 - a))
p_i: detection model logit p = b_class + b_dist log(slant km), fitted at each other stream's best clock (leave one
stream out). a: the stream's own chance rate per class at clocks > 120 s from its best clock (wrong clocks).
For windows of d consecutive hours, a window "finds" the clock if its best c is within 2 s of the stream's clock and
above every c >= 60 s away; the share is reported per d for both scores. Also: L at the stream clock, and the
best L at clocks >= 60 s away (null).
Output: results/youtube_nyc20/llr_summary.json, drafts/figures/fig_duration_llr.png.
Usage: python -I scripts/youtube_nyc_llr.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import special

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402

ROOT = HERE.parents[1]
SPAN = 1800.0
CLS = ["jet", "prop", "rotor"]


def slant_of(vid, k, hexes):
    """Closest 3-D distance (km) of each aircraft to the camera during hour k +-1 h (geometry does not depend on clock)."""
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    t0 = Y.P["t_start"] + k * Y.PIECE
    best = {}
    for s in Y.P["props"] + Y.P["jets"]:
        if s.hex in hexes and s.t[-1] >= t0 - 4000 and s.t[0] <= t0 + Y.PIECE + 4000:
            d = float(np.min(np.linalg.norm(s.xyz - O, axis=1)))
            best[s.hex] = min(best.get(s.hex, 1e9), d)
    return np.array([best.get(h, np.nan) / 1000.0 for h in hexes])


def load_stream(vid):
    Y.load(vid, audio=False)
    thr_f = ROOT / "results/youtube_nyc20/clockscan" / f"{vid}.json"
    thr = json.load(open(thr_f))["thresholds_slack0"]
    hours = []
    for k in range(Y.n_hours(vid)):
        f = next((Y.hour_dir(vid, k) / n for n in ("clockscan_1800.npz", "clockscan_10800.npz")
                  if (Y.hour_dir(vid, k) / n).exists()), None)
        if f is None:
            continue
        z = np.load(f)
        C = z["C"]
        m = np.abs(C) <= SPAN + 1e-6
        Z, cls, hx = z["Z"][:, m], z["cls"], z["hex"]
        keep = np.isin(cls, CLS)
        Z, cls, hx = Z[keep], cls[keep], hx[keep]
        T = np.array([thr.get(c, np.inf) for c in cls])[:, None]
        hours.append(dict(k=k, C=C[m], Z=Z, cls=cls, d=slant_of(vid, k, list(hx)),
                          Yh=np.where(np.isfinite(Z), Z > T, np.nan)))
    return hours


def fit(rows):
    X = np.array([[1, c == "prop", c == "rotor", np.log(d)] for c, d, _ in rows], float)
    y = np.array([r[2] for r in rows], float)
    b = np.zeros(4)
    for _ in range(50):
        p = special.expit(X @ b)
        b = b + np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(4), X.T @ (y - p))
    return b


def scores(h, b, a):
    """count and LLR per clock for one hour."""
    X = np.c_[np.ones(len(h["cls"])), h["cls"] == "prop", h["cls"] == "rotor", np.log(np.clip(h["d"], 0.05, None))]
    p = np.clip(special.expit(X @ b), 1e-3, 1 - 1e-3)
    al = np.array([a[c] for c in h["cls"]])
    w1, w0 = np.log(p / al), np.log((1 - p) / (1 - al))
    w1, w0 = np.nan_to_num(w1), np.nan_to_num(w0)
    Yh = h["Yh"]
    ok = np.isfinite(Yh) & np.isfinite(h["d"])[:, None]
    Yv = np.where(ok, Yh, 0.0)
    N = Yv.sum(0)
    L = (Yv * w1[:, None] + (ok & (Yv == 0)) * w0[:, None]).sum(0)
    return N, L


def main():
    Y.configure("nyc20")
    S = {v: load_stream(v) for v in Y.KEEP}
    c0 = {}
    for v, H in S.items():
        tot = sum(np.nansum(h["Yh"], 0) for h in H)
        c0[v] = float(H[0]["C"][int(np.argmax(tot))])
    # training rows at each stream's clock
    rows = {v: [] for v in S}
    for v, H in S.items():
        for h in H:
            i = int(np.argmin(np.abs(h["C"] - c0[v])))
            for c, d, y in zip(h["cls"], h["d"], h["Yh"][:, i]):
                if np.isfinite(y) and np.isfinite(d):
                    rows[v].append((c, max(d, 0.05), y))
    res = {"score": {}, "duration": {"count": {}, "llr": {}}}
    for v, H in S.items():
        b = fit([r for u in S if u != v for r in rows[u]])
        far = np.abs(H[0]["C"] - c0[v]) > 120
        a = {}
        for c in CLS:
            vals = np.concatenate([h["Yh"][h["cls"] == c][:, far].ravel() for h in H])
            vals = vals[np.isfinite(vals)]
            a[c] = float(np.clip(vals.mean() if len(vals) else 0.05, 0.005, 0.5))
        per = [scores(h, b, a) for h in H]
        C = H[0]["C"]
        i0 = int(np.argmin(np.abs(C - c0[v])))
        g = np.abs(C - c0[v]) >= 60
        Ltot = sum(L for _, L in per)
        res["score"][v] = dict(L_at_clock=float(Ltot[i0]), L_best_60s_away=float(Ltot[g].max()),
                               N_at_clock=float(sum(N for N, _ in per)[i0]), chance=a, beta=b.tolist())
        for d in range(1, len(H) + 1):
            for s0 in range(len(H) - d + 1):
                for name, j in (("count", 0), ("llr", 1)):
                    sc = sum(per[q][j] for q in range(s0, s0 + d))
                    i = int(np.argmax(sc))
                    ok = abs(C[i] - c0[v]) <= 2 and sc[i] > sc[np.abs(C - C[i]) >= 60].max()
                    res["duration"][name].setdefault(d, []).append(bool(ok))
    for name in ("count", "llr"):
        res["duration"][name] = {d: dict(windows=len(x), found=float(np.mean(x))) for d, x in sorted(res["duration"][name].items())}
    json.dump(res, open(ROOT / "results/youtube_nyc20/llr_summary.json", "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for name, col, lab in (("count", "#9c9c9c", "count of aircraft heard"), ("llr", "#257de0", "likelihood ratio")):
        D = res["duration"][name]
        ds = [d for d in D if D[d]["windows"] >= 10]
        ax.plot(ds, [D[d]["found"] for d in ds], color=col, lw=2, marker="o", ms=4, label=lab)
    ax.set_ylim(0, 1)
    ax.set_xlabel("recording length (h)")
    ax.set_ylabel("share of windows whose clock is found")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "drafts/figures/fig_duration_llr.png", dpi=200)
    print(json.dumps(res["duration"], indent=0))


if __name__ == "__main__":
    main()
