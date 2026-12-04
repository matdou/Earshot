"""Numbers and figures of the progress report from the detection table of scripts/detect_v2.py (NYC railcam streams
and A2O hours, true place and clock known; one row per pass within 5 km, z at the true clock and at 24 wrong clock
offsets of 150-900 s).

1. Detection (course topic 4, binary choice): per recording and class, threshold = 95th percentile of z at the wrong
   offsets (5 % false alarm); heard = z above it. Rates by class and distance band; logit of heard on log slant
   range per class, + log height, against a constant per class, by leave-one-recording-out log-likelihood.
2. Verify (decision 1), per hour: S = sum over passes of max(z - threshold, 0) at the true clock; the same at each
   wrong offset; p = (1 + #{wrong offsets with S_w >= S}) / 25. The claim (place, clock) is supported if p <= 0.05,
   i.e. it beats all 24 wrong clocks. A wrong clock, judged the same way against the other 23, is supported about
   1 time in 24 by construction (exchangeable), so the false-support rate is not measured here.
3. Clip length (decision 2): the hour cut into clips of L min (passes by their time of closest approach); the same
   test per clip.
Output: results/progress/summary_<version>.json; figures drafts/figures/fig_detection_<version>.png,
fig_cliplength_<version>.png (untracked drafts). No coordinates.
Usage: python -I scripts/progress_figures.py [--version v2.1]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from earshot import contrast as CT  # noqa: E402

PASSES = ROOT / "results/detect_v2"
OUT = ROOT / "results/progress"
FIG = ROOT / "drafts/figures"
BANDS = [0, 1000, 2000, 3000, 5001]
CLIPS = [5, 10, 20, 30, 60]
SYMMETRIC = False
NAMES = {"prop": "propeller aircraft", "rotor": "helicopters", "jet": "jets"}


def load(version):
    P = pd.read_parquet(PASSES / f"passes_{version}.parquet")
    W = np.stack(P.z_wrong.values).astype(float)
    P["z"] = P.z.astype(float).fillna(-np.inf)
    thr = {}
    for (ds, u, c), idx in P.groupby(["dataset", "unit", "cls"]).groups.items():
        w = W[P.index.get_indexer(idx)].ravel()
        if SYMMETRIC:  # pool the claimed clock with the 24 shifted ones, as scripts/verify_symmetric.py
            w = np.r_[w, P.z.values[P.index.get_indexer(idx)].astype(float)]
        w = w[~np.isnan(w)]
        thr[(ds, u, c)] = float(np.percentile(w, 95)) if len(w) else np.inf
    P["thr"] = [thr[k] for k in zip(P.dataset, P.unit, P.cls)]
    P["heard"] = P.z > P.thr
    W = np.nan_to_num(W, nan=-np.inf)
    P["chance"] = (W > P.thr.values[:, None]).mean(1)
    P["m"] = np.clip(P.z - P.thr, 0, None)
    return P, np.clip(W - P.thr.values[:, None], 0, None)


def logit_fit(X, y):
    def nll(b):
        q = expit(X @ b)
        return -np.sum(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))
    r = optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    return r.x, -r.fun


def detection(P):
    out = {"rates": [], "models": {}}
    for (ds, c), g in P.groupby(["dataset", "cls"]):
        for lo, hi in zip(BANDS[:-1], BANDS[1:]):
            q = g[(g.slant_m >= lo) & (g.slant_m < hi)]
            if len(q):
                out["rates"].append(dict(dataset=ds, cls=c, band_km=f"{lo / 1000:g}-{hi / 1000:.0f}", passes=len(q),
                                         heard=round(float(q.heard.mean()), 3), chance=round(float(q.chance.mean()), 3)))
    D = P[P.slant_m > 0].copy()
    D["ls"] = np.log(D.slant_m / 1000)
    D["la"] = np.log(np.clip(D.alt_m, 30, None) / 1000)
    D["rec"] = D.dataset + ":" + D.unit.astype(str)
    for c, g in D.groupby("cls"):
        y = g.heard.values.astype(float)
        forms = {"constant": np.ones((len(g), 1)), "log distance": np.c_[np.ones(len(g)), g.ls],
                 "log distance + log height": np.c_[np.ones(len(g)), g.ls, g.la],
                 "log distance + dataset": np.c_[np.ones(len(g)), g.ls, (g.dataset == "a2o").astype(float)]}
        res = {}
        for name, X in forms.items():
            b, ll = logit_fit(X, y)
            cv = 0.0
            for r in g.rec.unique():  # leave one recording out
                tr = (g.rec != r).values
                bb, _ = logit_fit(X[tr], y[tr])
                q = expit(X[~tr] @ bb)
                cv += float(np.sum(y[~tr] * np.log(q + 1e-12) + (1 - y[~tr]) * np.log(1 - q + 1e-12)))
            res[name] = dict(k=X.shape[1], loglik=round(ll, 1), aic=round(2 * X.shape[1] - 2 * ll, 1), cv_loglik=round(cv, 1),
                             coef=[round(float(v), 3) for v in b])
        b = res["log distance"]["coef"]
        res["p_heard_at"] = {f"{d:g} km": round(float(expit(b[0] + b[1] * np.log(d))), 3) for d in (0.5, 1, 2, 4)}
        out["models"][c] = dict(passes=len(g), recordings=int(g.rec.nunique()), **res)
    return out


def verify(P, M, minutes=60):
    rows = []
    P = P.assign(clip=(P.th_s // (60 * minutes)).astype(int))
    for (ds, u, k), g in P[(P.th_s >= 0) & (P.th_s < 3600)].groupby(["dataset", "unit", "clip"]):
        S = float(g.m.sum())
        Sw = M[P.index.get_indexer(g.index)].sum(0)
        rows.append(dict(dataset=ds, unit=u, clip=k, passes=len(g), S=S, p=(1 + int((Sw >= S).sum())) / (len(Sw) + 1)))
    return pd.DataFrame(rows)


def figures(P, det, clips, version):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, c in zip(axs, ("prop", "rotor", "jet")):
        for ds, col in (("nyc", "#1f6feb"), ("a2o", "#d97706")):
            g = P[(P.cls == c) & (P.dataset == ds)]
            x, y, lo, hi = [], [], [], []
            for a, b in zip(BANDS[:-1], BANDS[1:]):
                q = g[(g.slant_m >= a) & (g.slant_m < b)]
                if len(q) >= 10:
                    n, p = len(q), q.heard.mean()
                    zq = 1.96
                    cen = (p + zq * zq / (2 * n)) / (1 + zq * zq / n)
                    hw = zq * np.sqrt(p * (1 - p) / n + zq * zq / (4 * n * n)) / (1 + zq * zq / n)
                    x.append((a + min(b, 5000)) / 2000); y.append(p); lo.append(cen - hw); hi.append(cen + hw)
            if x:
                ax.errorbar(x, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt="o", color=col, capsize=3,
                            label=f"{ds.upper()} ({len(g)} passes)")
        b = det["models"][c]["log distance"]["coef"]
        d = np.linspace(0.15, 5, 100)
        ax.plot(d, expit(b[0] + b[1] * np.log(d)), color="0.3", lw=1.5, label="logit in log distance")
        ax.axhline(0.05, color="0.6", ls="--", lw=1)
        ax.text(4.9, 0.065, "chance 5 %", ha="right", fontsize=7, color="0.4")
        ax.set_title(NAMES[c], fontsize=10, loc="left"); ax.set_xlabel("slant distance at closest approach (km)")
        ax.legend(fontsize=7, frameon=False); ax.set_ylim(0, 1)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].set_ylabel("share heard (true place and clock)")
    fig.suptitle(f"Detection vs distance, detector {version} (95 % Wilson intervals)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / f"fig_detection_{version}.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    for ds, col in (("nyc", "#1f6feb"), ("a2o", "#d97706")):
        r = [clips[L][ds]["supported"] for L in CLIPS]
        ax.plot(CLIPS, r, "o-", color=col, lw=2, label=ds.upper())
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(CLIPS); ax.set_xticklabels(CLIPS)
    ax.set_xlabel("clip length (min)"); ax.set_ylabel("true claims supported (p <= 0.05)"); ax.set_ylim(0, 1)
    ax.set_title(f"How long must a clip be? detector {version}", fontsize=10, loc="left"); ax.grid(alpha=0.3); ax.legend(frameon=False)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / f"fig_cliplength_{version}.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=CT.VERSION)
    a = ap.parse_args()
    P, M = load(a.version)
    det = detection(P)
    clips = {}
    for L in CLIPS:
        V = verify(P, M, L)
        clips[L] = {ds: dict(clips=len(g), supported=round(float((g.p <= 0.05).mean()), 3),
                             median_passes=float(g.passes.median())) for ds, g in V.groupby("dataset")}
    res = dict(version=a.version, recordings={ds: int(g.unit.nunique()) for ds, g in P.groupby("dataset")},
               passes={ds: int(len(g)) for ds, g in P.groupby("dataset")}, detection=det, verify_by_clip_minutes=clips)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"summary_{a.version}.json", "w"), indent=1)
    figures(P, det, clips, a.version)
    print(json.dumps({k: res[k] for k in ("recordings", "passes", "verify_by_clip_minutes")}, indent=1))
    for c, m in det["models"].items():
        print(c, m["passes"], {k: (v["cv_loglik"] if isinstance(v, dict) and "cv_loglik" in v else v) for k, v in m.items()
                               if k not in ("passes", "recordings")})


if __name__ == "__main__":
    main()
