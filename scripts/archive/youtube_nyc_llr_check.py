"""Checks of the likelihood-ratio score (youtube_nyc_llr) before building the report on it.

1. Duration curve: windows per length, stream-bootstrap 95 % CI (streams resampled, not windows), tolerance 2 s vs
   5 s, and two references: the count's full-stream clock, and a common one (the LLR's full-stream clock if within 1 s
   of the count's, else the stream is dropped from the common-reference curve).
2. Failures: L at the clock for each stream; predicted heard (sum p_i) vs observed at the clock; calibration of p
   (leave one stream out) by decile, all streams pooled.
3. Empirical threshold: per window length d, the 95th percentile over windows of the max L at clocks >= 60 s from
   the stream clock (same search). Predicted length T = threshold / (KL per hour), KL per hour = sum over passes at
   the clock of KL(Bern(p_i) || Bern(a)), averaged per stream-hour.
Output: results/youtube_nyc20/llr_check.json, drafts/figures/fig_calibration.png.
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
import youtube_nyc_llr as M  # noqa: E402

ROOT = HERE.parents[1]


def main():
    Y.configure("nyc20")
    S = {v: M.load_stream(v) for v in Y.KEEP}
    c0 = {}
    rows = {}
    for v, H in S.items():
        tot = sum(np.nansum(h["Yh"], 0) for h in H)
        c0[v] = float(H[0]["C"][int(np.argmax(tot))])
        rows[v] = []
        for h in H:
            i = int(np.argmin(np.abs(h["C"] - c0[v])))
            for c, d, y in zip(h["cls"], h["d"], h["Yh"][:, i]):
                if np.isfinite(y) and np.isfinite(d):
                    rows[v].append((c, max(d, 0.05), y))
    per, info, calib = {}, {}, []
    for v, H in S.items():
        b = M.fit([r for u in S if u != v for r in rows[u]])
        far = np.abs(H[0]["C"] - c0[v]) > 120
        a = {}
        for c in M.CLS:
            vals = np.concatenate([h["Yh"][h["cls"] == c][:, far].ravel() for h in H])
            vals = vals[np.isfinite(vals)]
            a[c] = float(np.clip(vals.mean() if len(vals) else 0.05, 0.005, 0.5))
        per[v] = [M.scores(h, b, a) for h in H]
        C = H[0]["C"]
        Lt = sum(L for _, L in per[v])
        i0 = int(np.argmin(np.abs(C - c0[v])))
        pred = obs = 0.0
        kl_h = []
        for h in H:
            X = np.c_[np.ones(len(h["cls"])), h["cls"] == "prop", h["cls"] == "rotor", np.log(np.clip(h["d"], 0.05, None))]
            p = np.clip(special.expit(X @ b), 1e-3, 1 - 1e-3)
            al = np.array([a[c] for c in h["cls"]])
            y = h["Yh"][:, i0]
            ok = np.isfinite(y) & np.isfinite(h["d"])
            pred += p[ok].sum()
            obs += y[ok].sum()
            calib += list(zip(p[ok], y[ok]))
            kl = p * np.log(p / al) + (1 - p) * np.log((1 - p) / (1 - al))
            kl_h.append(float(kl[ok].sum()))
        info[v] = dict(n_hours=len(H), clock_count=c0[v], clock_llr=float(C[int(np.argmax(Lt))]),
                       L_at_clock=float(Lt[i0]), L_best_60s=float(Lt[np.abs(C - c0[v]) >= 60].max()),
                       heard_obs=obs, heard_pred=float(pred), kl_per_hour=float(np.mean(kl_h)))
    C = next(iter(S.values()))[0]["C"]

    def found(v, d, j, tol, ref):
        C = S[v][0]["C"]
        out = []
        for s0 in range(len(per[v]) - d + 1):
            sc = sum(per[v][q][j] for q in range(s0, s0 + d))
            i = int(np.argmax(sc))
            out.append(abs(C[i] - ref) <= tol and sc[i] > sc[np.abs(C - C[i]) >= 60].max())
        return out

    rng = np.random.default_rng(0)
    vids = list(S)
    common = [v for v in vids if abs(info[v]["clock_llr"] - info[v]["clock_count"]) <= 1.0]
    curves = {}
    for tag, tol, use in (("tol2_countref", 2, vids), ("tol5_countref", 5, vids), ("tol2_commonref", 2, common)):
        curves[tag] = {}
        for d in range(1, 11):
            F = {v: {j: found(v, d, j, tol, info[v]["clock_count"] if tag != "tol2_commonref"
                              else (info[v]["clock_count"] + info[v]["clock_llr"]) / 2) for j in (0, 1)} for v in use}
            F = {v: f for v, f in F.items() if len(f[0])}
            if len(F) < 5:
                continue
            nw = sum(len(f[0]) for f in F.values())
            est = {j: np.mean(sum((f[j] for f in F.values()), [])) for j in (0, 1)}
            boot = []
            ks = list(F)
            for _ in range(2000):
                smp = rng.choice(ks, len(ks))
                c_ = sum((F[k][0] for k in smp), [])
                l_ = sum((F[k][1] for k in smp), [])
                boot.append((np.mean(c_), np.mean(l_), np.mean(l_) - np.mean(c_)))
            bt = np.array(boot)
            q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
            curves[tag][d] = dict(streams=len(F), windows=nw, count=float(est[0]), llr=float(est[1]),
                                  count_ci=q(bt[:, 0]), llr_ci=q(bt[:, 1]), diff_ci=q(bt[:, 2]))
    # empirical threshold and KL-predicted length
    thr = {}
    for d in range(1, 11):
        mx = []
        for v in vids:
            for s0 in range(len(per[v]) - d + 1):
                L = sum(per[v][q][1] for q in range(s0, s0 + d))
                C = S[v][0]["C"]
                mx.append(float(L[np.abs(C - info[v]["clock_count"]) >= 60].max()))
        if len(mx) >= 10:
            thr[d] = dict(windows=len(mx), p95_max_wrong=float(np.percentile(mx, 95)))
    t1 = thr[1]["p95_max_wrong"]
    pred_T = {v: (t1 / i["kl_per_hour"] if i["kl_per_hour"] > 0 else None) for v, i in info.items()}
    # calibration figure
    P = np.array(calib)
    edges = np.quantile(P[:, 0], np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(edges, P[:, 0], side="right") - 1, 0, 9)
    cal = [dict(p_mean=float(P[idx == k, 0].mean()), obs=float(P[idx == k, 1].mean()), n=int((idx == k).sum())) for k in range(10)]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.0, 3.8))
    ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls="--")
    ax.plot([c["p_mean"] for c in cal], [c["obs"] for c in cal], color="#257de0", lw=2, marker="o", ms=4)
    ax.set_xlabel("predicted P(detected), leave one stream out")
    ax.set_ylabel("observed share detected")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "drafts/figures/fig_calibration.png", dpi=200)
    res = dict(curves=curves, streams=info, threshold=thr, predicted_hours_at_1h_threshold=pred_T, calibration=cal)
    json.dump(res, open(ROOT / "results/youtube_nyc20/llr_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
