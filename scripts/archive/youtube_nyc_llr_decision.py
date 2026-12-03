"""Decision rule of the likelihood-ratio score, checked out of sample (nyc20, true position, one clock per recording).

Per stream and window of d consecutive hours (d = 1, 2, 4, 6, 8), Lambda(c) from youtube_nyc_llr (detection model
fitted leave one stream out). The stream clock c0 is the count's full-stream clock; YmNC and 7e7n have no known clock
(both scores fail) and are left out.

1. Supported threshold (false confirmations): two-fold cross-validation over streams (random halves, 20 repeats).
   On the calibration half, T_sup = 95th percentile of Lambda at wrong clocks (|c - c0| >= 60 s). On the other half:
   false-confirmation rate = share of wrong clocks with Lambda > T_sup (verify, one claimed clock), and the same for
   the max of Lambda over +-30 s around a wrong clock (a claim whose clock is searched). Power = share of true clocks
   above T_sup.
2. Contradicted threshold: Lambda of true claims simulated on the real passes at c0, Y_i ~ Bernoulli(p_i) with a
   stream (day) logit offset ~ N(0, tau^2); tau from the spread of per-stream offsets fitted at c0. T_con = 5th
   percentile. Reported: share of real true windows below T_con, share of real wrong clocks below T_con.
3. KL prediction of the duration curve: per window, mu = sum over passes at c0 of E_H1[term], sigma^2 its variance;
   P(found) ~ Phi((mu - thr_d) / sigma), thr_d = 95th percentile of the max of Lambda over wrong offsets for windows of
   length d (as llr_check). Compared with the measured share (best offset within 2 s of c0 and above every offset
   >= 60 s away).
Output: results/youtube_nyc20/llr_decision.json, drafts/figures/fig_duration_kl.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import special, stats, optimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_nyc_llr as M  # noqa: E402

ROOT = HERE.parents[1]
DS = [1, 2, 4, 6, 8]
NOCLOCK = {"YmNCtnoFoOw", "7e7nSJuHBOs"}


def design(h):
    return np.c_[np.ones(len(h["cls"])), h["cls"] == "prop", h["cls"] == "rotor", np.log(np.clip(h["d"], 0.05, None))]


def main():
    rng = np.random.default_rng(0)
    Y.configure("nyc20")
    S = {v: M.load_stream(v) for v in Y.KEEP}
    c0, rows = {}, {}
    for v, H in S.items():
        c0[v] = float(H[0]["C"][int(np.argmax(sum(np.nansum(h["Yh"], 0) for h in H)))])
        rows[v] = []
        for h in H:
            i = int(np.argmin(np.abs(h["C"] - c0[v])))
            rows[v] += [(c, max(d, 0.05), y) for c, d, y in zip(h["cls"], h["d"], h["Yh"][:, i]) if np.isfinite(y) and np.isfinite(d)]
    vids = [v for v in S if v not in NOCLOCK]
    per, terms, offs = {}, {}, {}
    for v in vids:
        H = S[v]
        b = M.fit([r for u in S if u != v for r in rows[u]])
        far = np.abs(H[0]["C"] - c0[v]) > 120
        a = {}
        for c in M.CLS:
            vals = np.concatenate([h["Yh"][h["cls"] == c][:, far].ravel() for h in H])
            vals = vals[np.isfinite(vals)]
            a[c] = float(np.clip(vals.mean() if len(vals) else 0.05, 0.005, 0.5))
        per[v] = [M.scores(h, b, a)[1] for h in H]
        terms[v] = []
        lin_all, y_all = [], []
        for h in H:
            i0 = int(np.argmin(np.abs(h["C"] - c0[v])))
            y = h["Yh"][:, i0]
            ok = np.isfinite(y) & np.isfinite(h["d"])
            lin = design(h)[ok] @ b
            al = np.array([a[c] for c in h["cls"]])[ok]
            terms[v].append((lin, al))
            lin_all.append(lin)
            y_all.append(y[ok])
        lin_all, y_all = np.concatenate(lin_all), np.concatenate(y_all)
        offs[v] = float(optimize.minimize_scalar(lambda o: np.sum(np.logaddexp(0, lin_all + o) - y_all * (lin_all + o)),
                                                 bounds=(-3, 3), method="bounded").x)
    tau = float(np.std(list(offs.values()), ddof=1))

    def win(v, d):
        H = per[v]
        C = S[v][0]["C"]
        for s0 in range(len(H) - d + 1):
            yield C, sum(H[q] for q in range(s0, s0 + d)), s0

    def sim_lambda(v, s0, d, n=400, tau_=tau):
        out = np.zeros(n)
        for q in range(s0, s0 + d):
            lin, al = terms[v][q]
            o = rng.normal(0, tau_, n)[:, None] if tau_ > 0 else 0.0
            p = np.clip(special.expit(lin[None, :] + o), 1e-3, 1 - 1e-3)
            p0 = np.clip(special.expit(lin), 1e-3, 1 - 1e-3)
            w1, w0 = np.log(p0 / al), np.log((1 - p0) / (1 - al))
            y = rng.random(p.shape) < p
            out += (y * w1 + (~y) * w0).sum(1)
        return out

    res = dict(tau_logit=tau, stream_offsets=offs, streams_used=len(vids), by_d={})
    for d in DS:
        W = {v: list(win(v, d)) for v in vids}
        if sum(len(x) for x in W.values()) < 10:
            continue
        # 1. cross-validated false confirmations
        fpr_v, fpr_s, pw = [], [], []
        for _ in range(20):
            sh = rng.permutation(vids)
            A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]
            for cal, test in ((A, B), (B, A)):
                null = np.concatenate([L[np.abs(C - c0[v]) >= 60] for v in cal for C, L, _ in W[v]])
                T = np.percentile(null, 95)
                fv, fs, tp = [], [], []
                for v in test:
                    for C, L, _ in W[v]:
                        g = np.abs(C - c0[v]) >= 60
                        fv.append(np.mean(L[g] > T))
                        # searched claim: max over +-30 s around wrong clocks spaced 120 s apart
                        cs = C[g][::240]
                        fs += [L[np.abs(C - cc) <= 30].max() > T for cc in cs if np.abs(cc - c0[v]) >= 90]
                        tp.append(L[np.argmin(np.abs(C - c0[v]))] > T)
                fpr_v.append(np.mean(fv))
                fpr_s.append(np.mean(fs))
                pw.append(np.mean(tp))
        # 1b. full rule out of sample: T_sup and T_con both calibrated on one half, applied to the other
        simw = {(v, s0): sim_lambda(v, s0, d, 300) for v in vids for _, _, s0 in W[v]}
        full = {k: [] for k in ("false_sup", "false_con", "false_inc", "true_sup", "true_con", "true_inc")}
        for _ in range(20):
            sh = rng.permutation(vids)
            A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]
            for cal, test in ((A, B), (B, A)):
                Ts = np.percentile(np.concatenate([L[np.abs(C - c0[v]) >= 60] for v in cal for C, L, _ in W[v]]), 95)
                Tc = np.percentile(np.concatenate([simw[(v, s0)] for v in cal for _, _, s0 in W[v]]), 5)
                hi, lo = max(Ts, Tc), min(Ts, Tc)
                fl = np.concatenate([L[np.abs(C - c0[v]) >= 60][::20] for v in test for C, L, _ in W[v]])
                tl = np.array([L[np.argmin(np.abs(C - c0[v]))] for v in test for C, L, _ in W[v]])
                for tag, x in (("false", fl), ("true", tl)):
                    full[tag + "_sup"].append(np.mean(x > hi))
                    full[tag + "_con"].append(np.mean(x < lo))
                    full[tag + "_inc"].append(np.mean((x >= lo) & (x <= hi)))
        full = {**{k: float(np.mean(v)) for k, v in full.items()}, **{k + "_range": [float(min(v)), float(max(v))] for k, v in full.items()}}
        T_all = np.percentile(np.concatenate([L[np.abs(C - c0[v]) >= 60] for v in vids for C, L, _ in W[v]]), 95)
        # 2. contradicted threshold by simulation with day effect
        sims = np.concatenate([sim_lambda(v, s0, d) for v in vids for _, _, s0 in W[v]])
        sims0 = np.concatenate([sim_lambda(v, s0, d, 200, 0.0) for v in vids for _, _, s0 in W[v]])
        T_con, T_con0 = float(np.percentile(sims, 5)), float(np.percentile(sims0, 5))
        true_L = np.array([L[np.argmin(np.abs(C - c0[v]))] for v in vids for C, L, _ in W[v]])
        wrong_L = np.concatenate([L[np.abs(C - c0[v]) >= 60][::20] for v in vids for C, L, _ in W[v]])
        # 3. KL prediction
        mx = [L[np.abs(C - c0[v]) >= 60].max() for v in vids for C, L, _ in W[v]]
        thr_d = float(np.percentile(mx, 95))
        pred, meas = [], []
        for v in vids:
            for C, L, s0 in W[v]:
                mu = var = 0.0
                for q in range(s0, s0 + d):
                    lin, al = terms[v][q]
                    p = np.clip(special.expit(lin), 1e-3, 1 - 1e-3)
                    w1, w0 = np.log(p / al), np.log((1 - p) / (1 - al))
                    mu += np.sum(p * w1 + (1 - p) * w0)
                    var += np.sum(p * (1 - p) * (w1 - w0) ** 2)
                pred.append(stats.norm.cdf((mu - thr_d) / np.sqrt(var + 1e-9)))
                i = int(np.argmax(L))
                meas.append(abs(C[i] - c0[v]) <= 2 and L[i] > L[np.abs(C - C[i]) >= 60].max())
        res["by_d"][d] = dict(
            windows=int(len(true_L)), full_rule_cv=full,
            supported_threshold=float(T_all),
            false_confirm_verify_cv=float(np.mean(fpr_v)), false_confirm_verify_cv_range=[float(min(fpr_v)), float(max(fpr_v))],
            false_confirm_searched_cv=float(np.mean(fpr_s)),
            power_true_above_supported_cv=float(np.mean(pw)),
            contradicted_threshold=T_con, contradicted_threshold_no_day_effect=T_con0,
            true_below_contradicted=float(np.mean(true_L < T_con)), wrong_below_contradicted=float(np.mean(wrong_L < T_con)),
            inconclusive_true=float(np.mean((true_L >= T_con) & (true_L <= T_all))),
            max_wrong_p95=thr_d, kl_predicted_found=float(np.mean(pred)), measured_found=float(np.mean(meas)))
        print(d, json.dumps(res["by_d"][d]), flush=True)
    json.dump(res, open(ROOT / "results/youtube_nyc20/llr_decision.json", "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = sorted(res["by_d"])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(ds, [res["by_d"][d]["measured_found"] for d in ds], color="#257de0", lw=2, marker="o", ms=4, label="measured")
    ax.plot(ds, [res["by_d"][d]["kl_predicted_found"] for d in ds], color="#f47230", lw=2, ls="--", marker="s", ms=4,
            label="predicted (KL + empirical threshold)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("recording length (h)")
    ax.set_ylabel("share of windows whose clock is found")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (ROOT / "drafts/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "drafts/figures/fig_duration_kl.png", dpi=200)


if __name__ == "__main__":
    main()
