"""Figures and count tests for the progress report (drafts/, not in git), from saved results only.

  fig_heard_vs_distance.png  share of close low passes detected vs slant distance, per class, one clock per stream, at the
                             stream clock and at wrong clocks (chance), logistic fit on log distance (clockscan caches)
  fig_clock_scan.png         number of aircraft heard vs one clock offset for all aircraft, 81zx (clockscan_81zx.csv)
  counts (in results/youtube_nyc20/report_numbers.json, with every other number): close low passes per stream-hour, Poisson vs negative binomial
Output: drafts/figures/. Usage: python -I scripts/report_figures.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R, OUT = ROOT / "results/youtube_nyc20", ROOT / "drafts/figures"
COL = {"jet": "#257de0", "prop": "#f47230", "rotor": "#00b894"}
INK, MUTED = "#191919", "#9c9c9c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def logit_fit(x, y):
    X = np.c_[np.ones_like(x), np.log(x)]

    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z)
    return optimize.minimize(nll, np.zeros(2), method="BFGS").x


def one_clock_passes():
    """(class, slant km, detected) at each stream's clock and at wrong clocks (> 120 s), one clock per stream, no
    per-aircraft offset (clock scans of youtube_nyc_clockscan)."""
    import sys
    sys.path[:0] = [str(ROOT / "scripts/archive"), str(ROOT / "scripts"), str(ROOT)]
    import youtube_eval as Yv
    import youtube_nyc_llr as Ml
    Yv.configure("nyc20")
    T, N = [], []
    for v in Yv.KEEP:
        H = Ml.load_stream(v)
        c0 = float(H[0]["C"][int(np.argmax(sum(np.nansum(h["Yh"], 0) for h in H)))])
        for h in H:
            i0 = int(np.argmin(np.abs(h["C"] - c0)))
            far = np.abs(h["C"] - c0) > 120
            for c, d, y, yf in zip(h["cls"], h["d"], h["Yh"][:, i0], h["Yh"][:, far]):
                if np.isfinite(d) and np.isfinite(y):
                    T.append((c, max(d, 0.05), y))
                if np.isfinite(d):
                    yf = yf[np.isfinite(yf)]
                    if len(yf):
                        N.append((c, float(yf.mean())))
    return pd.DataFrame(T, columns=["cls", "d", "y"]), pd.DataFrame(N, columns=["cls", "y"])


def fig_heard():
    TT, NN = one_clock_passes()
    bins = np.array([300, 600, 800, 1000, 1200, 1500])
    mid = np.sqrt(bins[:-1] * bins[1:])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    out = {}
    for cls, c in COL.items():
        T = TT[TT.cls == cls].rename(columns={"y": "heard_contrast"}).assign(slant_m=lambda x: x.d * 1000)
        N = NN[NN.cls == cls].rename(columns={"y": "heard_contrast"})
        b = logit_fit(T.slant_m.values.astype(float), T.heard_contrast.values.astype(float))
        xs = np.linspace(300, 1500, 100)
        ax.plot(xs, special.expit(b[0] + b[1] * np.log(xs)), color=c, lw=2)
        g = pd.cut(T.slant_m, bins)
        r = T.groupby(g, observed=False).heard_contrast.agg(["mean", "size"])
        keep = r["size"].values >= 10  # bins with fewer than 10 passes are not drawn
        ax.scatter(mid[keep], r["mean"].values[keep], color=c, s=30, zorder=3, edgecolor="white", linewidth=1)
        ax.text(1520, special.expit(b[0] + b[1] * np.log(1500)) + {"prop": -0.04, "rotor": 0.03}.get(cls, 0), f"{cls} (n={len(T)})", color=INK, va="center", fontsize=9)
        out[cls] = dict(n=len(T), heard=float(T.heard_contrast.mean()), chance=float(N.heard_contrast.mean()),
                        p_1km=float(special.expit(b[0] + b[1] * np.log(1000))), slope_logd=float(b[1]))
    ch = NN.y.mean()
    ax.axhline(ch, color=MUTED, lw=1.5, ls="--")
    ax.text(310, ch + 0.015, f"chance (wrong clocks): {ch:.0%}", color=MUTED, fontsize=9)
    ax.set_xlim(300, 1800)
    ax.set_ylim(0, 1)
    ax.set_xlabel("slant distance at closest approach (m)")
    ax.set_ylabel("share of passes heard")
    ax.set_title("Who is detected: 20 NYC streams, one clock per stream", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_heard_vs_distance.png", dpi=200)
    return out


def fig_clock():
    S = pd.read_csv(R / "clockscan_81zx.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [2, 1]})
    a.plot(S.c_s / 60, S.all_hours, color="#257de0", lw=0.8)
    a.set_xlabel("clock offset (min)")
    a.set_ylabel("aircraft heard (10 h)")
    a.set_title("one clock for all aircraft, +-3 h", loc="left", fontsize=10)
    z = S[S.c_s.abs() <= 20]
    b.plot(z.c_s, z.all_hours, color="#257de0", lw=2, marker="o", ms=3)
    b.set_xlabel("clock offset (s)")
    b.set_title("zoom +-20 s", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_clock_scan.png", dpi=200)
    far = S[S.c_s.abs() > 120].all_hours
    return dict(best_c=float(S.c_s[S.all_hours.idxmax()]), best=int(S.all_hours.max()), max_far=int(far.max()),
                mean_far=float(far.mean()))


def counts():
    D = pd.read_csv(R / "contrast_passes_loho1.csv")
    D = D[D.tag == "true"]
    n = D.groupby(["id", "hour"]).size()
    hrs = pd.read_csv(R / "contrast_passes_loho1.csv")[["id", "hour"]].drop_duplicates()
    y = n.reindex(pd.MultiIndex.from_frame(hrs), fill_value=0).values.astype(float)
    lam = y.mean()
    ll_p = stats.poisson.logpmf(y, lam).sum()

    def nll(t):
        r = np.exp(t)
        return -stats.nbinom.logpmf(y, r, r / (r + lam)).sum()
    t = optimize.minimize_scalar(nll, bounds=(-5, 8), method="bounded").x
    ll_nb = -nll(t)
    lr = 2 * (ll_nb - ll_p)
    # per stream: is the dispersion only between streams? Poisson with a rate per stream
    ids = hrs.id.values
    ll_ps = sum(stats.poisson.logpmf(y[ids == v], y[ids == v].mean()).sum() for v in np.unique(ids))
    return dict(stream_hours=len(y), mean=float(lam), var=float(y.var(ddof=1)), dispersion=float(y.var(ddof=1) / lam),
                nb_r=float(np.exp(t)), loglik_poisson=float(ll_p), loglik_nb=float(ll_nb), lr=float(lr),
                p_value=float(0.5 * stats.chi2.sf(lr, 1)), loglik_poisson_per_stream=float(ll_ps))


def logistic_cov():
    """P(heard) ~ class + log slant + altitude (km), true clock; Newton fit with standard errors."""
    D = pd.read_csv(R / "contrast_passes_loho1.csv")
    D = D[(D.tag == "true") & D.cls.isin(COL)]
    X = np.c_[np.ones(len(D)), (D.cls == "prop"), (D.cls == "rotor"), np.log(D.slant_m / 1000.0), D.alt_m / 1000.0].astype(float)
    y = D.heard_contrast.values.astype(float)
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = special.expit(X @ b)
        H = X.T @ (X * (p * (1 - p))[:, None])
        b = b + np.linalg.solve(H, X.T @ (y - p))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    names = ["intercept (jet)", "prop", "rotor", "log slant (km)", "altitude (km)"]
    return {n: dict(coef=float(c), se=float(e)) for n, c, e in zip(names, b, se)}


def duration(gap=60.0, tol=2.0, rng=np.random.default_rng(0)):
    """Share of windows of d consecutive hours whose own clock scan finds the stream's clock (within tol s, and above
    every clock >= gap s away), per d, over the nyc20 streams (clock scans of youtube_nyc_clockscan, +-30 min)."""
    files = sorted((ROOT / "results/youtube_nyc20/clockscan").glob("*.csv"))
    res = {}
    for f in files:
        S = pd.read_csv(f)
        C = S.c_s.values
        H = S[[c for c in S.columns if c.startswith("h")]].values
        c0 = C[S.all_hours.values.argmax()]
        for d in range(1, H.shape[1] + 1):
            for a in range(H.shape[1] - d + 1):
                sc = H[:, a:a + d].sum(1)
                i = sc.argmax()
                ok = abs(C[i] - c0) <= tol and sc[i] > sc[np.abs(C - C[i]) >= gap].max()
                res.setdefault(d, []).append(ok)
    out = {d: dict(windows=len(v), found=float(np.mean(v))) for d, v in sorted(res.items())}
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ds = [d for d in out if out[d]["windows"] >= 10]
    ax.plot(ds, [out[d]["found"] for d in ds], color="#257de0", lw=2, marker="o", ms=4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("recording length (h)")
    ax.set_ylabel("share of windows whose clock is found")
    ax.set_title("How long must a recording be? (20 NYC streams)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_duration.png", dpi=200)
    return out


def interaction():
    """Likelihood-ratio test of a class x log-distance interaction in the detection model (one clock per stream)."""
    T, _ = one_clock_passes()
    y = T.y.values.astype(float)
    ld = np.log(T.d.values)
    P, Rr = (T.cls == "prop").values, (T.cls == "rotor").values

    def fit(X):
        b = np.zeros(X.shape[1])
        for _ in range(60):
            p = special.expit(X @ b)
            H = X.T @ (X * (p * (1 - p))[:, None])
            b = b + np.linalg.solve(H + 1e-9 * np.eye(len(b)), X.T @ (y - p))
        p = special.expit(X @ b)
        return b, float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), np.sqrt(np.diag(np.linalg.inv(H)))
    X0 = np.c_[np.ones(len(y)), P, Rr, ld].astype(float)
    b0, l0, s0 = fit(X0)
    b1, l1, s1 = fit(np.c_[X0, P * ld, Rr * ld].astype(float))
    lr = 2 * (l1 - l0)
    n = ["intercept (jet)", "prop", "rotor", "log slant (km)", "prop x log slant", "rotor x log slant"]
    return dict(n_passes=len(y), common_slope={k: [float(c), float(e)] for k, c, e in zip(n, b0, s0)},
                with_interaction={k: [float(c), float(e)] for k, c, e in zip(n, b1, s1)},
                lr=float(lr), df=2, p_value=float(stats.chi2.sf(lr, 2)))


def identified():
    """One row per close low pass at the true clock with the aircraft's identifiers: ICAO address, US registration
    (computed from the address), ICAO type designator, ICAO description (L2J = landplane, 2 engines, jet...), class."""
    import sys
    sys.path[:0] = [str(ROOT / "scripts/archive"), str(ROOT / "scripts"), str(ROOT)]
    import youtube_eval as Yv
    from earshot.nnumber import n_number
    D = pd.read_csv(R / "contrast_passes_loho1.csv")
    D = D[D.tag == "true"].copy()
    D["type"] = D.type.fillna("").astype(str)
    D["registration"] = D.hex.map(n_number)
    D["icao_description"] = D.type.map(Yv.kind_of)
    cols = ["id", "hour", "t_video_s", "hex", "registration", "type", "icao_description", "cls", "slant_m", "alt_m",
            "z_contrast", "thr_contrast", "heard_contrast"]
    D[cols].to_csv(R / "passes_identified.csv", index=False)
    by_type = D.groupby(["cls", "type", "icao_description"]).agg(passes=("hex", "size"), aircraft=("hex", "nunique"),
                                                                detected=("heard_contrast", "mean"))
    return dict(passes=len(D), aircraft=int(D.hex.nunique()), us_registered=float(D.registration.notna().mean()),
                missing_type=int((D.type == "").sum()),
                top_types={f"{c}/{t}/{k}": dict(passes=int(r.passes), aircraft=int(r.aircraft), detected=round(float(r.detected), 3))
                           for (c, t, k), r in by_type.sort_values("passes", ascending=False).head(25).iterrows()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(heard=fig_heard(), clock=fig_clock(), counts=counts(), logistic=logistic_cov(), duration=duration(), interaction=interaction(), identified=identified())
    json.dump(res, open(R / "report_numbers.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
