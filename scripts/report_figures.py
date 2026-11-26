"""Figures of the progress report, drawn only from committed results (no audio, no ADS-B download needed).

Usage: python -I scripts/report_figures.py [--out report/figures]

fig1_counts.png      close prop flybys per 30 min (200 cells x 60 windows): observed vs Poisson, NBD, gamma over places
                     (results/count_models/count_models.json)
fig2_waiting.png     wait to the first close flyby, Kaplan-Meier vs exponential, Weibull, exponential-gamma
                     (results/timing_models/timing_models.json)
fig3_detection.png   real flybys found vs distance, binned rates with 95 % Wilson intervals and the logit in log r
                     (results/real_flybys/flybys.csv; logit refitted here, same as results/detection_models "log r")
fig4_nyc_heard.png   NYC railcam passes heard at the true position vs the +-2 h nulls, by class and slant distance
                     (results/youtube_nyc20/contrast_passes_loho1.csv)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
# categorical slots in fixed order (validated reference palette: blue, orange, aqua, yellow)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "lines.linewidth": 2,
})


def fig_counts(out):
    d = json.loads((RES / "count_models/count_models.json").read_text())
    obs = np.array(d["observed"])
    models = {m["model"]: m for m in d["models"]}
    pick = [("Poisson", C1, "Poisson"), ("NBD", C2, "NBD"),
            ("gamma over places, NBD windows, regression: hour + region + day", C3,
             "NBD + gamma over places + covariates (best AIC/BIC)")]
    x = np.arange(len(obs))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.bar(x, obs, color="#d9d9d9", width=0.8, label="observed", zorder=1)
    for name, col, lab in pick:
        m = models[name]
        ax.plot(x, m["expected"], "o-", color=col, ms=4, label=f"{lab}  (AIC {m['aic']:,.0f})")
    ax.set_yscale("log")
    ax.set_xticks(x, [str(i) for i in range(10)] + ["10+"])
    ax.set_xlabel("close propeller flybys in a 30-min window")
    ax.set_ylabel("windows (log scale)")
    ax.set_ylim(0.5, 1e4)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig1_counts.png")
    plt.close(fig)


def fig_waiting(out):
    d = json.loads((RES / "timing_models/timing_models.json").read_text())["by_k"]["k=1"]
    t = np.array([0] + d["km_minutes"])
    km = np.array([1] + d["km_all"])
    fit = d["fitted_survival_at_km_times"]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.step(t, km, where="post", color=INK, lw=2, label="Kaplan-Meier (censored at end of day)")
    aic = {m["model"]: m["aic"] for m in d["models"]}
    for name, col in [("exponential", C1), ("Weibull", C2), ("exponential-gamma (Pareto II)", C3)]:
        ax.plot(t, [1] + fit[name], "o--", color=col, ms=4, lw=1.6, label=f"{name}  (AIC {aic[name]:,.0f})")
    ax.set_xlim(0, 360)
    ax.set_xlabel("minutes from the start of the recording")
    ax.set_ylabel("share still waiting for\nthe first close flyby")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig2_waiting.png")
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fig_detection(out):
    d = pd.read_csv(RES / "real_flybys/flybys.csv")
    r = d["range_m"].to_numpy() / 1000
    y = d["found"].to_numpy()

    def nll(b):
        eta = b[0] + b[1] * np.log(r)
        return np.sum(np.logaddexp(0, eta)) - np.sum(y * eta)
    b = optimize.minimize(nll, [0, -1]).x
    edges = np.array([0, 1, 2, 3, 4, 5, 6.5])
    mid, rate, lo, hi, n = [], [], [], [], []
    for a, z in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < z)
        if m.sum() == 0:
            continue
        k = y[m].sum()
        mid.append(r[m].mean()); rate.append(k / m.sum()); n.append(m.sum())
        l_, h_ = wilson(k, m.sum()); lo.append(l_); hi.append(h_)
    mid, rate = np.array(mid), np.array(rate)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.errorbar(mid, rate, yerr=[rate - np.array(lo), np.array(hi) - rate], fmt="o", color=C1, ms=6,
                capsize=3, label="observed share found (95 % interval)")
    for xm, ym, nn in zip(mid, rate, n):
        ax.annotate(f"n={nn}", (xm, ym), textcoords="offset points", xytext=(8, 4), fontsize=7, color=MUTED)
    rr = np.linspace(0.3, 6.3, 200)
    ax.plot(rr, 1 / (1 + np.exp(-(b[0] + b[1] * np.log(rr)))), color=C2,
            label=f"logit: {b[0]:.2f} {b[1]:+.2f} log r (km)")
    ax.set_xlabel("distance of closest approach, km")
    ax.set_ylabel("P(flyby found)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_detection.png")
    plt.close(fig)
    return b


def fig_nyc(out):
    d = pd.read_csv(RES / "youtube_nyc20/contrast_passes_loho1.csv")
    d["null"] = d["tag"] != "true"
    bands = [(0, 1000), (1000, 1500)]
    labels = ["< 1", "1-1.5"]
    classes = [("rotor", "helicopters"), ("prop", "propeller"), ("jet", "jets")]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.6), sharey=True)
    w = 0.38
    for ax, (cls, title) in zip(axes, classes):
        x = np.arange(len(bands))
        for j, (isnull, col, lab) in enumerate([(False, C1, "true position and clock"), (True, "#bdbdbd", "same test, clock +-2 h")]):
            vals, ns = [], []
            for a, z in bands:
                m = (d["cls"] == cls) & (d["null"] == isnull) & (d["slant_m"] >= a) & (d["slant_m"] < z)
                vals.append(d.loc[m, "heard_contrast"].mean() if m.sum() else np.nan)
                ns.append(int(m.sum()))
            ax.bar(x + (j - 0.5) * w, vals, w * 0.92, color=col, label=lab)
            if not isnull:
                for xi, v, nn in zip(x, vals, ns):
                    ax.text(xi - 0.5 * w, v + 0.02, f"n={nn}", ha="center", fontsize=6.5, color=MUTED)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks(x, labels)
        ax.set_xlabel("slant distance, km")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of passes heard")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig4_nyc_heard.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "report/figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    fig_counts(out)
    fig_waiting(out)
    b = fig_detection(out)
    fig_nyc(out)
    print("wrote", out, "| detection logit", np.round(b, 4))


if __name__ == "__main__":
    main()
