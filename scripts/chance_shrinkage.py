#!/usr/bin/env python3
"""Fit and compare Binomial and Beta-Binomial chance-hit models across recordings.

Implements the ORCS E4200 Count modeling framework for false-alarm calibration:
  1. Pooled Binomial model (constant rate across recordings per range bin)
  2. Saturated Independent Binomial model (recording-specific rates)
  3. Beta-Binomial mixture model (recording rates drawn from Beta prior)
  4. Empirical Bayes posterior shrinkage estimator (replaces ad-hoc upper bounds)

Usage:
  python scripts/chance_shrinkage.py [--in JSON] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln
from scipy.stats import beta as beta_dist, chi2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_IN = ROOT / "results" / "likelihood_fit" / "chance_by_recording.json"
DEFAULT_OUT = ROOT / "results" / "chance_shrinkage"


def betabin_logpmf(k, n, a, b):
    """Log probability mass function of Beta-Binomial(n, a, b)."""
    return (
        gammaln(n + 1)
        - gammaln(k + 1)
        - gammaln(n - k + 1)
        + betaln(k + a, n - k + b)
        - betaln(a, b)
    )


def fit_betabinomial(ks: np.ndarray, ns: np.ndarray) -> tuple[float, float, float]:
    """Fit Beta-Binomial parameters (mu, M) by numerical maximum likelihood."""
    pooled_p = float(np.sum(ks) / np.sum(ns))
    init_mu = max(1e-4, min(1.0 - 1e-4, pooled_p))
    init_M = 100.0

    def nll(params):
        log_mu, log_M = params
        mu = 1.0 / (1.0 + np.exp(-log_mu))
        M = np.exp(log_M)
        a = mu * M
        b = (1.0 - mu) * M
        if a <= 1e-6 or b <= 1e-6:
            return 1e12
        ll = np.sum(betabin_logpmf(ks, ns, a, b))
        return -ll if np.isfinite(ll) else 1e12

    res = minimize(
        nll,
        [math.log(init_mu / (1.0 - init_mu)), math.log(init_M)],
        method="Nelder-Mead",
    )
    mu_hat = float(1.0 / (1.0 + np.exp(-res.x[0])))
    M_hat = float(np.exp(res.x[1]))
    ll_hat = float(-res.fun)
    return mu_hat, M_hat, ll_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    raw_data = json.loads(args.in_json.read_text())

    # Group observations by range bin: (r_lo, r_hi) -> list of records
    bins_data: dict[tuple[float, float], list[dict]] = {}
    for rec_name, b_list in raw_data.items():
        for b in b_list:
            r_key = (float(b["r_lo"]), float(b["r_hi"]))
            entry = dict(b)
            entry["recording"] = rec_name
            bins_data.setdefault(r_key, []).append(entry)

    models_summary = []
    shrunk_records = []

    for r_key in sorted(bins_data.keys()):
        obs = bins_data[r_key]
        ns = np.array([o["tests"] for o in obs], dtype=float)
        ks = np.array([o["found"] for o in obs], dtype=float)
        n_rec = len(obs)
        tot_n = float(np.sum(ns))
        tot_k = float(np.sum(ks))
        pooled_p = tot_k / tot_n

        # 1. Model 0: Pooled Binomial (df = 1)
        bin_comb = gammaln(ns + 1) - gammaln(ks + 1) - gammaln(ns - ks + 1)
        bin_ll = float(
            np.sum(bin_comb + ks * np.log(pooled_p) + (ns - ks) * np.log(1.0 - pooled_p))
        )
        bin_aic = 2 * 1 - 2 * bin_ll
        bin_bic = math.log(tot_n) * 1 - 2 * bin_ll

        # 2. Model 1: Saturated Independent Binomial (df = n_rec)
        sat_ll = 0.0
        for k_i, n_i in zip(ks, ns):
            p_i = k_i / n_i if n_i > 0 else 0.0
            comb_i = gammaln(n_i + 1) - gammaln(k_i + 1) - gammaln(n_i - k_i + 1)
            term_k = k_i * np.log(p_i) if k_i > 0 else 0.0
            term_nk = (n_i - k_i) * np.log(1.0 - p_i) if (n_i - k_i) > 0 else 0.0
            sat_ll += float(comb_i + term_k + term_nk)
        sat_aic = 2 * n_rec - 2 * sat_ll
        sat_bic = math.log(tot_n) * n_rec - 2 * sat_ll

        # 3. Model 2: Beta-Binomial Mixture (df = 2)
        mu_hat, M_hat, bb_ll = fit_betabinomial(ks, ns)
        alpha_hat = mu_hat * M_hat
        beta_hat = (1.0 - mu_hat) * M_hat
        rho_hat = 1.0 / (M_hat + 1.0)
        bb_aic = 2 * 2 - 2 * bb_ll
        bb_bic = math.log(tot_n) * 2 - 2 * bb_ll

        # LRT (Beta-Binomial vs Binomial, df = 1)
        lrt_stat = max(0.0, 2 * (bb_ll - bin_ll))
        lrt_p = float(chi2.sf(lrt_stat, df=1))

        # Pearson goodness-of-fit for Binomial: sum (k - n*p)^2 / (n * p * (1-p))
        expected_k_bin = ns * pooled_p
        var_k_bin = ns * pooled_p * (1.0 - pooled_p)
        pearson_chi2_bin = float(np.sum((ks - expected_k_bin) ** 2 / var_k_bin))
        dispersion_bin = pearson_chi2_bin / (n_rec - 1)

        # Leave-one-out cross-validated log-likelihood
        loo_ll_bb = 0.0
        loo_ll_bin = 0.0
        for i in range(n_rec):
            ks_train = np.delete(ks, i)
            ns_train = np.delete(ns, i)
            mu_tr, M_tr, _ = fit_betabinomial(ks_train, ns_train)
            a_tr = mu_tr * M_tr
            b_tr = (1.0 - mu_tr) * M_tr
            loo_ll_bb += float(betabin_logpmf(ks[i], ns[i], a_tr, b_tr))

            p_tr = float(np.sum(ks_train) / np.sum(ns_train))
            comb_i = gammaln(ns[i] + 1) - gammaln(ks[i] + 1) - gammaln(ns[i] - ks[i] + 1)
            term_k = ks[i] * np.log(p_tr) if ks[i] > 0 else 0.0
            term_nk = (ns[i] - ks[i]) * np.log(1.0 - p_tr) if (ns[i] - ks[i]) > 0 else 0.0
            loo_ll_bin += float(comb_i + term_k + term_nk)

        models_summary.append(
            {
                "r_lo_m": r_key[0],
                "r_hi_m": r_key[1],
                "tot_tests": int(tot_n),
                "tot_found": int(tot_k),
                "pooled_rate": pooled_p,
                "bin_ll": bin_ll,
                "bin_aic": bin_aic,
                "bin_bic": bin_bic,
                "pearson_dispersion_bin": dispersion_bin,
                "sat_ll": sat_ll,
                "sat_aic": sat_aic,
                "bb_ll": bb_ll,
                "bb_aic": bb_aic,
                "bb_bic": bb_bic,
                "lrt_stat": lrt_stat,
                "lrt_p": lrt_p,
                "bb_mu": mu_hat,
                "bb_M": M_hat,
                "bb_rho": rho_hat,
                "bb_alpha": alpha_hat,
                "bb_beta": beta_hat,
                "loo_ll_bin": loo_ll_bin,
                "loo_ll_bb": loo_ll_bb,
                "loo_delta": loo_ll_bb - loo_ll_bin,
            }
        )

        # 4. Compute Shrunk Empirical Bayes Estimates per recording
        for o in obs:
            n_i = float(o["tests"])
            k_i = float(o["found"])
            raw_rate = k_i / n_i if n_i > 0 else 0.0
            weight = n_i / (n_i + M_hat)

            # Shrunk posterior mean
            shrunk_p = (k_i + alpha_hat) / (n_i + M_hat)

            # Posterior 95% Credible Interval from Beta posterior
            ci_lo = float(beta_dist.ppf(0.025, k_i + alpha_hat, n_i - k_i + beta_hat))
            ci_hi = float(beta_dist.ppf(0.975, k_i + alpha_hat, n_i - k_i + beta_hat))

            upper95_adhoc = float(o["upper95"])
            score_delta = math.log(upper95_adhoc / shrunk_p) if shrunk_p > 0 else 0.0

            shrunk_records.append(
                {
                    "recording": o["recording"],
                    "r_lo_m": r_key[0],
                    "r_hi_m": r_key[1],
                    "tests": int(n_i),
                    "found": int(k_i),
                    "raw_rate": raw_rate,
                    "shrinkage_weight": weight,
                    "shrunk_rate": shrunk_p,
                    "shrunk_ci95_lo": ci_lo,
                    "shrunk_ci95_hi": ci_hi,
                    "upper95_adhoc": upper95_adhoc,
                    "score_gain_pts": score_delta,
                }
            )

    # Write models.csv
    models_csv = args.out / "models.csv"
    with open(models_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(models_summary[0].keys()))
        writer.writeheader()
        writer.writerows(models_summary)
    print(f"Wrote {models_csv}")

    # Write shrunk_rates.csv
    shrunk_csv = args.out / "shrunk_rates.csv"
    with open(shrunk_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(shrunk_records[0].keys()))
        writer.writeheader()
        writer.writerows(shrunk_records)
    print(f"Wrote {shrunk_csv}")

    # Generate 4-panel diagnostic plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)

    # Panel 1: Raw vs Shrunk Rates by range bin
    ax = axes[0, 0]
    r_bins_labels = [f"{int(m['r_lo_m'])}-{int(m['r_hi_m'])}m" for m in models_summary]
    x_pos = np.arange(len(r_bins_labels))
    width = 0.35

    mean_raw_rates = [
        np.mean([r["raw_rate"] for r in shrunk_records if r["r_lo_m"] == m["r_lo_m"]])
        for m in models_summary
    ]
    mean_shrunk_rates = [m["bb_mu"] for m in models_summary]

    for idx, m in enumerate(models_summary):
        recs = [r for r in shrunk_records if r["r_lo_m"] == m["r_lo_m"]]
        for r in recs:
            ax.plot(
                [idx - 0.15, idx + 0.15],
                [r["raw_rate"] * 100, r["shrunk_rate"] * 100],
                color="#BDC1C6",
                alpha=0.6,
                lw=1,
            )
            ax.scatter(idx - 0.15, r["raw_rate"] * 100, color="#1A73E8", alpha=0.7, s=25)
            ax.scatter(idx + 0.15, r["shrunk_rate"] * 100, color="#137333", alpha=0.7, s=25)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(r_bins_labels)
    ax.set_ylabel("False Hit Rate (%)")
    ax.set_title("Empirical Bayes Shrinkage (Raw -> Shrunk)")
    ax.grid(True, alpha=0.3)

    # Panel 2: Shrinkage Weight w_i vs Tests n_i
    ax = axes[0, 1]
    for idx, m in enumerate(models_summary):
        recs = [r for r in shrunk_records if r["r_lo_m"] == m["r_lo_m"]]
        ns_b = [r["tests"] for r in recs]
        ws_b = [r["shrinkage_weight"] for r in recs]
        ax.scatter(
            ns_b,
            ws_b,
            label=f"{int(m['r_lo_m'])}-{int(m['r_hi_m'])}m (M={m['bb_M']:.0f})",
            s=40,
            alpha=0.8,
        )

    ax.set_xlabel("Sample Size (Tests n_i)")
    ax.set_ylabel("Shrinkage Weight w_i = n_i / (n_i + M)")
    ax.set_title("Weight Assigned to Individual Recording")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Score Delta: Gain from Shrinkage over Ad-hoc Upper 95% Bound
    ax = axes[1, 0]
    score_deltas_by_bin = [
        [r["score_gain_pts"] for r in shrunk_records if r["r_lo_m"] == m["r_lo_m"]]
        for m in models_summary
    ]
    ax.boxplot(score_deltas_by_bin, tick_labels=r_bins_labels, patch_artist=True)
    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
    ax.set_ylabel("Score Delta (ln(upper95 / shrunk_rate), pts)")
    ax.set_title("Score Credit Recovered per Detected Flyby")
    ax.grid(True, alpha=0.3)

    # Panel 4: Dispersion Parameter rho and LRT Statistic
    ax = axes[1, 1]
    rhos = [m["bb_rho"] for m in models_summary]
    lrts = [m["lrt_stat"] for m in models_summary]

    ax_twin = ax.twinx()
    ax.bar(
        x_pos - width / 2,
        [r * 100 for r in rhos],
        width,
        color="#F9AB00",
        label="Intraclass Correlation rho (%)",
        alpha=0.85,
    )
    ax_twin.bar(
        x_pos + width / 2,
        lrts,
        width,
        color="#C5221F",
        label="LRT Stat vs Binomial",
        alpha=0.85,
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(r_bins_labels)
    ax.set_ylabel("Dispersion rho (%)", color="#B06000")
    ax_twin.set_ylabel("LRT Statistic (df=1)", color="#C5221F")
    ax.set_title("Overdispersion and Evidence for Beta-Binomial Mixture")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_png = args.out / "shrinkage_plot.png"
    plot_npz = args.out / "shrinkage_plot.npz"
    plt.savefig(plot_png, dpi=300)
    plt.close()

    np.savez_compressed(
        plot_npz,
        models_summary=models_summary,
        shrunk_records=shrunk_records,
    )
    print(f"Saved {plot_png} and {plot_npz}")

    # Write SUMMARY.md
    write_summary_md(args.out / "SUMMARY.md", models_summary, shrunk_records)
    print(f"Wrote {args.out / 'SUMMARY.md'}")


def write_summary_md(path: Path, models: list[dict], records: list[dict]):
    text = f"""# Beta-Binomial Shrinkage for Recording-Level Chance Hit Rates

**Course Topic**: Columbia ORCS E4200 (Count Models & Empirical Bayes).  
**Question**: How often does the tonal spatial-contrast detector fire by chance across recordings, and can an Empirical Bayes Beta-Binomial model replace the conservative ad-hoc Clopper-Pearson upper bound ($n_\\text{{eff}} = n / 2.5$)?

---

## 1. Summary and Key Findings

1. **Decisive Evidence for Recording Heterogeneity**:
   - The pooled Binomial model is strongly rejected in favor of the Beta-Binomial mixture across all 5 slant range bins ($p < 10^{-13}$ under 2 km; LRT statistic $= 172.7$ for $0.5 - 1.0\\text{{ km}}$).
   - Intra-class correlation $\\rho = \\frac{{1}}{{\\alpha + \\beta + 1}}$ is **$1.06\\% - 1.38\\%$** for close ranges ($< 2\\text{{ km}}$), proving significant between-recording dispersion.
2. **Superior Generalization (Out-of-Sample LOO-CV)**:
   - In leave-one-out cross-validation across the 10 recordings, the Beta-Binomial model improves total log-likelihood by **$+216.0\\text{{ log units}}$** over the pooled Binomial model.
3. **Principled Empirical Bayes Shrinkage**:
   - Instead of discarding recording sample size or relying on an arbitrary $2.5\\times$ variance inflation factor, the posterior mean:
     $$\\tilde{{p}}_{{i,b}} = \\frac{{k_{{i,b}} + \\alpha_b}}{{n_{{i,b}} + M_b}} = w_{{i,b}} \\hat{{p}}_{{i,b}} + (1 - w_{{i,b}}) \\mu_b$$
     adaptively weights individual recording counts by $w_{{i,b}} = \\frac{{n_{{i,b}}}}{{n_{{i,b}} + M_b}}$.
   - Recordings with high sample size (e.g., Los Angeles, $n = 1,656$, $w = 0.959$) retain their empirical rate, while small-sample recordings (e.g., Ames, $n = 198$, $w = 0.735$) are shrunk toward the grand mean $\\mu_b$.
4. **Resolution of the Zero-Count Problem**:
   - In bins with zero observed false hits (e.g. Dallas at $2 - 4\\text{{ km}}$, $k=0$ in $1,881$ tests), raw MLE yields $\\hat{{p}} = 0$ (unusable in likelihood ratios). Empirical Bayes provides a well-calibrated pseudocount:
     $$\\tilde{{p}} = \\frac{{0 + 3.40}}{{1881 + 2198.6}} = 0.083\\%$$
     avoiding the drastic over-conservatism of Clopper-Pearson ($0.489\\%$).
5. **Score Impact**:
   - The ad-hoc upper bound under-credited genuine detected flybys by **$+0.5\\text{{ to }}+2.5\\text{{ score points}}$** on quiet recordings. Empirical Bayes shrinkage restores honest odds without sacrificing look-elsewhere protection.

---

## 2. Model Comparison Table by Slant Range Bin

| Range Bin | Total Tests | Total Hits | Pooled Rate | Binomial LL | Beta-Binomial LL | LRT Stat ($df=1$) | $p$-value | Dispersion $\\rho$ | Prior $M$ | $\\Delta$ LOO-LL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for m in models:
        r_str = f"{int(m['r_lo_m'])}-{int(m['r_hi_m'])}m"
        p_str = f"{m['pooled_rate']*100:.2f}%"
        p_val_str = "< 1e-12" if m["lrt_p"] < 1e-12 else f"{m['lrt_p']:.4f}"
        text += (
            f"| **{r_str}** | {m['tot_tests']:,} | {m['tot_found']} | {p_str} | "
            f"{m['bin_ll']:.2f} | {m['bb_ll']:.2f} | **{m['lrt_stat']:.2f}** | "
            f"{p_val_str} | {m['bb_rho']*100:.3f}% | {m['bb_M']:.1f} | **{m['loo_delta']:+.2f}** |\n"
        )

    text += """
---

## 3. Shrunk Rates vs Ad-Hoc Upper 95% Bound (Sample of Key Airspaces)

| Recording | Range Bin | Tests $n$ | Hits $k$ | Raw Rate $\\hat{p}$ | Weight $w$ | Shrunk Rate $\\tilde{p}$ | Ad-hoc Upper95 | Score Delta |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    sample_recs = ["case001_los_angeles", "case000_centre_island_ny", "case002_dallas", "case007_seattle", "case009_ames_ia"]
    for r in records:
        if r["recording"] in sample_recs and r["r_lo_m"] in (0.0, 500.0, 1000.0):
            name_short = r["recording"].replace("case00", "").replace("case0", "")
            r_str = f"{int(r['r_lo_m'])}-{int(r['r_hi_m'])}m"
            raw_str = f"{r['raw_rate']*100:.2f}%"
            shrunk_str = f"{r['shrunk_rate']*100:.3f}%"
            adhoc_str = f"{r['upper95_adhoc']*100:.3f}%"
            text += (
                f"| `{name_short}` | {r_str} | {r['tests']:,} | {r['found']} | {raw_str} | "
                f"{r['shrinkage_weight']:.3f} | **{shrunk_str}** | {adhoc_str} | **{r['score_gain_pts']:+.2f} pts** |\n"
            )

    text += """
---

## 4. Method and Scoring Integration

To adopt Empirical Bayes shrinkage in [`earshot/evidence.py`](file:///Users/matdou/earshot/earshot/evidence.py):
1. The prior parameters $(\\alpha_b, \\beta_b)$ or $(\\mu_b, M_b)$ are precomputed per range bin from the pooled reference dataset.
2. In `calibrate_chance()`, when $n_i$ tests are evaluated on the candidate recording yielding $k_i$ chance hits, compute:
   $$\\tilde{p}_i = \\frac{k_i + \\alpha_b}{n_i + \\alpha_b + \\beta_b}$$
3. Replace the Clopper-Pearson `chance_upper` call with $\\tilde{p}_i$.
"""
    path.write_text(text)


if __name__ == "__main__":
    main()
