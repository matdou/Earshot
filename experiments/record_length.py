"""How long must a clip be to be conclusive? Links Section 3 (counts) to the decision (course topics: NBD, logit).

Ingredients, all from earlier scripts:
  - flybys within 5 km in 30 min across 200 US places: NBD (r, alpha) from fit_report_models.py
    (out/fresh_report_models.json); for a clip of L minutes, N ~ NBD(r, alpha * 30 / L);
  - average P(heard) of a passing aircraft, q_bar, and the power curve P(supported | E) with E = q_bar * N,
    from decision_power.py (out/decision_power.json).

P(conclusive at L) = sum_n P(N = n) * power(q_bar * n), for
  - a typical place (the NBD mix of the 200 US places), and
  - a busy place like our New York camera (Poisson with the observed NYC rate).
Caveat: q_bar and the power curve come from New York (noisy); quiet places hear more, so this is conservative.

Usage: python -m experiments.record_length   (after decision_power.py; writes out/record_length.json and
out/record_length.png)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import expit

from .decision_common import OUT_DIR, load_passes

MINUTES = np.arange(1, 241)
N_MAX = 2000


def power_of_E(E: np.ndarray, curve: dict) -> np.ndarray:
    p = expit(curve["Intercept"] + curve["logE"] * np.log1p(E))
    return np.where(E > 0, p, 0.0)


def p_conclusive(pmf_by_L, q_bar: float, curve: dict) -> np.ndarray:
    n = np.arange(N_MAX + 1)
    pw = power_of_E(q_bar * n, curve)
    return np.array([float(pmf_by_L(L, n) @ pw) for L in MINUTES])


def first_minute(p: np.ndarray, target: float) -> int | None:
    hit = np.flatnonzero(p >= target)
    return int(MINUTES[hit[0]]) if hit.size else None


def main() -> None:
    models = json.loads((OUT_DIR / "fresh_report_models.json").read_text())
    r, alpha = models["counts"]["nbd"]["r"], models["counts"]["nbd"]["alpha"]
    dp = json.loads((OUT_DIR / "decision_power.json").read_text())
    curve = dp["power_curve"]["params"]
    df = load_passes()
    q_bar = float(df.heard.mean())
    nyc_rate_per_min = len(df) / (df.hour.nunique() * 60.0)

    # NBD in the course parametrisation: lambda ~ Gamma(r, alpha) per 30 min -> N_L ~ NB(r, p = a / (a + 1)),
    # with a = alpha * 30 / L.
    nbd = lambda L, n: stats.nbinom.pmf(n, r, (alpha * 30.0 / L) / (alpha * 30.0 / L + 1.0))
    poi = lambda L, n: stats.poisson.pmf(n, nyc_rate_per_min * L)
    typical, busy = p_conclusive(nbd, q_bar, curve), p_conclusive(poi, q_bar, curve)
    no_plane = stats.nbinom.pmf(0, r, (alpha * 30.0 / MINUTES) / (alpha * 30.0 / MINUTES + 1.0))

    res = dict(nbd=dict(r=r, alpha=alpha), q_bar=round(q_bar, 3), nyc_flybys_per_hour=round(60 * nyc_rate_per_min, 1),
               busy_place=dict(minutes_for_50pct=first_minute(busy, 0.5), minutes_for_80pct=first_minute(busy, 0.8)),
               typical_place=dict(minutes_for_50pct=first_minute(typical, 0.5),
                                  minutes_for_80pct=first_minute(typical, 0.8),
                                  conclusive_at={f"{L} min": round(float(typical[L - 1]), 3) for L in (10, 30, 60, 120, 240)},
                                  no_flyby_at_all={f"{L} min": round(float(no_plane[L - 1]), 3) for L in (10, 30, 60, 120, 240)}))
    (OUT_DIR / "record_length.json").write_text(json.dumps(res, indent=1))
    print(f"q_bar {q_bar:.2f}, NYC {60 * nyc_rate_per_min:.0f} flybys/h within 5 km")
    print(f"busy place (NYC): 50 % conclusive after {res['busy_place']['minutes_for_50pct']} min, "
          f"80 % after {res['busy_place']['minutes_for_80pct']} min")
    print(f"typical US place: {res['typical_place']['conclusive_at']}; "
          f"80 % after {res['typical_place']['minutes_for_80pct']} min")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(MINUTES, busy, color="#1f4e79", label=f"busy place (NYC rate, {60 * nyc_rate_per_min:.0f} flybys/h)")
    ax.plot(MINUTES, typical, color="#2e7d32", label="typical US place (NBD mix of 200 places)")
    ax.axhline(0.8, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("recording length (minutes)")
    ax.set_ylabel("chance a true clip is supported")
    ax.set_title("How long to record?")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "record_length.png", dpi=160)


if __name__ == "__main__":
    main()
