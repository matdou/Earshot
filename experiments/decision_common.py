"""Shared pieces for the decision scripts (decision_power.py, decision_rule.py, record_length.py).

Input: tables/nyc_passes.csv, one row per aircraft pass within 5 km of the NYC railcam (20 YouTube streams,
183 one-hour recordings, true place and clock known). For each pass: class, slant distance, speed, time of
closest approach in the hour (th_s), the match score z at the true clock and z_w00..z_w23 at 24 wrong clocks
(shifted 150 to 900 s). A score of -inf means the pass could not be scored at that clock.

Same definitions as the progress report (experiments/report_eval.py):
  - heard: z beats the 95th percentile of its own wrong-clock scores by at least 2 standard deviations;
  - whole-clip score S: sum of the pass scores in the clip (negative and -inf scores count as 0);
  - support: S at the claimed clock beats S at all 24 wrong clocks (false support at most 1/25 = 4 %).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, log_expit
from statsmodels.base.model import GenericLikelihoodModel

TABLE = Path("tables/nyc_passes.csv")
OUT_DIR = Path("out")
N_WRONG = 24
# Clips are cut from the middle 30 minutes of each hour, where every wrong clock (up to 15 min away) stays
# inside the recording, so the claimed clock and the wrong clocks are scored on the same footing.
MID_START_S, MID_END_S = 900.0, 2700.0


def load_passes(path: Path = TABLE) -> pd.DataFrame:
    """Read the pass table and add the heard flag and the logit covariates."""
    df = pd.read_csv(path)
    w = df[[f"z_w{j:02d}" for j in range(N_WRONG)]].to_numpy(float)
    z = df["z"].to_numpy(float)
    n_ok = np.isfinite(w).sum(axis=1)
    heard = np.zeros(len(df), dtype=int)
    for i in np.flatnonzero(np.isfinite(z) & (n_ok >= 12)):   # need enough wrong clocks to define "chance"
        c = w[i][np.isfinite(w[i])]
        heard[i] = int(z[i] > np.percentile(c, 95) and (z[i] - c.mean()) / max(c.std(), 1e-9) >= 2.0)
    df["heard"] = heard
    df["log_d"] = np.log(df["slant_m"] / 1000.0)      # log(distance / 1 km), as in the progress report
    df["v100"] = df["speed_ms"] / 100.0                # speed per 100 m/s, as in the progress report
    df["day"] = pd.factorize(df["stream"])[0]          # one recording day = one YouTube stream
    return df


def clip_scores(df: pd.DataFrame, minutes: float) -> pd.DataFrame:
    """Cut the middle 30 min of every hour into clips of `minutes` and compute the whole-clip scores.

    Returns one row per clip: hour, stream, n (aircraft within 5 km), S_true, S_w00..S_w23.
    """
    length = minutes * 60.0
    n_per_hour = int(round((MID_END_S - MID_START_S) / length))
    mid = df[(df.th_s >= MID_START_S) & (df.th_s < MID_START_S + n_per_hour * length)].copy()
    mid["clip"] = ((mid.th_s - MID_START_S) // length).astype(int)
    pos = lambda a: np.where(np.isfinite(a) & (a > 0), a, 0.0)
    mid["s_true"] = pos(mid["z"].to_numpy(float))
    wcols = [f"z_w{j:02d}" for j in range(N_WRONG)]
    for j, c in enumerate(wcols):
        mid[f"s_w{j:02d}"] = pos(mid[c].to_numpy(float))
    agg = {"s_true": "sum", **{f"s_w{j:02d}": "sum" for j in range(N_WRONG)}, "hex": "size"}
    g = mid.groupby(["hour", "clip"]).agg(agg).rename(columns={"hex": "n"})
    # Every (hour, clip) slot exists, also the ones with no aircraft (they can never be supported).
    hours = df[["hour", "stream"]].drop_duplicates()
    full = pd.MultiIndex.from_product([hours.hour, range(n_per_hour)], names=["hour", "clip"])
    g = g.reindex(full, fill_value=0).reset_index().merge(hours, on="hour")
    sw = g[[f"s_w{j:02d}" for j in range(N_WRONG)]].to_numpy()
    st = g["s_true"].to_numpy()
    g["supported"] = (g.n > 0) & (st > sw.max(axis=1))
    # False claims: wrong clock k taken as the claim, compared with the 23 other wrong clocks and the true one.
    all_s = np.column_stack([st, sw])
    false_sup = np.zeros(len(g), dtype=int)
    for k in range(1, N_WRONG + 1):
        others = np.delete(all_s, k, axis=1).max(axis=1)
        false_sup += (g.n.to_numpy() > 0) & (all_s[:, k] > others)
    g["false_supported"] = false_sup          # out of 24 false claims per clip
    # Rank of each clock among the 25 (1 = best). Ties count against the clock, as in the strict "beats" rule.
    ranks = np.array([1 + (np.delete(all_s, k, axis=1) >= all_s[:, [k]]).sum(axis=1) for k in range(N_WRONG + 1)]).T
    g["rank_true"] = ranks[:, 0]
    for k in range(N_WRONG):
        g[f"rank_w{k:02d}"] = ranks[:, k + 1]
    g["minutes"] = minutes
    return g


class DayLogit(GenericLikelihoodModel):
    """Logit of P(heard) with a random intercept per recording day: logit p = x'b + u_day, u_day ~ N(0, tau^2).

    The day effect is integrated out with Gauss-Hermite quadrature (the same idea as the gamma mixing in the
    NBD: unobserved heterogeneity, here across days). Last parameter: log tau.
    """

    def __init__(self, endog, exog, groups, n_nodes: int = 30, **kwds):
        super().__init__(endog, exog, **kwds)
        self.groups = np.asarray(groups)
        self.n_groups = int(self.groups.max()) + 1
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
        self.nodes, self.logw = nodes, np.log(weights / weights.sum())

    def loglike(self, params):
        beta, tau = params[:-1], np.exp(params[-1])
        eta = self.exog @ beta
        y = self.endog[:, None]
        lin = eta[:, None] + tau * self.nodes[None, :]
        ll_pass = y * log_expit(lin) + (1 - y) * log_expit(-lin)          # pass x node
        ll_day = np.zeros((self.n_groups, len(self.nodes)))
        np.add.at(ll_day, self.groups, ll_pass)
        return float(np.sum(np.logaddexp.reduce(ll_day + self.logw[None, :], axis=1)))

    def fit(self, start_params=None, maxiter=2000, **kwds):
        if start_params is None:
            start_params = np.r_[np.zeros(self.exog.shape[1]), np.log(0.5)]
        return super().fit(start_params=start_params, method="bfgs", maxiter=maxiter, disp=0, **kwds)


def marginal_q(eta: np.ndarray, tau: float, n_nodes: int = 30) -> np.ndarray:
    """P(heard) averaged over the day effect (for a day we know nothing about)."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / weights.sum()
    return expit(eta[:, None] + tau * nodes[None, :]) @ weights


def posterior_true(power, prior: float, false_support: float):
    """P(claim true | clip not supported), by Bayes: the decision number for contradict vs escalate."""
    power = np.asarray(power, float)
    a = prior * (1.0 - power)
    b = (1.0 - prior) * (1.0 - false_support)
    return a / (a + b)
