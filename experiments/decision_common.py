"""Shared pieces for the decision scripts (decision_power.py, decision_rule.py, record_length.py).

Supports both:
  - tables/nyc_passes.csv : 5,682 passes across 20 NYC streams (183 hours, legacy contrast detector), and
  - tables/passes_v2.csv  : 945 passes across 6 streams / 3 sites (26 hours: NYC + Winter Park + A2O, v2 harmonic comb).

For each pass: class, slant distance, speed, time of closest approach in the hour (th_s), the match score z at the
true clock and z_w00..z_w23 at 24 wrong clocks (shifted 150 to 900 s). A score of -inf means the pass could not be
scored at that clock.

Definitions:
  - heard: z beats the 95th percentile of its own wrong-clock scores by at least 2 standard deviations;
  - whole-clip score S: sum of positive pass scores in the clip (negative and -inf scores count as 0);
  - support (raw rank): S at the claimed clock beats S at all 24 wrong clocks (exact theoretical null <= 1/25 = 4 %);
  - zgap: (S_claim - mean(S_controls)) / std(S_controls), separating clear winners from marginal 1st-place flukes.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, log_expit
from statsmodels.base.model import GenericLikelihoodModel

TABLE = Path("tables/nyc_passes.csv")
TABLE_V2 = Path("tables/passes_v2.csv")
OUT_DIR = Path("out")
N_WRONG = 24
# Clips are cut from the middle 30 minutes of each hour, where every wrong clock (up to 15 min away) stays
# inside the recording, so the claimed clock and the wrong clocks are scored on the same footing.
MID_START_S, MID_END_S = 900.0, 2700.0


def load_passes(path: Path = TABLE) -> pd.DataFrame:
    """Read a pass table and add the heard flag, logit covariates, and grouping ids."""
    df = pd.read_csv(path)
    w = df[[f"z_w{j:02d}" for j in range(N_WRONG)]].to_numpy(float)
    z = df["z"].to_numpy(float)
    n_ok = np.isfinite(w).sum(axis=1)
    heard = np.zeros(len(df), dtype=int)
    for i in np.flatnonzero(np.isfinite(z) & (n_ok >= 12)):   # need enough wrong clocks to define "chance"
        c = w[i][np.isfinite(w[i])]
        heard[i] = int(z[i] > np.percentile(c, 95) and (z[i] - c.mean()) / max(c.std(), 1e-9) >= 2.0)
    df["heard"] = heard
    df["log_d"] = np.log(df["slant_m"] / 1000.0)      # log(distance / 1 km)
    df["v100"] = df["speed_ms"] / 100.0               # speed per 100 m/s
    df["is_rotor"] = (df["cls"] == "rotor").astype(float)
    df["is_jet"] = (df["cls"] == "jet").astype(float)
    df["day"] = pd.factorize(df["stream"])[0]         # one recording day / session = one stream
    df["hour_id"] = pd.factorize(df["hour"])[0]       # one 1-hour recording = one acoustic cluster
    return df


def hearing_design_matrix(df: pd.DataFrame) -> np.ndarray:
    """Design matrix for the hearing logit: [1, log_d, is_rotor, is_jet] (propeller baseline)."""
    return np.column_stack([
        np.ones(len(df)),
        df["log_d"].to_numpy(float),
        df["is_rotor"].to_numpy(float),
        df["is_jet"].to_numpy(float),
    ])


def clip_scores(df: pd.DataFrame, minutes: float) -> pd.DataFrame:
    """Cut the middle 30 min of every hour into clips of `minutes` and compute the whole-clip scores.

    True claims rank S_true against the 24 wrong clocks (25 clocks total).
    False claims rank each wrong clock k ONLY against the 23 OTHER wrong clocks (never against S_true, because a
    real fake claim has no true clock inside its controls).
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
    nonempty = g.n.to_numpy() > 0

    # True claim: compare S_true against the 24 wrong clocks.
    g["supported"] = nonempty & (st > sw.max(axis=1))
    g["rank_true"] = np.where(nonempty, 1 + (sw >= st[:, None]).sum(axis=1), N_WRONG + 1)
    g["zgap_true"] = np.where(nonempty, (st - sw.mean(axis=1)) / np.maximum(sw.std(axis=1), 1e-6), 0.0)

    # False claims: wrong clock k vs the 23 OTHER wrong clocks only (zero S_true leakage!).
    false_sup = np.zeros(len(g), dtype=int)
    for k in range(N_WRONG):
        others = np.delete(sw, k, axis=1)
        false_sup += (nonempty & (sw[:, k] > others.max(axis=1))).astype(int)
        g[f"rank_w{k:02d}"] = np.where(nonempty, 1 + (others >= sw[:, [k]]).sum(axis=1), N_WRONG)
        g[f"zgap_w{k:02d}"] = np.where(
            nonempty, (sw[:, k] - others.mean(axis=1)) / np.maximum(others.std(axis=1), 1e-6), 0.0
        )
    g["false_supported"] = false_sup          # out of 24 false claims per clip
    g["minutes"] = minutes
    return g


class DayLogit(GenericLikelihoodModel):
    """Logit of P(heard) with a Gaussian random intercept per cluster: logit p = x'b + u_g, u_g ~ N(0, tau^2).

    Cluster random effects (recording hours or days) are integrated out with Gauss-Hermite quadrature
    (the binary counterpart of gamma mixing in the NBD). Last parameter: log tau.
    """

    def __init__(self, endog, exog, groups, n_nodes: int = 30, **kwds):
        super().__init__(endog, exog, **kwds)
        self.groups = np.asarray(groups)
        self.n_groups = int(self.groups.max()) + 1
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
        self.nodes, self.logw = nodes, np.log(weights / weights.sum())

    def loglike(self, params):
        beta, tau = params[:-1], np.exp(np.clip(params[-1], -12.0, 5.0))
        eta = self.exog @ beta
        y = self.endog[:, None]
        lin = eta[:, None] + tau * self.nodes[None, :]
        ll_pass = y * log_expit(lin) + (1 - y) * log_expit(-lin)          # pass x node
        ll_grp = np.zeros((self.n_groups, len(self.nodes)))
        np.add.at(ll_grp, self.groups, ll_pass)
        return float(np.sum(np.logaddexp.reduce(ll_grp + self.logw[None, :], axis=1)))

    def fit(self, start_params=None, maxiter=2000, **kwds):
        if start_params is None:
            start_params = np.r_[np.zeros(self.exog.shape[1]), np.log(0.5)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return super().fit(start_params=start_params, method="bfgs", maxiter=maxiter, disp=0, **kwds)


def marginal_q(eta: np.ndarray, tau: float, n_nodes: int = 30) -> np.ndarray:
    """P(heard) averaged over the random intercept (for an unseen hour/day)."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / weights.sum()
    return expit(eta[:, None] + tau * nodes[None, :]) @ weights


def posterior_true(power, prior: float, false_support: float):
    """P(claim true | clip not supported), by Bayes: the decision number for contradict vs escalate."""
    power = np.asarray(power, float)
    a = prior * (1.0 - power)
    b = (1.0 - prior) * (1.0 - false_support)
    return a / (a + b)
