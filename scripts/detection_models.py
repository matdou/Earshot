"""Binary choice: is a propeller aircraft at slant range r found in real audio? Model selection on the flybys of
scripts/real_flybys.py (one row per aircraft tested; the place is chosen without the hour of the flyby).

Fits by maximum likelihood (scipy only) and compares, by log-likelihood, AIC, BIC, likelihood-ratio tests against
the nested parent and, above all, leave-one-site-out cross-validated log-likelihood and Brier score:
  references   the rendered law (earshot.evidence.p_prop, nothing fitted) and a constant;
  covariates   logit in log r; + log altitude; elevation angle instead; + speed; + type groups (piston incl.
               unknown type / turbine fixed-wing / helicopter; the helicopters are separated, 0 found, so that
               model is fitted with Firth's penalty, and a pooled 2-group version is fitted by plain ML);
               log r x log altitude; + every extra numeric column the table gains (e.g. a background level);
  form         logit / probit / complementary log-log in log r; capped logistic p_max * logistic(.) (the score's);
  chance       P = pc + (1 - pc) p_heard: pc per row from a `p_chance` column if the table has one, else the
               per-aircraft chance rate measured on the rendered fit cases (fixed), and one fitted constant;
  sites        random intercept (logit-normal, Gauss-Hermite), a beta-distributed site ceiling (P = theta *
               logistic(.), theta ~ Beta across sites: the beta-binomial version), 2 latent classes of sites.
Random-effect models predict a held-out site with the population-average probability. The candidate law is the
simplest model (fewest parameters) whose cross-validated log-likelihood is within one standard error of the best
(SE of the summed difference from the row-by-row paired differences); its stability is the share of 200 bootstrap resamples of sites in which each model is picked.
Rerun as-is when flybys.csv grows: new numeric columns get their own model, `elev_deg` is used if present.

Writes results/detection_models/{models.json, models.csv, calibration.csv, curves.png}.
Usage: python scripts/detection_models.py [--flybys results/real_flybys/flybys.csv] [--out results/detection_models]"""
import argparse, json, os, sys, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single core: small matrices, and the machine is shared
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp, ndtr, roots_hermite, roots_jacobi
from scipy.stats import chi2
os.environ.pop("EARSHOT_PROP_LAW", None)  # the reference is the score's default law
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot import evidence as ev  # noqa: E402

KNOWN = {"site", "hour", "hex", "type", "kind", "range_m", "alt_m", "speed_ms", "z", "shift_s", "found", "found_all",
         "p_chance"}  # z, shift_s and found_all are outcomes, not covariates
EPS = 1e-12
BOUNDS = {"log_sigma": (-6, 3), "log_phi": (-3, 8), "d": (-6, 4), "cap": (-10, 12), "pc": (-20, 3)}
GH_T, GH_W = roots_hermite(30)
GH_W = GH_W / np.sqrt(np.pi)


def fit(X, y):
    """Logit P(y=1) = 1 / (1 + exp(-X beta)): beta, standard errors, log-likelihood (used by ab_detection_law.py)."""
    nll = lambda b: float(np.sum(np.logaddexp(0.0, X @ b) - y * (X @ b)))
    r = minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    return r.x, np.sqrt(np.diag(r.hess_inv)), -r.fun


# ---------------------------------------------------------------- data
def kind_group(k):
    k = k if isinstance(k, str) else ""
    return "heli" if k.startswith("H") else ("turbine" if k.endswith(("T", "J")) else "piston")  # unknown -> piston


def chance_per_aircraft(r):
    """Per-aircraft chance rate (z > 4 at any of the timing shifts) at wrong places, pooled over the rendered fit
    cases, by range bin (results/likelihood_fit/chance_by_recording.json, aircraft_found_any_shift / aircraft)."""
    j = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "results/likelihood_fit/chance_by_recording.json")))
    bins = list(j.values())[0]
    hi = np.array([b["r_hi"] for b in bins])
    rate = np.array([sum(v[i]["aircraft_found_any_shift"] for v in j.values()) / sum(v[i]["aircraft"] for v in j.values())
                     for i in range(len(bins))])
    return rate[np.minimum(np.searchsorted(hi, r, side="right"), len(hi) - 1)], dict(zip([f"<{h:.0f} m" for h in hi], rate.round(4).tolist()))


def features(d):
    """Covariate columns (dict of arrays) from whatever columns the table has."""
    r = d.range_m.values.astype(float); alt = np.maximum(d.alt_m.values.astype(float), 50.0)
    g = d.kind.map(kind_group).values
    elev = np.radians(d.elev_deg.values.astype(float)) if "elev_deg" in d else np.arcsin(np.clip(alt / r, 0.0, 1.0))
    F = {"1": np.ones(len(d)), "log r": np.log(r / 1000.0), "log alt": np.log(alt / 1000.0), "elev": elev,
         "speed": d.speed_ms.values / 100.0, "turbine": (g == "turbine") * 1.0, "heli": (g == "heli") * 1.0,
         "not piston": (g != "piston") * 1.0}
    F["log r x log alt"] = F["log r"] * F["log alt"]
    extra = []
    for c in d.columns:
        if c in KNOWN or c == "elev_deg" or not np.issubdtype(d[c].dtype, np.number):
            continue
        v = d[c].values.astype(float); v = np.where(np.isfinite(v), v, np.nanmean(v))  # missing -> mean
        F[c] = (v - v.mean()) / (v.std() or 1.0); extra.append(c)
    return F, extra


# ---------------------------------------------------------------- models
LINKS = {"logit": (expit, log_expit), "probit": (ndtr, None),
         "cloglog": (lambda x: -np.expm1(-np.exp(np.minimum(x, 30))), None)}


class Model:
    """One model. kind: row (independent rows; link, optional cap and chance), firth, re (logit-normal site
    intercept), beta (site ceiling theta ~ Beta), lc (2 latent classes of sites), fixed (rendered law, constant 0 k).
    Parameters are named so that a child starts from its parent's estimate (neutral values for the new ones)."""
    NEUTRAL = {"cap": 9.0, "pc": -9.0, "log_sigma": -4.0, "log_phi": 7.0, "d": -4.0, "pi": 0.0}  # child = parent
    DEFAULT = {"cap": 1.5, "pc": -4.0, "log_sigma": 0.0, "log_phi": 2.0, "d": 0.5, "pi": 0.0}  # a different start

    def __init__(self, name, cols=(), kind="row", link="logit", cap=False, chance="none", parent=None, regular=True,
                 group="covariates"):
        self.name, self.cols, self.kind, self.link, self.cap, self.chance = name, list(cols), kind, link, cap, chance
        self.parent, self.regular, self.group = parent, regular, group
        self.pnames = [f"b[{c}]" for c in self.cols]
        if cap or kind == "beta":
            self.pnames.append("cap")  # logit of p_max (beta: of the mean site ceiling)
        if chance == "fit":
            self.pnames.append("pc")
        self.pnames += {"re": ["log_sigma"], "beta": ["log_phi"], "lc": ["d", "pi"]}.get(kind, [])
        self.k = len(self.pnames)

    # probability of found given the linear predictor (row models), or row probs at an offset
    def _q(self, th, F, off=0.0):
        x = sum(th[i] * F[c] for i, c in enumerate(self.cols)) + off
        p = LINKS[self.link][0](x)
        if self.cap:
            p = expit(th[self.pnames.index("cap")]) * p
        return p

    def _pc(self, th, D):
        if self.chance == "fit":
            return expit(th[self.pnames.index("pc")])
        return D["pc_fixed"] if self.chance == "fixed" else 0.0

    def predict(self, th, D):
        """Population-average P(found) per row."""
        F = D["F"]
        if self.kind == "fixed":
            return D["p_rendered"] if self.name.startswith("rendered") else np.full(len(D["y"]), th[0])
        if self.kind in ("row", "firth"):
            pc = self._pc(th, D)
            return pc + (1 - pc) * self._q(th, F)
        if self.kind == "re":
            s = np.exp(th[-1])
            return sum(w * self._q(th, F, s * np.sqrt(2) * t) for t, w in zip(GH_T, GH_W))
        if self.kind == "beta":
            return expit(th[self.pnames.index("cap")]) * self._q(th, F)
        if self.kind == "lc":
            a2 = -np.exp(th[-2]); pi = expit(th[-1])
            return pi * self._q(th, F) + (1 - pi) * self._q(th, F, a2)

    def loglik(self, th, D):
        """In-sample log-likelihood (marginal over the site effect for the site models)."""
        y, F = D["y"], D["F"]
        if self.kind in ("row", "firth", "fixed"):
            p = np.clip(self.predict(th, D), EPS, 1 - EPS)
            return float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)))
        sid, S = D["sid"], D["nsite"]

        def by_site(p):  # (rows,) -> (sites,) log-lik of each site's rows
            p = np.clip(p, EPS, 1 - EPS)
            return np.bincount(sid, y * np.log(p) + (1 - y) * np.log1p(-p), minlength=S)
        if self.kind == "re":
            s = np.exp(th[-1])
            L = np.stack([by_site(self._q(th, F, s * np.sqrt(2) * t)) + np.log(w) for t, w in zip(GH_T, GH_W)])
        elif self.kind == "beta":
            mu, phi = expit(th[self.pnames.index("cap")]), np.exp(th[-1])
            a, b = max(mu * phi, 1e-3), max((1 - mu) * phi, 1e-3)
            xj, wj = roots_jacobi(40, b - 1, a - 1); wj = wj / wj.sum(); theta = (1 + xj) / 2
            q = self._q(th, F)
            L = np.stack([by_site(tq * q) + np.log(max(w, 1e-300)) for tq, w in zip(theta, wj)])
        else:  # lc
            a2 = -np.exp(th[-2]); pi = np.clip(expit(th[-1]), 1e-9, 1 - 1e-9)
            L = np.stack([by_site(self._q(th, F)) + np.log(pi), by_site(self._q(th, F, a2)) + np.log1p(-pi)])
        return float(logsumexp(L, axis=0).sum())

    def objective(self, th, D):
        ll = self.loglik(th, D)
        if self.kind == "firth":  # Jeffreys prior: + 0.5 log det of the Fisher information (logit)
            X = np.stack([D["F"][c] for c in self.cols], 1); p = expit(X @ th)
            ll += 0.5 * np.linalg.slogdet((X * (p * (1 - p))[:, None]).T @ X)[1]
        return -ll

    def default_start(self):
        return np.array([self.DEFAULT.get(n, 0.0) for n in self.pnames])

    def embed(self, parent, th_parent):
        th = np.array([self.NEUTRAL.get(n, 0.0) for n in self.pnames])
        for n, v in zip(parent.pnames, th_parent):
            if n in self.pnames:
                th[self.pnames.index(n)] = v
        return th


def optimise(m, D, starts, rng, n_random=1):
    """Minimise from each start (plus perturbed copies of the best); returns best theta, loglik, converged (at
    least 2 starts reach the best objective within 0.01) and how many did."""
    if m.kind == "fixed":
        th = np.array([D["y"].mean()]) if m.k else np.zeros(0)
        return th, m.loglik(th, D), True, 1
    bounds = [BOUNDS.get(n, (-30, 30)) for n in m.pnames]
    res = []
    for s in starts:
        r = minimize(m.objective, s, args=(D,), method="L-BFGS-B", bounds=bounds)
        res.append(r)
    for _ in range(n_random):
        best = min(res, key=lambda r: r.fun)
        r = minimize(m.objective, best.x + rng.normal(0, 0.5, m.k), args=(D,), method="L-BFGS-B", bounds=bounds)
        res.append(r)
    best = min(res, key=lambda r: r.fun)
    agree = sum(r.fun <= best.fun + 0.01 for r in res)
    return best.x, m.loglik(best.x, D), bool(agree >= 2), int(agree)


def build_models(extra, has_pc_column):
    M = [Model("rendered law", kind="fixed", group="reference"), Model("constant", kind="fixed", group="reference")]
    M[1].k, M[1].pnames = 1, ["p"]
    r, ra = ["1", "log r"], ["1", "log r", "log alt"]
    M += [Model("log r", r, parent="constant"),
          Model("log r + log alt", ra, parent="log r"),
          Model("log r + elevation", r + ["elev"], parent="log r"),
          Model("log r + log alt + speed", ra + ["speed"], parent="log r + log alt"),
          Model("log r + log alt + not-piston", ra + ["not piston"], parent="log r + log alt"),
          Model("log r + log alt + type3 (Firth)", ra + ["turbine", "heli"], kind="firth", parent="log r + log alt", regular=False),
          Model("log r x log alt", ra + ["log r x log alt"], parent="log r + log alt")]
    M += [Model(f"log r + log alt + {c}", ra + [c], parent="log r + log alt") for c in extra]
    M += [Model("probit log r", r, link="probit", group="form"),
          Model("cloglog log r", r, link="cloglog", group="form"),
          Model("capped logit log r", r, cap=True, parent="log r", regular=False, group="form"),
          Model("capped logit log r + log alt", ra, cap=True, parent="log r + log alt", regular=False, group="form")]
    fixed = "chance per row" if has_pc_column else "chance rendered"
    M += [Model(f"{fixed} + log r", r, chance="fixed", group="chance"),
          Model(f"{fixed} + log r + log alt", ra, chance="fixed", group="chance"),
          Model("chance fitted + log r", r, chance="fit", parent="log r", regular=False, group="chance"),
          Model("chance fitted + log r + log alt", ra, chance="fit", parent="log r + log alt", regular=False, group="chance")]
    M += [Model("site RE + log r", r, kind="re", parent="log r", regular=False, group="sites"),
          Model("site RE + log r + log alt", ra, kind="re", parent="log r + log alt", regular=False, group="sites"),
          Model("site beta ceiling + log r", r, kind="beta", parent="capped logit log r", regular=False, group="sites"),
          Model("site beta ceiling + log r + log alt", ra, kind="beta", parent="capped logit log r + log alt", regular=False, group="sites"),
          Model("2 site classes + log r", r, kind="lc", parent="log r", regular=False, group="sites"),
          Model("2 site classes + log r + log alt", ra, kind="lc", parent="log r + log alt", regular=False, group="sites")]
    return M


def subset(D, idx):
    sites = np.unique(D["sid"][idx]); remap = {s: i for i, s in enumerate(sites)}
    return dict(y=D["y"][idx], F={c: v[idx] for c, v in D["F"].items()}, pc_fixed=np.asarray(D["pc_fixed"])[idx],
                p_rendered=D["p_rendered"][idx], sid=np.array([remap[s] for s in D["sid"][idx]]), nsite=len(sites))


def row_ll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return y * np.log(p) + (1 - y) * np.log1p(-p)


def choose(cv_row, ks):
    """Best by summed held-out log-likelihood; candidate = fewest parameters within one standard error of the best
    (SE of the summed difference to the best, from the row-by-row paired differences)."""
    tot = cv_row.sum(0); b = int(np.argmax(tot)); n = cv_row.shape[0]
    se = np.sqrt(n) * np.std(cv_row - cv_row[:, [b]], axis=0, ddof=1)
    ok = [i for i in range(len(ks)) if tot[i] >= tot[b] - se[i]]
    c = min(ok, key=lambda i: (ks[i], -tot[i]))
    return b, c, se


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(); ap.add_argument("--flybys", default="results/real_flybys/flybys.csv")
    ap.add_argument("--out", default="results/detection_models"); ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0)
    d = pd.read_csv(a.flybys, dtype={"kind": str, "type": str})
    F, extra = features(d); y = d.found.values.astype(float); n = len(d)
    sites = sorted(d.site.unique()); sid = d.site.map({s: i for i, s in enumerate(sites)}).values
    pc_rend, pc_table = chance_per_aircraft(d.range_m.values)
    has_pc = "p_chance" in d
    D = dict(y=y, F=F, sid=sid, nsite=len(sites), pc_fixed=d.p_chance.values if has_pc else pc_rend,
             p_rendered=np.clip(ev.p_prop(d.range_m.values), 1e-6, 1 - 1e-6))
    M = build_models(extra, has_pc); byname = {m.name: m for m in M}
    print(f"{n} flybys, {int(y.sum())} found, {len(sites)} sites; extra columns: {extra or 'none'}; "
          f"chance: {'per-row column' if has_pc else 'rendered per-aircraft rate ' + str(pc_table)}", flush=True)

    # in-sample fits, parents first
    est, rows = {}, []
    for m in M:
        starts = [m.default_start()]
        if m.parent:
            starts.append(m.embed(byname[m.parent], est[m.parent][0]))
        th, ll, ok, agree = optimise(m, D, starts, rng, n_random=1)
        est[m.name] = (th, ll)
        row = dict(name=m.name, group=m.group, k=m.k, parent=m.parent, loglik=ll, aic=2 * m.k - 2 * ll,
                   bic=m.k * np.log(n) - 2 * ll, converged=ok, starts_at_best=f"{agree}/{len(starts) + 1}" if m.kind != "fixed" else "-",
                   params=dict(zip(m.pnames, np.round(th, 4).tolist())))
        if m.parent:
            pk, pll = byname[m.parent].k, est[m.parent][1]
            lr = 2 * (ll - pll); row["nested_ok"] = bool(ll >= pll - 1e-4)
            if m.regular:
                row["lrt_p"], row["lrt_note"] = float(chi2.sf(max(lr, 0), m.k - pk)), f"chi2({m.k - pk})"
            elif m.kind == "firth":
                row["lrt_p"], row["lrt_note"] = None, "penalised fit: no LRT (log-lik is unpenalised at the Firth estimate)"
            elif m.kind == "lc":
                row["lrt_p"], row["lrt_note"] = None, "not regular (class parameters unidentified under the parent)"
            else:
                row["lrt_p"], row["lrt_note"] = float(0.5 * chi2.sf(max(lr, 0), 1)), "boundary: 50:50 chi-bar2"
        if m.kind in ("row", "firth") and m.link == "logit" and not m.cap and m.chance == "none":
            X = np.stack([F[c] for c in m.cols], 1); p = expit(X @ th)
            row["se"] = dict(zip(m.pnames, np.sqrt(np.diag(np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X))).round(4).tolist()))
        rows.append(row)
        print(f"  fitted {m.name:42s} ll {ll:8.2f}", flush=True)

    # leave-one-site-out
    cover = np.zeros(n, int); pred = {m.name: np.zeros(n) for m in M}
    for s in range(len(sites)):
        te = sid == s; tr = ~te; Dt = subset(D, np.where(tr)[0]); Dv = subset(D, np.where(te)[0]); cover[te] += 1
        e = {}
        for m in M:
            starts = [est[m.name][0], m.default_start()] if m.k else []
            if m.parent:
                starts.append(m.embed(byname[m.parent], e[m.parent]))
            th = optimise(m, Dt, starts, rng, n_random=0)[0] if m.kind != "fixed" else (
                np.array([Dt["y"].mean()]) if m.k else np.zeros(0))
            e[m.name] = th; pred[m.name][te] = m.predict(th, Dv)
        print(f"  held out site {sites[s]} ({te.sum()} rows)", flush=True)
    assert (cover == 1).all(), "CV folds must cover every row once"
    cv_site = np.stack([[row_ll(pred[m.name][sid == s], y[sid == s]).sum() for m in M] for s in range(len(sites))])
    names = [m.name for m in M]; ks = np.array([m.k for m in M])
    cv_row = np.stack([row_ll(pred[m.name], y) for m in M], 1)
    b, c, se = choose(cv_row, ks)
    for i, row in enumerate(rows):
        row["cv_loglik"] = float(cv_site[:, i].sum()); row["cv_se_vs_best"] = float(se[i])
        row["cv_brier"] = float(np.mean((pred[names[i]] - y) ** 2))
        row["cv_loglik_by_site"] = dict(zip([str(s) for s in sites], cv_site[:, i].round(3).tolist()))

    # bootstrap over sites (resampling the held-out site contributions; models not refitted)
    wins_c, wins_b = np.zeros(len(M), int), np.zeros(len(M), int)
    for _ in range(a.boot):
        pick = rng.integers(0, len(sites), len(sites))
        bb, cc, _ = choose(np.concatenate([cv_row[sid == s] for s in pick]), ks); wins_b[bb] += 1; wins_c[cc] += 1
    for i, row in enumerate(rows):
        row["boot_candidate_share"] = wins_c[i] / a.boot; row["boot_best_share"] = wins_b[i] / a.boot

    # calibration of the best 3 by CV (held-out predictions, 5 quantile bins of the prediction)
    order = np.argsort(-cv_site.sum(0)); cal = []
    top = []
    for i in [c, b] + list(order):  # candidate, best, then the next best that predicts differently
        if len(top) < 3 and all(np.max(np.abs(pred[names[i]] - pred[t])) > 0.01 for t in top):
            top.append(names[i])
    for nm in top:
        p = pred[nm]; qs = np.quantile(p, np.linspace(0, 1, 6)); bins = np.clip(np.searchsorted(qs, p, side="right") - 1, 0, 4)
        p_in = byname[nm].predict(est[nm][0], D)
        for k in range(5):
            w = bins == k
            if w.any():
                cal.append(dict(model=nm, bin=k + 1, n=int(w.sum()), heldout_predicted=float(p[w].mean()),
                                insample_predicted=float(p_in[w].mean()), observed=float(y[w].mean()), found=int(y[w].sum())))
    pd.DataFrame(cal).to_csv(f"{a.out}/calibration.csv", index=False, float_format="%.4f")

    # checks
    ll_logr = est["log r"][1]
    checks = dict(nested_ok=all(r.get("nested_ok", True) for r in rows), all_converged=all(r["converged"] for r in rows),
                  folds_cover_each_row_once=True, log_r_loglik=round(ll_logr, 2),
                  log_r_matches_fit_helper=bool(np.isclose(ll_logr, fit(np.stack([F["1"], F["log r"]], 1), y)[2], atol=1e-3)))

    out = dict(n=n, found=int(y.sum()), sites=[int(s) for s in sites], extra_columns=extra,
               chance=("per-row p_chance column" if has_pc else dict(source="rendered fit cases, per aircraft", by_range=pc_table)),
               rule="candidate = fewest parameters among models whose leave-one-site-out log-likelihood is within one "
                    "standard error of the best (SE of the summed difference, from row-by-row paired differences)",
               best=names[b], candidate=names[c], checks=checks, models=rows, calibration=cal,
               notes=["type groups: piston includes rows with unknown type; turbine = turboprop and jet fixed-wing; "
                      "0 helicopters found, so the 3-group model uses Firth's penalty (Jeffreys prior)",
                      "bootstrap resamples sites and the held-out contributions; the models are not refitted",
                      "random-effect models predict a held-out site with the population-average probability"])
    json.dump(out, open(f"{a.out}/models.json", "w"), indent=1)
    flat = [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows]
    pd.DataFrame(flat).to_csv(f"{a.out}/models.csv", index=False, float_format="%.4f")

    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    edges = np.arange(0, 8000, 1000); fig, ax = plt.subplots(figsize=(7.5, 4.6))
    mid, sh, lo, hi = [], [], [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        w = (d.range_m >= e0) & (d.range_m < e1)
        if w.sum():
            k_, n_ = y[w].sum(), w.sum(); ph = k_ / n_; z = 1.96; den = 1 + z * z / n_
            cen = (ph + z * z / (2 * n_)) / den; hw = z * np.sqrt(ph * (1 - ph) / n_ + z * z / (4 * n_ * n_)) / den
            mid.append((e0 + e1) / 2000); sh.append(ph); lo.append(ph - (cen - hw)); hi.append(cen + hw - ph)
            ax.text((e0 + e1) / 2000, -0.07, f"{int(k_)}/{n_}", ha="center", fontsize=8, color="0.35")
    ax.errorbar(mid, sh, yerr=[lo, hi], fmt="o", color="black", capsize=3, label="found share (95 % Wilson)", zorder=5)
    grid = np.linspace(500, 7000, 80)
    show = list(dict.fromkeys(["rendered law", "log r", "log r + log alt", "capped logit log r + log alt", names[c], names[b]]))
    for nm in show:
        m = byname[nm]; curve = []
        for r_ in grid:  # partial dependence: every flyby moved to range r_, other covariates kept
            dd = d.copy(); dd["range_m"] = r_; Fr, _ = features(dd)
            curve.append(m.predict(est[nm][0], dict(D, F=Fr, p_rendered=np.clip(ev.p_prop(np.full(n, r_)), 1e-6, 1),
                                                     pc_fixed=D["pc_fixed"] if has_pc else chance_per_aircraft(np.full(n, r_))[0])).mean())
        tag = " (candidate)" if nm == names[c] else (" (best CV)" if nm == names[b] else "")
        ax.plot(grid / 1000, curve, lw=2 if tag else 1.3, ls="--" if nm == "rendered law" else "-", label=nm + tag)
    ax.set_xlabel("slant range at closest approach (km)"); ax.set_ylabel("P(found)"); ax.set_ylim(-0.1, 1.02)
    ax.set_title(f"Real flybys: {n} aircraft, {len(sites)} sites (curves averaged over the flybys' other covariates)", fontsize=9)
    ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(f"{a.out}/curves.png", dpi=130)

    # table
    print(f"\n{'model':44s} {'k':>2} {'loglik':>8} {'AIC':>7} {'BIC':>7} {'LRT p':>7} {'CV ll':>8} {'SE':>5} {'Brier':>6} {'boot':>5}")
    for r in rows:
        p = r.get("lrt_p"); ps = "" if p is None else f"{p:.3f}"
        print(f"{r['name']:44s} {r['k']:>2} {r['loglik']:8.2f} {r['aic']:7.1f} {r['bic']:7.1f} {ps:>7} {r['cv_loglik']:8.2f} "
              f"{r['cv_se_vs_best']:5.2f} {r['cv_brier']:6.3f} {r['boot_candidate_share']:5.2f}")
    print(f"\nbest by CV: {names[b]}; candidate ({out['rule']}): {names[c]}  {rows[c]['params']}")
    print("checks:", checks)
    print("calibration (held-out):"); print(pd.DataFrame(cal).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
