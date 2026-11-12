"""Binary choice: is a propeller aircraft at distance r found in real audio? Fits, by maximum likelihood on the
flybys of scripts/real_flybys.py (place chosen without the hour of the flyby), a ladder of logit models and
compares them with the law fitted on rendered audio (earshot.evidence.p_prop), by log-likelihood, AIC, BIC and
likelihood-ratio tests. Usage: python scripts/fit_real_detection.py [--out results/real_flybys]"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot import evidence as ev  # noqa: E402


def fit(X, y):
    """Logit P(y=1) = 1 / (1 + exp(-X beta)): beta, standard errors, log-likelihood."""
    nll = lambda b: float(np.sum(np.logaddexp(0.0, X @ b) - y * (X @ b)))
    r = minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    return r.x, np.sqrt(np.diag(r.hess_inv)), -r.fun


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/real_flybys"); a = ap.parse_args()
    d = pd.read_csv(f"{a.out}/flybys.csv"); y = d.found.values.astype(float); n = len(d)
    lr = np.log(d.range_m.values / 1000.0); one = np.ones(n)
    sites = sorted(d.site.unique()); S = np.stack([(d.site == s).values.astype(float) for s in sites[1:]], 1)
    heli = d.kind.str.startswith("H").values.astype(float); piston = d.kind.str.endswith("P").values.astype(float)
    alt = np.log(np.maximum(d.alt_m.values, 50.0) / 1000.0)
    models = {"constant": one[:, None], "log r": np.c_[one, lr], "log r + piston + helicopter": np.c_[one, lr, piston, heli],
              "log r + log altitude": np.c_[one, lr, alt], "log r + site": np.c_[one, lr, S]}
    p0 = np.clip(ev.p_prop(d.range_m.values), 1e-6, 1 - 1e-6)
    ll0 = float(np.sum(y * np.log(p0) + (1 - y) * np.log(1 - p0)))
    out = dict(n=n, found=int(y.sum()), sites=[int(s) for s in sites],
               models=[dict(name="rendered law (no parameter fitted here)", k=0, loglik=ll0, aic=-2 * ll0, bic=-2 * ll0)])
    base = None
    for name, X in models.items():
        b, se, ll = fit(X, y); k = X.shape[1]
        m = dict(name=name, k=k, loglik=ll, aic=2 * k - 2 * ll, bic=k * np.log(n) - 2 * ll, beta=b.tolist(), se=se.tolist())
        if name == "log r":
            base = (ll, k); out["curve"] = {f"{r} km": float(1 / (1 + np.exp(-(b[0] + b[1] * np.log(r))))) for r in (1, 2, 3, 4, 5, 6)}
            out["rendered_curve"] = {f"{r} km": float(ev.p_prop(1000.0 * r)) for r in (1, 2, 3, 4, 5, 6)}
        elif base and name != "constant":
            m["lrt_vs_log_r_p"] = float(chi2.sf(2 * (ll - base[0]), k - base[1]))
        out["models"].append(m)
    c, lg = out["models"][1], out["models"][2]; lg["lrt_vs_constant_p"] = float(chi2.sf(2 * (lg["loglik"] - c["loglik"]), 1))
    json.dump(out, open(f"{a.out}/detection_fit.json", "w"), indent=1)
    for m in out["models"]:
        print(f"{m['name']:42s} k {m['k']}  loglik {m['loglik']:8.2f}  AIC {m['aic']:7.2f}  BIC {m['bic']:7.2f}  " + "  ".join(f"{q[:-2]} p={m[q]:.3f}" for q in m if q.startswith("lrt")))
    print("real    ", {k: round(v, 2) for k, v in out["curve"].items()}); print("rendered", {k: round(v, 2) for k, v in out["rendered_curve"].items()})
    print("by site: found / tested / expected by the real law", {int(s): (int(y[d.site == s].sum()), int((d.site == s).sum())) for s in sites})


if __name__ == "__main__":
    main()
