"""Detection model on the 5 km table (results/detect_v2/passes_v2.parquet): P(heard) per pass, distance in continuous form.

heard = z > the class threshold of its dataset (95th percentile of z at the 24 wrong offsets of all its passes: 5 %
false alarm). Models, each a logistic regression fitted by Newton's method (ridge penalty on the many-level effects):
  M0  intercept per dataset x class
  M1  + log slant distance, one slope per dataset x class
  M2  + height above the microphone (km) and ground speed (per 100 m/s), per class
  M3  + aircraft type (ICAO designator, types with >= 20 passes; ridge)
  M4  + day effect (one per NYC stream / A2O sensor-day; ridge)
Validation: grouped cross-validation, NYC leaving one stream out, A2O leaving one site (4 sensors) out; held-out
log-loss and Brier score per dataset. Chance rate alpha(d): the same logistic form (dataset x class intercept + slope
on log distance) fitted to the share of the 24 wrong offsets above the threshold, per pass.
Output: results/detection_model/summary.json, coefficients.csv; drafts/figures/fig_detection_model.png.
Usage: python -I scripts/detection_model.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/detection_model"
CLASSES = ("jet", "prop", "rotor")
MIN_TYPE = 20
RIDGE = 1.0


def load():
    D = pd.read_parquet(ROOT / "results/detect_v2/passes_v2.parquet")
    D = D[D.cls.isin(CLASSES) & (D.slant_m > 0)].copy()
    W = np.vstack(D.z_wrong.values).astype(float)
    D["thr"] = np.nan
    for (ds, c), i in D.groupby(["dataset", "cls"]).groups.items():
        w = W[D.index.get_indexer(i)]
        D.loc[i, "thr"] = np.percentile(w[~np.isnan(w)], 95)
    D["y"] = (D.z > D.thr).astype(float)
    D["chance"] = np.nanmean(W > D.thr.values[:, None], 1)
    ex = {s["site"]: s["region"] for s in json.load(open(ROOT / "data/a2o/sites_exact.json"))["sites"]}
    D["group"] = np.where(D.dataset == "nyc", D.unit.str.rsplit("_h", n=1).str[0],
                          "site" + D.unit.str.split("_").str[0].map(lambda s: str(ex.get(int(s), s)) if s.isdigit() else s))
    D["day"] = np.where(D.dataset == "nyc", D.group, D.unit.str.rsplit("_", n=1).str[0])
    D["logd"] = np.log(D.slant_m / 1000.0)
    D["height"] = D.alt_m / 1000.0
    D["speed"] = D.speed_ms / 100.0
    return D.reset_index(drop=True)


def design(D, level, types=None, days=None):
    """Columns and a mask of which columns are ridge-penalised."""
    cols, pen, names = [], [], []
    for ds in ("nyc", "a2o"):
        for c in CLASSES:
            cols.append(((D.dataset == ds) & (D.cls == c)).astype(float).values)
            pen.append(False)
            names.append(f"{ds}:{c}")
    if level >= 1:  # one distance slope per dataset x class (sites differ: city noise vs quiet bush)
        for ds in ("nyc", "a2o"):
            for c in CLASSES:
                cols.append(np.where((D.cls == c) & (D.dataset == ds), D.logd, 0.0))
                pen.append(False)
                names.append(f"logd:{ds}:{c}")
    if level >= 2:
        for v in ("height", "speed"):
            for c in CLASSES:
                cols.append(np.where(D.cls == c, D[v], 0.0))
                pen.append(False)
                names.append(f"{v}:{c}")
    if level >= 3:
        for t in types:
            cols.append((D.type == t).astype(float).values)
            pen.append(True)
            names.append(f"type:{t}")
    if level >= 4:
        for d in days:
            cols.append((D.day == d).astype(float).values)
            pen.append(True)
            names.append(f"day:{d}")
    return np.column_stack(cols), np.array(pen), names


def fit(X, y, pen, w=None):
    w = np.ones(len(y)) if w is None else w
    b = np.zeros(X.shape[1])
    P = np.diag(np.where(pen, RIDGE, 1e-6))
    for _ in range(100):
        p = special.expit(X @ b)
        g = X.T @ (w * (y - p)) - P @ b
        H = X.T @ (X * (w * p * (1 - p))[:, None]) + P
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b, np.linalg.inv(H)


def scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), float(np.mean((y - p) ** 2))


def cv(D, level):
    types = sorted(t for t, n in D.type.value_counts().items() if n >= MIN_TYPE)
    days = sorted(D.day.unique())
    p = np.full(len(D), np.nan)
    for g in D.group.unique():
        te = (D.group == g).values
        X, pen, _ = design(D, level, types, days)
        b, _ = fit(X[~te], D.y.values[~te], pen)
        p[te] = special.expit(X[te] @ b)  # held-out days and unseen types get effect 0 (the class mean)
    out = {}
    for ds in ("nyc", "a2o"):
        m = (D.dataset == ds).values
        out[ds] = dict(zip(("logloss", "brier"), scores(D.y.values[m], p[m])))
    return out, p


def main():
    D = load()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(passes={ds: int((D.dataset == ds).sum()) for ds in ("nyc", "a2o")},
               heard_share={f"{ds}:{c}": float(x.y.mean()) for (ds, c), x in D.groupby(["dataset", "cls"])},
               thresholds={f"{ds}:{c}": float(x.thr.iloc[0]) for (ds, c), x in D.groupby(["dataset", "cls"])}, cv={})
    preds = {}
    for level in range(5):
        res["cv"][f"M{level}"], preds[level] = cv(D, level)
        print(f"M{level}", res["cv"][f"M{level}"], flush=True)
    types = sorted(t for t, n in D.type.value_counts().items() if n >= MIN_TYPE)
    days = sorted(D.day.unique())
    best = min(range(5), key=lambda k: res["cv"][f"M{k}"]["nyc"]["logloss"] + res["cv"][f"M{k}"]["a2o"]["logloss"])
    X, pen, names = design(D, 2)
    b, cov = fit(X, D.y.values, pen)
    # standard errors by group bootstrap (passes of one stream / site are not independent)
    rng = np.random.default_rng(0)
    gs = D.group.unique()
    boot = []
    for _ in range(200):
        smp = rng.choice(gs, len(gs))
        idx = np.concatenate([np.flatnonzero(D.group.values == g) for g in smp])
        bb, _ = fit(X[idx], D.y.values[idx], pen)
        boot.append(bb)
    se = np.std(boot, 0)
    C = pd.DataFrame(dict(term=names, coef=b, se_group_bootstrap=se, se_naive=np.sqrt(np.diag(cov))))
    Xb, penb, namesb = design(D, best, types, days)
    bb, _ = fit(Xb, D.y.values, penb)
    tt = {n[5:]: float(v) for n, v in zip(namesb, bb) if n.startswith("type:")}
    res["best_model"] = f"M{best}"
    res["type_effects_logodds"] = dict(sorted(tt.items(), key=lambda kv: kv[1]))
    # chance rate alpha(d), per dataset x class, from the wrong offsets
    Xa, pena, namesa = design(D, 1)
    ba, _ = fit(np.repeat(Xa, 2, 0), np.tile([1.0, 0.0], len(D)), np.repeat(pena[None], 1, 0)[0],
                w=np.column_stack([D.chance.values, 1 - D.chance.values]).ravel() * 24)
    res["chance_model"] = {n: float(v) for n, v in zip(namesa, ba)}
    C.to_csv(OUT / "coefficients.csv", index=False)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    print(C.to_string(index=False))
    print(json.dumps({k: res[k] for k in ("best_model", "chance_model")}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"jet": "#257de0", "prop": "#f47230", "rotor": "#00b894"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    dd = np.linspace(0.3, 5.0, 100)
    for ax, ds in zip(axs, ("nyc", "a2o")):
        for c in CLASSES:
            x = D[(D.dataset == ds) & (D.cls == c)]
            if len(x) < 30:
                continue
            k = names.index
            h, s = x.height.median(), x.speed.median()
            lin = b[k(f"{ds}:{c}")] + b[k(f"logd:{ds}:{c}")] * np.log(dd) + b[k(f"height:{c}")] * h + b[k(f"speed:{c}")] * s
            ax.plot(dd, special.expit(lin), color=col[c], lw=2, label=f"{c} (n={len(x)})")
            la = ba[namesa.index(f"{ds}:{c}")] + ba[namesa.index(f"logd:{ds}:{c}")] * np.log(dd)
            ax.plot(dd, special.expit(la), color=col[c], lw=1, ls=":")
            o = np.argsort(x.slant_m.values)
            ax.plot(x.slant_m.values[o] / 1000, pd.Series(x.y.values[o]).rolling(max(15, len(x) // 15), center=True).mean(),
                    color=col[c], lw=0.8, alpha=0.5)
        ax.set_title(f"{ds.upper()}: P(heard) vs slant distance (solid: model, thin: moving average, dotted: chance)",
                     fontsize=8, loc="left")
        ax.set_xlabel("slant distance (km)")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("share heard")
    fig.tight_layout()
    (ROOT / "drafts/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "drafts/figures/fig_detection_model.png", dpi=180)


if __name__ == "__main__":
    sys.exit(main())
