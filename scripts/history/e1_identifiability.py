"""E1: Cramér–Rao bound on microphone position from one or two flybys with known trajectories.

Measurements: ridge log-frequency at 1 Hz while the slant range is below R_aud.
Unknowns: microphone east/north, optionally clock offset b, and the source tone modelled as
log f0(t) = polynomial of degree p (p = -1 means f0 known exactly).

The bound is local (curvature at the truth). Mirror ambiguity and distant modes are handled by
the global search experiments, not here.
"""
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot.physics import predict_log_freq, straight_track, C0  # noqa: E402

R_AUD = 3000.0  # m slant range over which the tone is measured
DT = 1.0  # s between ridge samples


def design(flights, O, p, clock_unknown, sigma):
    """Return Fisher information for theta = (x, y, [b], f0 coefs per flight)."""
    rows, sig = [], []
    eps = 0.5
    blocks = []
    for (te, S) in flights:
        rng = np.linalg.norm(S - O, axis=1)
        tr_e = te + rng / C0
        ok = rng < R_AUD
        if ok.sum() < 5:
            continue
        tq = np.arange(np.ceil(tr_e[ok].min()), np.floor(tr_e[ok].max()), DT)
        if len(tq) < 5:
            continue
        base = predict_log_freq(S, te, O, tq)[0]
        dx = (predict_log_freq(S, te, O + [eps, 0, 0], tq)[0] - predict_log_freq(S, te, O - [eps, 0, 0], tq)[0]) / (2 * eps)
        dy = (predict_log_freq(S, te, O + [0, eps, 0], tq)[0] - predict_log_freq(S, te, O - [0, eps, 0], tq)[0]) / (2 * eps)
        db = (predict_log_freq(S, te, O, tq + 0.05)[0] - predict_log_freq(S, te, O, tq - 0.05)[0]) / 0.1
        good = np.isfinite(base) & np.isfinite(dx) & np.isfinite(dy) & np.isfinite(db)
        tq, dx, dy, db = tq[good], dx[good], dy[good], db[good]
        tn = (tq - tq.mean()) / max(1.0, (tq.max() - tq.min()) / 2)
        F0 = np.stack([tn ** k for k in range(p + 1)], 1) if p >= 0 else np.zeros((len(tq), 0))
        blocks.append((dx, dy, db, F0))
    if not blocks:
        return None
    n_f0 = sum(b[3].shape[1] for b in blocks)
    n_g = 3 if clock_unknown else 2
    J = []
    col = n_g
    for dx, dy, db, F0 in blocks:
        Jb = np.zeros((len(dx), n_g + n_f0))
        Jb[:, 0], Jb[:, 1] = dx, dy
        if clock_unknown:
            Jb[:, 2] = db
        Jb[:, col:col + F0.shape[1]] = F0
        col += F0.shape[1]
        J.append(Jb)
    J = np.concatenate(J)
    return J.T @ J / sigma ** 2


def pos_bound(Fi):
    if Fi is None:
        return np.inf, np.inf
    try:
        cov = np.linalg.inv(Fi)[:2, :2]
    except np.linalg.LinAlgError:
        return np.inf, np.inf
    ev = np.linalg.eigvalsh(cov)
    if np.any(ev <= 0):
        return np.inf, np.inf
    return float(np.sqrt(ev[1])), float(np.sqrt(ev[0]))  # major, minor 1-sigma (m)


def main():
    out = {"R_aud_m": R_AUD, "rows": []}
    v = 55.0
    for h, off, sigma, p, clk in itertools.product([300, 900], [0, 300, 1000, 2000], [3e-4, 1e-3, 3e-3],
                                                   [-1, 0, 1, 2, 3], [False, True]):
        te, S = straight_track(v, h, off, 240.0)
        Fi = design([(te, S)], np.zeros(3), p, clk, sigma)
        a, b = pos_bound(Fi)
        out["rows"].append(dict(case="1 straight", h=h, offset=off, sigma=sigma, p=p, clock=clk, major=a, minor=b))
        # same flyby while turning at standard rate (3 deg/s) — breaks mirror symmetry
        te, S = straight_track(v, h, off, 240.0, turn_rate_deg=1.5)
        Fi = design([(te, S)], np.zeros(3), p, clk, sigma)
        a, b = pos_bound(Fi)
        out["rows"].append(dict(case="1 turning 1.5deg/s", h=h, offset=off, sigma=sigma, p=p, clock=clk, major=a, minor=b))
        # two crossing straight flights
        te1, S1 = straight_track(v, h, off, 240.0, heading_deg=90)
        te2, S2 = straight_track(70.0, h + 300, 800, 240.0, heading_deg=10)
        te2 = te2 + 60.0
        Fi = design([(te1, S1), (te2, S2)], np.zeros(3), p, clk, sigma)
        a, b = pos_bound(Fi)
        out["rows"].append(dict(case="2 crossing", h=h, offset=off, sigma=sigma, p=p, clock=clk, major=a, minor=b))
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/e1_identifiability.json", "w"), indent=1)

    # compact table: sigma=1e-3, clock known
    print("1-sigma position error (major/minor axis, m). sigma(log f)=1e-3, time known, R=3 km")
    print(f"{'case':20s} {'h':>5s} {'off':>5s} | " + " | ".join(f"p={p:>2d}" for p in [-1, 0, 1, 2, 3]))
    for case in ["1 straight", "1 turning 1.5deg/s", "2 crossing"]:
        for h in [300, 900]:
            for off in [0, 300, 1000, 2000]:
                cells = []
                for p in [-1, 0, 1, 2, 3]:
                    r = [x for x in out["rows"] if x["case"] == case and x["h"] == h and x["offset"] == off
                         and x["sigma"] == 1e-3 and x["p"] == p and not x["clock"]][0]
                    cells.append(f"{r['major']:7.0f}/{r['minor']:<5.0f}" if np.isfinite(r["major"]) else "   inf     ")
                print(f"{case:20s} {h:5d} {off:5d} | " + " | ".join(cells))
    print()
    print("Effect of unknown clock (p=1, sigma=1e-3): major axis known-time -> unknown-time")
    for case in ["1 straight", "2 crossing"]:
        for h in [300, 900]:
            for off in [300, 1000]:
                r0 = [x for x in out["rows"] if x["case"] == case and x["h"] == h and x["offset"] == off and x["sigma"] == 1e-3 and x["p"] == 1 and not x["clock"]][0]
                r1 = [x for x in out["rows"] if x["case"] == case and x["h"] == h and x["offset"] == off and x["sigma"] == 1e-3 and x["p"] == 1 and x["clock"]][0]
                print(f"  {case:12s} h={h} off={off}: {r0['major']:.0f} m -> {r1['major']:.0f} m")


if __name__ == "__main__":
    main()
