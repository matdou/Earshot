"""Diagnostic benchmark: where does the truth get lost?

For each recording with a known answer, three stages are measured separately (event-free search,
scripts/tbd_search.py):
  1. scoring:      full score at the true (place, start), and its percentile among random wrong
                   (place, start) pairs in the same box and window;
  2. shortlist:    rank of the true area among all (cell, start) in the cheap shortlist;
  3. verification: with the truth added to the top shortlisted candidates (all fully scored), does it
                   win, by how much, and what verdict results;
  4. pipeline:     is the true region among the distinct shortlist, where its cell-centre score ranks,
                   and what local refinement makes of it versus the refined wrong leaders.
Cases run in parallel (one process per case).

Usage: python scripts/history/benchmark.py OUT.json [--procs 2] [--synthetic-dir results/e5c] [--real] [--resume]
Each case loads a day of traffic (~3 GB in memory for the CONUS file); keep --procs low.
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRIPTS)
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)

N_WRONG = 40
GRID_M = 500.0


def run_case(case):
    from tbd_search import N_REFINE, N_SHORT as N_VERIFY, cpa_rows, curve_map, full_score, local_search, shortlist, slope_map
    from earshot.adsb import engine_class, flights, load_day
    from earshot.audio import Spectrogram
    from earshot.loudness import Loudness
    from earshot.terrain import elevation
    from earshot.traffic import project
    from earshot.verdict import verdict

    tic = time.time()
    rng = np.random.default_rng(0)
    sp = Spectrogram.load(case["spec"])
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(case["loudness"])
    lat0, lon0 = case["center"]
    T, dur, half, win = case["start"], case["dur"], case["half_km"], case["window_s"]
    ground = float(elevation(lat0, lon0))
    segs = flights(load_day(case["day"]), lat0, lon0, half, T - win - 400, T + win + dur + 400, ground_m=ground,
                   keep=("prop", "rotor", "unknown", "jet"))
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    tx, ty = project(np.array([case["truth"][0]]), np.array([case["truth"][1]]), lat0, lon0)
    truth = np.array([tx[0], ty[0], 1.5])
    times = dict(t_load=time.time() - tic)
    lap = time.time()

    def mark(k):
        nonlocal lap
        times[k] = time.time() - lap
        lap = time.time()

    if case.get("shortlist_only"):
        R = curve_map(sp) if case["map"] == "curve" else slope_map(sp)
        xs = np.arange(-half * 1000, half * 1000 + 1, GRID_M)
        X, Y = np.meshgrid(xs, xs)
        grid = np.stack([X.ravel(), Y.ravel()], 1)
        starts = np.arange(T - win, T + win + 1, 10.0)
        P = shortlist(cpa_rows(props, grid, 9000.0), cpa_rows(jets, grid, 3000.0), starts, R, sp.t, ld.peaks, dur,
                      len(grid), map_kind=case["map"])
        near = np.where(np.hypot(grid[:, 0] - truth[0], grid[:, 1] - truth[1]) < 1500)[0]
        k = int(np.argmin(np.abs(starts - T)))
        p_true = max(P[c, kk] for c in near for kk in range(max(0, k - 2), min(len(starts), k + 3)))
        return dict(name=case["name"], map=case["map"], shortlist_cells_above_truth=int((P.max(1) > p_true).sum()),
                    shortlist_n_cells=len(grid), runtime_s=time.time() - tic)

    # 1. scoring
    s_true, det_true, _ = full_score(sp, logpow, ld, props, jets, truth, T)
    wrong = []
    while len(wrong) < N_WRONG:
        xy = rng.uniform(-half * 1000, half * 1000, 2)
        t = rng.uniform(T - win, T + win)
        if np.hypot(*(xy - truth[:2])) < 3000 and abs(t - T) < 120:
            continue
        wrong.append(full_score(sp, logpow, ld, props, jets, np.array([xy[0], xy[1], 1.5]), t)[0])
    pct = float((np.array(wrong) < s_true).mean())
    mark("t_scoring")

    # 2. shortlist (flyby curve templates)
    R = curve_map(sp)
    xs = np.arange(-half * 1000, half * 1000 + 1, GRID_M)
    X, Y = np.meshgrid(xs, xs)
    grid = np.stack([X.ravel(), Y.ravel()], 1)
    starts = np.arange(T - win, T + win + 1, 10.0)
    P = shortlist(cpa_rows(props, grid, 9000.0), cpa_rows(jets, grid, 3000.0), starts, R, sp.t, ld.peaks, dur, len(grid),
                  map_kind="curve")
    near = np.where(np.hypot(grid[:, 0] - truth[0], grid[:, 1] - truth[1]) < 1500)[0]
    k = int(np.argmin(np.abs(starts - T)))
    p_true = max(P[c, kk] for c in near for kk in range(max(0, k - 2), min(len(starts), k + 3)))
    cell_best = P.max(1)
    cells_above = int((cell_best > p_true).sum())
    mark("t_shortlist")

    # 3. verification: truth plus the top distinct shortlisted candidates, all fully scored
    order = np.argsort(-P, axis=None)
    picked = []
    for flat in order:
        c, kk = np.unravel_index(flat, P.shape)
        if any(np.hypot(*(grid[c] - grid[pc])) < 3000 and abs(starts[kk] - starts[pk]) < 60 for pc, pk in picked):
            continue
        picked.append((c, kk))
        if len(picked) >= N_VERIFY:
            break
    first = [full_score(sp, logpow, ld, props, jets, np.array([grid[c][0], grid[c][1], 1.5]), starts[kk]) for c, kk in picked]
    is_true = [bool(np.hypot(*(grid[c] - truth[:2])) < 3000 and abs(starts[kk] - T) < 60) for c, kk in picked]
    cand = [f[0] for f, t in zip(first, is_true) if not t]
    best_wrong = max(cand) if cand else -np.inf
    mark("t_verify")

    # 4. pipeline emulation (as tbd_search): rank of the true region among the distinct shortlist, its score at
    #    the cell centre, and after local refinement, against the refined wrong leaders
    region = dict(region_in_shortlist=any(is_true))
    if any(is_true):
        i = is_true.index(True)
        c, kk = picked[i]
        order1 = sorted(range(len(first)), key=lambda j: -first[j][0])
        sc_ref, O_ref, T_ref, _ = local_search(sp, logpow, ld, props, jets, grid[c], starts[kk], first[i][2])
        wrong_ref = [local_search(sp, logpow, ld, props, jets, grid[picked[j][0]], starts[picked[j][1]], first[j][2])[0]
                     for j in order1 if not is_true[j]][:N_REFINE]
        region.update(region_proxy_rank=i, region_centre_score=float(first[i][0]),
                      region_centre_rank=order1.index(i), region_refined_score=float(sc_ref),
                      region_refined_err_m=float(np.hypot(*(O_ref[:2] - truth[:2]))), region_refined_dt=float(T_ref - T),
                      wrong_refined_max=float(max(wrong_ref)) if wrong_ref else None)
    mark("t_pipeline")
    label, p, gap, _ = verdict(s_true, cand, n_tail=min(10, len(cand))) if s_true > best_wrong else ("truth loses", np.nan, s_true - best_wrong, np.nan)
    return dict(name=case["name"], kind=case["kind"], n_props=len(props), n_jets=len(jets),
                truth_score=float(s_true), truth_found=det_true["found"], truth_jets=det_true["jets"],
                truth_percentile_vs_random=pct, random_max=float(max(wrong)),
                shortlist_cells_above_truth=cells_above, shortlist_n_cells=len(grid),
                verify_best_wrong=float(best_wrong), verify_margin=float(s_true - best_wrong),
                verify_verdict=label, verify_p=float(p) if p == p else None, **region, **times, runtime_s=time.time() - tic)


def cases(synthetic_dir, real):
    out = []
    for js in sorted(glob.glob(f"{synthetic_dir}/case*.json")):
        d = js[:-5]
        if not (os.path.exists(f"{d}/spec.npz") and os.path.exists(f"{d}/loudness.npz")):
            continue
        t = json.load(open(js))
        reg = os.path.basename(d).split("_", 1)[1]
        from e2_real_traffic import REGIONS
        lat0, lon0, _ = REGIONS[reg]
        out.append(dict(name=os.path.basename(d), kind="synthetic", spec=f"{d}/spec.npz", loudness=f"{d}/loudness.npz",
                        day="data/adsb_20250715_conus_low.parquet", center=(lat0, lon0), truth=(t["lat"], t["lon"]),
                        start=t["start"], dur=t["dur"], half_km=30.0, window_s=3600.0))
    if real:
        out.append(dict(name="oyster_bay_real", kind="real", spec="results/centre_island/audit/spec_low.npz",
                        loudness="results/centre_island/loudness.npz", day="data/adsb_20260908_nyc.parquet",
                        center=(40.85, -73.5), truth=(40.876466, -73.524951), start=1788898650.0, dur=3600.0,
                        half_km=40.0, window_s=1800.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--synthetic-dir", default="results/e5c")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip cases already in OUT (e.g. after a crash)")
    ap.add_argument("--shortlist-only", choices=("slope", "curve"), help="only measure shortlist survival with this map")
    a = ap.parse_args()
    todo = cases(a.synthetic_dir, a.real)
    if a.shortlist_only:
        todo = [dict(c, shortlist_only=True, map=a.shortlist_only) for c in todo]
    done = json.load(open(a.out)) if a.resume and os.path.exists(a.out) else []
    todo = [c for c in todo if c["name"] not in {r["name"] for r in done}]
    print(f"{len(todo)} cases on {a.procs} processes", flush=True)
    rows = list(done)
    # maxtasksperchild=1: each case in a fresh process, so memory is returned between cases
    with Pool(a.procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_case, todo):
            rows.append(r)
            print(json.dumps(r), flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
    if a.shortlist_only:
        for r in sorted(rows, key=lambda r: r["name"]):
            print(f"{r['name']:28s} cells above truth {r['shortlist_cells_above_truth']:6d}/{r['shortlist_n_cells']}")
        return
    print(f"\n{'case':28s} {'truth':>6s} {'pct':>5s} {'cells>truth':>12s} {'margin':>7s} verdict")
    for r in sorted(rows, key=lambda r: r["name"]):
        print(f"{r['name']:28s} {r['truth_score']:6.1f} {r['truth_percentile_vs_random']:5.2f} "
              f"{r['shortlist_cells_above_truth']:6d}/{r['shortlist_n_cells']:<6d} {r['verify_margin']:7.1f} {r['verify_verdict']}")
    print(f"\n{'case':28s} {'in30':>4s} {'prox#':>5s} {'ctr':>6s} {'ctr#':>4s} {'refd':>6s} {'err':>6s} {'wrong':>6s}")
    for r in sorted(rows, key=lambda r: r["name"]):
        if not r.get("region_in_shortlist"):
            print(f"{r['name']:28s}   no")
            continue
        print(f"{r['name']:28s}  yes {r['region_proxy_rank']:5d} {r['region_centre_score']:6.1f} {r['region_centre_rank']:4d} "
              f"{r['region_refined_score']:6.1f} {r['region_refined_err_m']:6.0f} {r['wrong_refined_max'] or float('nan'):6.1f}")


if __name__ == "__main__":
    main()
