"""T8: Are chance hits independent? Diagnostic of full_score at 2,000 random wrong (place, start) candidates.

Across the 10 synthetic E5 recordings (results/e5c/case000..case009) against their own traffic day
(data/adsb_20250715_conus_low.parquet), samples 200 random wrong (place, start) pairs per recording (2,000 total)
inside the +-30 km search box and +-1 h start window, each at least 5 km or at least 5 min from the truth (specifically
both >= 5 km in position and >= 5 min in start time from the truth, as specified in docs/intern_tasks_next.md).
Evaluates full_score from scripts/tbd_search.py without modification (fresh bases per wrong candidate).

Outputs in results/chance_hits/:
  - candidates.csv: all 2,000 candidate evaluations (case, region, cand_idx, dx_m, dy_m, dt_s, dist_truth_m,
    time_err_s, n_tested, k_found, score, loudness, jet_hits, found_hexes, found_labels)
  - recordings.csv: per-recording summary (n_candidates, total_tested, total_found, pooled_p, mean_n, mean_k,
    var_k, binomial_var_k, pearson_dispersion, beta_binom_rho, lr_bb_vs_binom, p_lr)
  - repeat_aircraft.csv: top repeat-hit aircraft across wrong candidates with track classification
    (circling, straight, formation, duplicate_id), number of track segments, path straightness, and hit rate
  - summary.json & chance_hits.png

Usage:
  python scripts/chance_hits.py --help
  python scripts/chance_hits.py --out results/chance_hits
"""
import argparse
import glob
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betaln, gammaln
from scipy.stats import binom, chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from e2_real_traffic import REGIONS  # noqa: E402
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram, decode, from_file  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.traffic import project  # noqa: E402
import synth_recording  # noqa: E402
from tbd_search import P_CHANCE, full_score  # noqa: E402


N_CANDS_PER_REC = 200
MIN_DIST_TRUTH_M = 5000.0
MIN_DT_TRUTH_S = 300.0
HALF_KM = 30.0
WINDOW_S = 3600.0
SEED = 202608


def ensure_recording_inputs(case_json: Path, day_path: Path, cache_dir: Path) -> tuple[Spectrogram, Loudness, dict]:
    """Load cached spec.npz and loudness.npz for a synthetic E5 case, or render them if not cached."""
    truth = json.loads(case_json.read_text())
    name = case_json.stem
    k = int(name.split("_")[0].replace("case", ""))
    case_dir = case_json.parent / name
    spec_p = case_dir / "spec.npz"
    loud_p = case_dir / "loudness.npz"
    c_spec = cache_dir / f"{name}_spec.npz"
    c_loud = cache_dir / f"{name}_loud.npz"

    if spec_p.is_file() and loud_p.is_file():
        return Spectrogram.load(str(spec_p)), Loudness.load(str(loud_p)), truth
    if c_spec.is_file() and c_loud.is_file():
        return Spectrogram.load(str(c_spec)), Loudness.load(str(c_loud)), truth

    cache_dir.mkdir(parents=True, exist_ok=True)
    clips = bool(glob.glob(str(ROOT / "data/aerosonicdb/audio/0/*.wav")))
    orig_bg, orig_elev = synth_recording.background, synth_recording.elevation
    synth_recording.elevation = lambda lat, lon: truth["ground_m"]
    if not clips:
        def pink_only(n, rng, **kw):
            spec = np.fft.rfft(rng.normal(size=n))
            f = np.fft.rfftfreq(n, 1 / synth_recording.FS)
            spec /= np.sqrt(np.maximum(f, 20.0))
            pink = np.fft.irfft(spec, n)
            pink /= np.std(pink)
            level = 10 ** (np.interp(np.arange(n), np.linspace(0, n, 12), rng.normal(0, 1.5, 12)) / 20)
            return pink * level + 0.05 * rng.normal(size=n)
        synth_recording.background = pink_only

    with tempfile.TemporaryDirectory() as tmp:
        wav = f"{tmp}/{name}.wav"
        argv = sys.argv
        sys.argv = [
            "synth_recording.py", str(day_path), str(truth["lat"]), str(truth["lon"]),
            str(truth["start"]), str(truth["dur"]), wav, "--seed", str(k),
        ]
        try:
            synth_recording.main()
        finally:
            sys.argv = argv
            synth_recording.background, synth_recording.elevation = orig_bg, orig_elev
        sp = from_file(wav)
        ld = Loudness.from_audio(decode(wav, 8000), 8000)
    sp.save(str(c_spec))
    ld.save(str(c_loud))
    return sp, ld, truth


def classify_track(hex_id: str, segs_by_hex: dict, all_segs: list) -> dict:
    """Classify an aircraft's track geometry and source grouping (circling, straight, formation, duplicate_id)."""
    h_segs = segs_by_hex.get(hex_id, [])
    if not h_segs:
        return dict(track_type="unknown", n_segments=0, straightness=np.nan, duration_s=0.0, source_id=hex_id)

    src_id = h_segs[0].source or hex_id
    peer_hexes = sorted({s.hex for s in all_segs if (s.source or s.hex) == src_id})
    has_tisb_dup = hex_id.startswith("~") or any(h.startswith("~") and h != hex_id for h in peer_hexes)
    in_formation = len(peer_hexes) > 1 and not has_tisb_dup

    total_path = 0.0
    net_disp = 0.0
    total_dur = 0.0
    for s in h_segs:
        if len(s.xyz) >= 2:
            steps = np.linalg.norm(np.diff(s.xyz[:, :2], axis=0), axis=1)
            total_path += float(steps.sum())
            net_disp += float(np.linalg.norm(s.xyz[-1, :2] - s.xyz[0, :2]))
            total_dur += float(s.t[-1] - s.t[0])
    straightness = net_disp / max(total_path, 1.0)
    is_circling = straightness < 0.60

    if has_tisb_dup:
        ttype = "duplicate_id"
    elif in_formation:
        ttype = "formation"
    elif is_circling:
        ttype = "circling"
    else:
        ttype = "straight"

    return dict(
        track_type=ttype,
        n_segments=len(h_segs),
        straightness=round(float(straightness), 3),
        duration_s=round(float(total_dur), 1),
        source_id=src_id,
        n_source_hexes=len(peer_hexes),
    )


def beta_binom_ll(k: np.ndarray, n: np.ndarray, p: float, rho: float) -> float:
    """Beta-Binomial log-likelihood with mean p and intra-cluster correlation rho in (0, 1)."""
    mask = n > 0
    k, n = k[mask].astype(float), n[mask].astype(float)
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    if rho <= 1e-7:
        return float(np.sum(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log(1.0 - p)))
    M = (1.0 - rho) / rho
    a, b = p * M, (1.0 - p) * M
    return float(np.sum(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b)))


def fit_beta_binom(k: np.ndarray, n: np.ndarray) -> tuple[float, float, float, float]:
    """Fit Beta-Binomial rho >= 0 at pooled p = sum(k)/sum(n); return (p, rho, ll_bb, ll_binom)."""
    mask = n > 0
    k, n = k[mask], n[mask]
    if len(k) == 0 or n.sum() == 0 or k.sum() == 0:
        return 0.0, 0.0, 0.0, 0.0
    p = float(k.sum() / n.sum())
    ll0 = beta_binom_ll(k, n, p, 0.0)
    res = minimize_scalar(lambda lrho: -beta_binom_ll(k, n, p, 1.0 / (1.0 + np.exp(-lrho))), bounds=(-12.0, 4.0), method="bounded")
    rho = float(1.0 / (1.0 + np.exp(-res.x)))
    ll1 = -float(res.fun)
    if ll1 <= ll0:
        return p, 0.0, ll0, ll0
    return p, rho, ll1, ll0


def pearson_binom_dispersion(k: np.ndarray, n: np.ndarray, p: float | None = None) -> float:
    """Pearson binomial dispersion index sum((k - n p)^2 / (n p (1 - p))) / (M - 1)."""
    mask = n > 0
    k, n = k[mask].astype(float), n[mask].astype(float)
    if len(k) <= 1 or k.sum() == 0:
        return 1.0
    if p is None:
        p = float(k.sum() / n.sum())
    denom = n * p * (1.0 - p)
    return float(np.sum((k - n * p) ** 2 / np.maximum(denom, 1e-9)) / (len(k) - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="data/adsb_20250715_conus_low.parquet")
    ap.add_argument("--e5-dir", default="results/e5c")
    ap.add_argument("--out", default="results/chance_hits")
    ap.add_argument("--cache-dir", default="data/chance_hits")
    ap.add_argument("--n-cands", type=int, default=N_CANDS_PER_REC)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    out_dir = ROOT / args.out
    cache_dir = ROOT / args.cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    day_path = ROOT / args.day
    df_day = load_day(str(day_path))

    case_files = sorted(glob.glob(str(ROOT / args.e5_dir / "case*.json")))
    rng = np.random.default_rng(SEED)

    cand_rows = []
    rec_rows = []
    aircraft_records = []

    for cpath_str in case_files:
        cpath = Path(cpath_str)
        case_name = cpath.stem
        reg = case_name.split("_", 1)[1]
        lat0, lon0, elev = REGIONS[reg]

        sp, ld, truth = ensure_recording_inputs(cpath, day_path, cache_dir)
        logpow = np.log(np.maximum(sp.W, 1e-3))
        t_true = float(truth["start"])
        dur = float(truth["dur"])
        tx, ty = project(np.array([truth["lat"]]), np.array([truth["lon"]]), lat0, lon0)
        true_xy = np.array([tx[0], ty[0]])

        t_from, t_to = t_true - WINDOW_S, t_true + WINDOW_S
        segs = flights(
            df_day, lat0, lon0, HALF_KM, t_from - 400.0, t_to + dur + 400.0,
            ground_m=elev, keep=("prop", "rotor", "unknown", "jet"),
        )
        props = [s for s in segs if engine_class(s.type) != "jet"]
        jets = [s for s in segs if engine_class(s.type) == "jet"]

        segs_by_hex = {}
        for s in props:
            segs_by_hex.setdefault(s.hex, []).append(s)
        track_info = {hx: classify_track(hx, segs_by_hex, props) for hx in segs_by_hex}

        # Precompute per-segment horizontal bounding circle (center, radius) for fast 9 km candidate filtering
        prop_meta = []
        for s in props:
            xy = s.xyz[:, :2]
            c_xy = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
            rad = float(np.linalg.norm(xy - c_xy, axis=1).max())
            prop_meta.append((s, c_xy[0], c_xy[1], rad + 9000.0))

        # Sample args.n_cands wrong (place, start) pairs at least 5 km and 5 min from the truth
        half_m = HALF_KM * 1000.0
        sampled = []
        while len(sampled) < args.n_cands:
            dx = float(rng.uniform(-half_m, half_m))
            dy = float(rng.uniform(-half_m, half_m))
            dt = float(rng.uniform(-WINDOW_S, WINDOW_S))
            dist_truth = float(np.hypot(dx - true_xy[0], dy - true_xy[1]))
            if dist_truth >= MIN_DIST_TRUTH_M and abs(dt) >= MIN_DT_TRUTH_S:
                sampled.append((dx, dy, dt, dist_truth))

        hex_tested_cnt = {hx: 0 for hx in segs_by_hex}
        hex_found_cnt = {hx: 0 for hx in segs_by_hex}
        hex_z_vals = {hx: [] for hx in segs_by_hex}

        for idx_c, (dx, dy, dt, dist_truth) in enumerate(sampled):
            O = np.array([dx, dy, 1.5])
            start_cand = t_true + dt
            near_props = [
                s for s, cx, cy, rmax in prop_meta
                if s.t[-1] >= start_cand - 120.0 and s.t[0] <= start_cand + dur + 120.0
                and np.hypot(dx - cx, dy - cy) <= rmax
            ]
            sc, det, _ = full_score(sp, logpow, ld, near_props, jets, O, start_cand, bases=None)
            found_list = det["found"]
            k_found = len(found_list)
            n_tested = k_found + int(det["missed"])

            found_hexes = []
            for lbl in found_list:
                # format: "TYPE:hex@1234m z5.6"
                left, z_part = lbl.split(" z")
                type_hex, _ = left.split("@")
                _, hx = type_hex.split(":")
                z_val = float(z_part)
                found_hexes.append(hx)
                if hx in hex_found_cnt:
                    hex_found_cnt[hx] += 1
                    hex_z_vals[hx].append(z_val)

            # Count which distinct sources/hexes were tested at this candidate
            tested_sources = set()
            for s in near_props:
                if np.linalg.norm(s.xyz[:, :2] - O[:2], axis=1).min() <= 9000.0:
                    k_idx = int(np.argmin(np.linalg.norm(s.xyz - O, axis=1)))
                    if (np.abs(s.t - s.t[k_idx]) <= 400.0).sum() >= 3:
                        tested_sources.add(s.hex)
            for hx in tested_sources:
                if hx in hex_tested_cnt:
                    hex_tested_cnt[hx] += 1

            cand_rows.append(dict(
                case=case_name,
                region=reg,
                cand_idx=idx_c,
                dx_m=round(dx, 1),
                dy_m=round(dy, 1),
                dt_s=round(dt, 1),
                dist_truth_m=round(dist_truth, 1),
                time_err_s=round(dt, 1),
                n_tested=n_tested,
                k_found=k_found,
                score=round(float(sc), 3),
                loudness=round(float(det["loudness"]), 3),
                jets=det["jets"],
                found_hexes=" ".join(found_hexes),
                found_labels=";".join(found_list),
            ))

        sub_c = [r for r in cand_rows if r["case"] == case_name]
        k_arr = np.array([r["k_found"] for r in sub_c], dtype=int)
        n_arr = np.array([r["n_tested"] for r in sub_c], dtype=int)
        p_rec, rho_rec, ll_bb, ll_bin = fit_beta_binom(k_arr, n_arr)
        lr_rec = 2.0 * (ll_bb - ll_bin)
        phi_rec = pearson_binom_dispersion(k_arr, n_arr, p_rec)
        # Expected binomial variance of k across candidates: E[n p (1-p)] + Var(n) p^2
        binom_var_k = float(np.mean(n_arr * p_rec * (1.0 - p_rec)) + np.var(n_arr, ddof=1) * (p_rec ** 2))
        obs_var_k = float(np.var(k_arr, ddof=1))

        rec_rows.append(dict(
            case=case_name,
            region=reg,
            n_candidates=len(sub_c),
            n_prop_segments=len(props),
            n_distinct_prop_hexes=len(segs_by_hex),
            total_flight_tests=int(n_arr.sum()),
            total_chance_hits=int(k_arr.sum()),
            pooled_p=round(p_rec, 5),
            mean_n_tested=round(float(n_arr.mean()), 2),
            mean_k_found=round(float(k_arr.mean()), 3),
            max_k_found=int(k_arr.max()),
            obs_var_k=round(obs_var_k, 4),
            expected_binom_var_k=round(binom_var_k, 4),
            var_ratio_k=round(obs_var_k / max(binom_var_k, 1e-9), 3),
            pearson_dispersion=round(phi_rec, 3),
            beta_binom_rho=round(rho_rec, 5),
            lr_bb_vs_binom=round(lr_rec, 3),
            p_lr=float(0.5 * chi2.sf(lr_rec, 1)) if lr_rec > 0 else 1.0,
        ))
        print(f"{case_name}: tests={n_arr.sum()}, hits={k_arr.sum()}, p={p_rec:.4f}, phi={phi_rec:.3f}, max_k={k_arr.max()}", flush=True)

        for hx, f_cnt in hex_found_cnt.items():
            if f_cnt > 0:
                tinfo = track_info[hx]
                t_cnt = max(hex_tested_cnt[hx], f_cnt)
                aircraft_records.append(dict(
                    case=case_name,
                    region=reg,
                    hex=hx,
                    type=segs_by_hex[hx][0].type,
                    track_type=tinfo["track_type"],
                    n_segments=tinfo["n_segments"],
                    straightness=tinfo["straightness"],
                    duration_s=tinfo["duration_s"],
                    source_id=tinfo["source_id"],
                    n_source_hexes=tinfo["n_source_hexes"],
                    n_candidates_tested=t_cnt,
                    n_candidates_found=f_cnt,
                    hit_rate_when_tested=round(f_cnt / max(t_cnt, 1), 4),
                    max_z=round(float(max(hex_z_vals[hx])), 2),
                    mean_z=round(float(np.mean(hex_z_vals[hx])), 2),
                ))

    df_cands = pd.DataFrame(cand_rows)
    df_recs = pd.DataFrame(rec_rows)
    df_air = pd.DataFrame(aircraft_records).sort_values(
        ["n_candidates_found", "hit_rate_when_tested", "max_z"], ascending=[False, False, False]
    )

    df_cands.to_csv(out_dir / "candidates.csv", index=False)
    df_recs.to_csv(out_dir / "recordings.csv", index=False)
    df_air.to_csv(out_dir / "repeat_aircraft.csv", index=False)

    # Pooled analysis across all 2,000 candidates with recording-cluster bootstrap
    k_all = df_cands["k_found"].to_numpy(dtype=int)
    n_all = df_cands["n_tested"].to_numpy(dtype=int)
    p_pool, rho_pool, ll_bb_pool, ll_bin_pool = fit_beta_binom(k_all, n_all)
    lr_pool = 2.0 * (ll_bb_pool - ll_bin_pool)
    phi_pool = pearson_binom_dispersion(k_all, n_all, p_pool)

    # Within-recording Pearson dispersion (using each recording's own p_r)
    p_per_cand = df_cands["case"].map(df_recs.set_index("case")["pooled_p"]).to_numpy(dtype=float)
    mask_pos = (n_all > 0) & (p_per_cand > 0)
    phi_within = float(
        np.sum((k_all[mask_pos] - n_all[mask_pos] * p_per_cand[mask_pos]) ** 2
               / (n_all[mask_pos] * p_per_cand[mask_pos] * (1.0 - p_per_cand[mask_pos])))
        / (mask_pos.sum() - len(df_recs))
    )

    # Cluster bootstrap over the 10 recordings
    cases = df_recs["case"].unique()
    case_idx = {c: np.where(df_cands["case"].to_numpy() == c)[0] for c in cases}
    boot_p, boot_phi, boot_rho = [], [], []
    for _ in range(args.n_boot):
        sc = rng.choice(cases, size=len(cases), replace=True)
        idx = np.concatenate([case_idx[c] for c in sc])
        kb, nb = k_all[idx], n_all[idx]
        pb, rhob, _, _ = fit_beta_binom(kb, nb)
        boot_p.append(pb)
        boot_rho.append(rhob)
        boot_phi.append(pearson_binom_dispersion(kb, nb, pb))

    # Distribution of k_found vs Binomial(n_i, p_pool) mixture across all 2,000 candidates
    max_k = int(max(5, k_all.max()))
    obs_k_counts = np.bincount(k_all, minlength=max_k + 1)
    exp_k_binom_pool = np.zeros(max_k + 1)
    exp_k_binom_rec = np.zeros(max_k + 1)
    for ni, pri in zip(n_all, p_per_cand):
        if ni == 0:
            exp_k_binom_pool[0] += 1.0
            exp_k_binom_rec[0] += 1.0
        else:
            ks = np.arange(max_k)
            pmf_p = binom.pmf(ks, ni, p_pool)
            exp_k_binom_pool[:max_k] += pmf_p
            exp_k_binom_pool[max_k] += max(0.0, 1.0 - pmf_p.sum())
            pmf_r = binom.pmf(ks, ni, pri)
            exp_k_binom_rec[:max_k] += pmf_r
            exp_k_binom_rec[max_k] += max(0.0, 1.0 - pmf_r.sum())

    k_table = pd.DataFrame(dict(
        k=list(range(max_k)) + [f">={max_k}"],
        observed_candidates=obs_k_counts.tolist(),
        expected_binomial_pooled_p=np.round(exp_k_binom_pool, 2).tolist(),
        expected_binomial_recording_p=np.round(exp_k_binom_rec, 2).tolist(),
    ))
    k_table.to_csv(out_dir / "k_distribution.csv", index=False)

    obs_b = np.array([obs_k_counts[0], obs_k_counts[1], obs_k_counts[2], obs_k_counts[3:].sum()], dtype=float)
    exp_pool_b = np.array([exp_k_binom_pool[0], exp_k_binom_pool[1], exp_k_binom_pool[2], exp_k_binom_pool[3:].sum()], dtype=float)
    exp_rec_b = np.array([exp_k_binom_rec[0], exp_k_binom_rec[1], exp_k_binom_rec[2], exp_k_binom_rec[3:].sum()], dtype=float)
    chi2_gof_pool = float(np.sum((obs_b - exp_pool_b) ** 2 / exp_pool_b))
    chi2_gof_rec = float(np.sum((obs_b - exp_rec_b) ** 2 / exp_rec_b))
    p_gof_pool = float(chi2.sf(chi2_gof_pool, df=2))
    p_gof_rec = float(chi2.sf(chi2_gof_rec, df=2))

    # Plot: (left) observed vs Binomial k distribution; (right) per-recording pooled p vs P_CHANCE=0.019
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    xs = np.arange(len(k_table))
    w = 0.28
    axes[0].bar(xs - w, k_table["observed_candidates"], width=w, color="#1f77b4", label="Observed candidates")
    axes[0].bar(xs, k_table["expected_binomial_pooled_p"], width=w, color="#ff7f0e", label=f"Binomial(n, p={p_pool:.4f})")
    axes[0].bar(xs + w, k_table["expected_binomial_recording_p"], width=w, color="#2ca02c", label="Binomial(n, p_recording)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(k_table["k"].tolist())
    axes[0].set_xlabel("Chance hits k per wrong candidate")
    axes[0].set_ylabel("Number of candidates (out of 2,000)")
    axes[0].set_title(f"Chance-Hit Count Distribution (D={phi_pool:.2f}, within-rec D={phi_within:.2f})")
    axes[0].legend(fontsize=8.5)

    recs_sorted = df_recs.sort_values("pooled_p")
    y_pos = np.arange(len(recs_sorted))
    axes[1].barh(y_pos, recs_sorted["pooled_p"] * 100.0, color="#1f77b4", alpha=0.85, label="Recording pooled p (%)")
    axes[1].axvline(P_CHANCE * 100.0, color="#d62728", ls="--", lw=1.8, label=f"P_CHANCE = {P_CHANCE*100:.2f}% (Oyster Bay)")
    axes[1].axvline(p_pool * 100.0, color="#2ca02c", ls=":", lw=1.8, label=f"Pooled 10-case p = {p_pool*100:.2f}%")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(recs_sorted["region"].tolist())
    axes[1].set_xlabel("Chance hit probability P(z > 4 | wrong place) (%)")
    axes[1].set_title("Per-Recording Chance Hit Rate vs. P_CHANCE = 1.9%")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "chance_hits.png", dpi=150)
    plt.close(fig)

    track_breakdown = (
        df_air.groupby("track_type", as_index=False)
        .agg(
            n_distinct_aircraft=("hex", "count"),
            total_wrong_hits=("n_candidates_found", "sum"),
            mean_hits_per_aircraft=("n_candidates_found", "mean"),
            max_hits_single_aircraft=("n_candidates_found", "max"),
        )
        .sort_values("total_wrong_hits", ascending=False)
    )
    track_breakdown.to_csv(out_dir / "track_type_breakdown.csv", index=False)

    summary = dict(
        n_recordings=int(len(df_recs)),
        n_candidates_total=int(len(df_cands)),
        total_flight_tests=int(n_all.sum()),
        total_chance_hits=int(k_all.sum()),
        pooled_p=round(p_pool, 5),
        pooled_p_ci=[round(float(x), 5) for x in np.percentile(boot_p, [2.5, 97.5])],
        p_chance_reference=P_CHANCE,
        recording_p_min=round(float(df_recs["pooled_p"].min()), 5),
        recording_p_median=round(float(df_recs["pooled_p"].median()), 5),
        recording_p_iqr=[round(float(x), 5) for x in np.percentile(df_recs["pooled_p"], [25, 75])],
        recording_p_max=round(float(df_recs["pooled_p"].max()), 5),
        recording_p_sd=round(float(df_recs["pooled_p"].std(ddof=1)), 5),
        pearson_dispersion_pooled=round(phi_pool, 3),
        pearson_dispersion_pooled_ci=[round(float(x), 3) for x in np.percentile(boot_phi, [2.5, 97.5])],
        pearson_dispersion_within_recording=round(phi_within, 3),
        beta_binom_rho_pooled=round(rho_pool, 5),
        beta_binom_rho_ci=[round(float(x), 5) for x in np.percentile(boot_rho, [2.5, 97.5])],
        lr_bb_vs_binom_pooled=round(lr_pool, 2),
        p_lr_pooled=float(0.5 * chi2.sf(lr_pool, 1)) if lr_pool > 0 else 1.0,
        chi2_gof_pooled_p=round(chi2_gof_pool, 2),
        p_gof_pooled_p=round(p_gof_pool, 5),
        chi2_gof_recording_p=round(chi2_gof_rec, 2),
        p_gof_recording_p=round(p_gof_rec, 5),
        track_type_breakdown=track_breakdown.to_dict(orient="records"),
        top_10_repeat_aircraft=df_air.head(10).to_dict(orient="records"),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
