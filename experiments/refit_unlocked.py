"""Refit the ORCS E4200 Detection Models under a STRICTLY FAIR unlocked clock rule (`lock_clock=False`).

Eliminates per-clip clock-locking look-elsewhere bias:
  - NYC Railcam (10 hours): `lock_clock=False` (uses clocks.csv)
  - Manhattan Street (20 min): `lock_clock=False`
  - Winter Park Dec 2 (2 hours): `lock_clock=False` (calibrated start_utc)
  - Winter Park Dec 7 (25 chunks, ch02..ch26): ONE single session-level offset calibrated on `ch01` ONLY
    (and `ch01` is excluded from model fitting/evaluation so there is ZERO leakage!), then `lock_clock=False`
    on every remaining chunk!
  - A2O Australia (optional check): `lock_clock=False` using device-level offset from hour 1 applied to hour 2
    (Townsville 137/138/140), with hour 1 excluded from evaluation so there is ZERO leakage!

Reports exact unlocked coefficients, sigma_u, ICC, boundary LRT p-value, LORO CV, and unbiased P(zero).
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from earshot.core.audio import FS, decode_audio
from earshot.core.tracks import load_tracks
from earshot.datasets.a2o import ADSB_DIR, AUDIO_DIR, load_sites
from earshot.datasets.gt import load_gt
from earshot.datasets.nyc import MANHATTAN_ADSB, MANHATTAN_AUDIO, MANHATTAN_CLIP
from .bench import OUT_DIR
from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID
from .fit_detection_models import _auc_score, fit_logit, fit_random_intercept_logit
from .report_eval import _score_hour
from .verify_detection_checks import _clip_marg_ll_logit, _clip_marg_ll_re

UNLOCKED_CSV = OUT_DIR / "detection_passes_unlocked.csv"


def build_unlocked_dataset(force: bool = False) -> pd.DataFrame:
    if UNLOCKED_CSV.exists() and not force:
        return pd.read_csv(UNLOCKED_CSV)

    t0 = time.perf_counter()
    rows: list[dict] = []

    def add_clip(p_rows: list[dict], cid: str, rec_group: str, local_hour: float) -> None:
        is_n = int(local_hour >= 22.0 or local_hour < 6.0)
        for r in p_rows:
            r["clip_id"] = cid
            r["rec_group"] = rec_group
            r["local_hour"] = local_hour
            r["is_night"] = is_n
            rows.append(r)

    # 1. NYC Railcam (10 hours, lock_clock=False)
    print("1. Scoring NYC Railcam (10 hours, lock_clock=False)...")
    cdf = pd.read_csv(CLOCKS_CSV)
    sub = cdf[cdf["id"] == STREAM_ID].sort_values("hour")
    nyc_tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, float(sub["start_unix"].min()) - 120.0, float(sub["start_unix"].max()) + 3720.0, radius_km=6.0)
    for _, cr in sub.iterrows():
        h, w0 = int(cr["hour"]), float(cr["start_unix"])
        audio = decode_audio(AUDIO_PATH, offset_s=h * 3600.0, duration_s=3600.0, fs=FS)
        if len(audio) < 60 * FS:
            continue
        p_rows, _ = _score_hour("NYC", f"nyc_h{h}", audio, w0, nyc_tracks, MIC_XYZ, lock_clock=False)
        lh = ((w0 % 86400.0) / 3600.0 - 4.0) % 24.0
        add_clip(p_rows, f"nyc_h{h}", "NYC_Oct21", lh)

    # 2. Manhattan Street (20 min, lock_clock=False)
    if MANHATTAN_AUDIO.exists() and MANHATTAN_ADSB.exists():
        print("2. Scoring Manhattan Street (20 min, lock_clock=False)...")
        w0_m = datetime.fromisoformat("2026-11-07T14:12:04+00:00").timestamp()
        audio_m = decode_audio(MANHATTAN_AUDIO, offset_s=0.0, duration_s=1500.0, fs=FS)
        m_tracks = load_tracks([MANHATTAN_ADSB], MANHATTAN_CLIP.lat, MANHATTAN_CLIP.lon, w0_m - 120.0, w0_m + len(audio_m) / FS + 120.0, radius_km=6.0)
        p_rows, _ = _score_hour("Manhattan", "manhattan_street", audio_m, w0_m, m_tracks, MANHATTAN_CLIP.mic_xyz, lock_clock=False)
        add_clip(p_rows, "manhattan_street", "Manhattan_Nov7", 9.2)

    # 3. Winter Park Dec 2 (2 hours, lock_clock=False)
    wp_dir = Path("data/winterpark")
    gt = load_gt(wp_dir)
    if gt is not None and (wp_dir / "metadata.json").exists():
        print("3. Scoring Winter Park Dec 2 (2 hours, lock_clock=False)...")
        meta = json.loads((wp_dir / "metadata.json").read_text())
        wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
        mic_wp = np.array([0.0, 0.0, 15.0])
        for idx, true_iso, lh in [(0, "2026-12-02T18:34:11+00:00", 13.6), (1, "2026-12-02T20:05:11+00:00", 15.1)]:
            w0 = datetime.fromisoformat(true_iso).timestamp()
            audio = decode_audio(wp_dir / meta["clips"][idx]["file"], offset_s=0.0, duration_s=3600.0, fs=FS)
            tracks = load_tracks([wp_adsb], gt[0], gt[1], w0 - 120.0, w0 + 3720.0, radius_km=6.0)
            p_rows, _ = _score_hour("WinterPark", f"wp_dec2_c{idx+1}", audio, w0, tracks, mic_wp, lock_clock=False)
            add_clip(p_rows, f"wp_dec2_c{idx+1}", "WP_Dec2", lh)

    # 4. Winter Park Dec 7: calibrate ONE session offset on ch01, then score ch02..ch26 with lock_clock=False!
    wp7_dir = Path("data/youtube_live/winterpark_eagle_fl")
    conus_dec7 = Path("data/conus/adsb_20261207_conus_low.parquet")
    manifest_p = wp7_dir / "manifest.jsonl"
    if gt is not None and manifest_p.exists() and conus_dec7.exists():
        print("4. Scoring Winter Park Dec 7 (1 session offset from ch01 -> lock_clock=False on ch02..ch26)...")
        entries = [json.loads(line) for line in manifest_p.read_text().splitlines() if line.strip()]
        entries = [e for e in entries if e.get("exit_reason") == "chunk_done" and (wp7_dir / e["file"]).exists()]
        t_min = min(datetime.fromisoformat(e["utc_start"]).timestamp() for e in entries) - 120.0
        t_max = max(datetime.fromisoformat(e["utc_start"]).timestamp() + float(e["duration_s"]) for e in entries) + 120.0
        wp7_tracks = load_tracks([conus_dec7], gt[0], gt[1], t_min, t_max, radius_km=6.0)
        mic_wp = np.array([0.0, 0.0, 15.0])

        # Calibrate single session offset on ch01 ONLY (excluded from evaluation!)
        e0 = entries[0]
        w0_cal = datetime.fromisoformat(e0["utc_start"]).timestamp() - 22.0
        audio0 = decode_audio(wp7_dir / e0["file"], offset_s=0.0, duration_s=float(e0["duration_s"]), fs=FS)
        _, sum0 = _score_hour("WinterPark", "wp_dec7_ch01_CAL", audio0, w0_cal, wp7_tracks, mic_wp, lock_clock=True)
        dt_session = -22.0 + float(sum0["dt_lock"])
        print(f"   Calibrated fixed WP Dec 7 session offset on ch01: {dt_session:+.1f} s (ch01 excluded from eval)")

        for e in entries[1:]:
            w0 = datetime.fromisoformat(e["utc_start"]).timestamp() + dt_session
            dur = float(e["duration_s"])
            audio = decode_audio(wp7_dir / e["file"], offset_s=0.0, duration_s=dur, fs=FS)
            if len(audio) < 60 * FS:
                continue
            cid = f"wp_dec7_ch{int(e['chunk']):02d}"
            p_rows, _ = _score_hour("WinterPark", cid, audio, w0, wp7_tracks, mic_wp, lock_clock=False)
            lh = ((w0 % 86400.0) / 3600.0 - 5.0) % 24.0
            add_clip(p_rows, cid, "WP_Dec7", lh)

    # 5. A2O Australia: calibrate device offset on Hour 1 (am) -> score Hour 2 (pm) with lock_clock=False!
    print("5. Scoring A2O Australia (Hour 1 calibrates device RTC offset -> Hour 2 scored lock_clock=False)...")
    sites = load_sites()
    adsb_a2o = ADSB_DIR / "adsb_20250715_a2o.parquet"
    mic0 = np.array([0.0, 0.0, 2.0])
    by_sid: dict[int, list[Path]] = {}
    for opus in sorted(AUDIO_DIR.glob("site*_20250715_*.opus")):
        sid = int(opus.stem.split("_")[0].replace("site", ""))
        by_sid.setdefault(sid, []).append(opus)
    for sid, paths in sorted(by_sid.items()):
        if len(paths) < 2:
            continue  # need 2 hours to calibrate on hour 1 and evaluate unlocked on hour 2
        site = next(s for s in sites if s.site_id == sid)
        reg = site.region.split()[0]
        # Hour 1: calibrate device RTC offset (excluded from evaluation!)
        w0_1 = float(paths[0].stem.split("_")[2])
        tr1 = load_tracks([adsb_a2o], site.lat, site.lon, w0_1 - 120.0, w0_1 + 3720.0, radius_km=6.0)
        au1 = decode_audio(paths[0], offset_s=0.0, duration_s=3600.0, fs=FS)
        _, s1 = _score_hour("A2O", f"a2o_{sid}_CAL", au1, w0_1, tr1, mic0, lock_clock=True)
        dt_dev = float(s1["dt_lock"])
        print(f"   Calibrated A2O site {sid} RTC offset on hour 1: {dt_dev:+.1f} s (hour 1 excluded from eval)")
        # Hour 2: strictly unlocked!
        w0_2 = float(paths[1].stem.split("_")[2]) + dt_dev
        tr2 = load_tracks([adsb_a2o], site.lat, site.lon, w0_2 - 120.0, w0_2 + 3720.0, radius_km=6.0)
        au2 = decode_audio(paths[1], offset_s=0.0, duration_s=3600.0, fs=FS)
        cid = f"a2o_{reg.lower()}_{sid}_pm"
        p_rows, _ = _score_hour("A2O", cid, au2, w0_2, tr2, mic0, lock_clock=False)
        lh = ((w0_2 % 86400.0) / 3600.0 + 10.0) % 24.0
        add_clip(p_rows, cid, f"A2O_{reg}_{sid}", lh)

    # 6. Batch-2 YouTube Live (Dec 12-14, 2026): all 7 locked, steady-clock, >=5-pass retained sites.
    #    Coordinates for wild-nest / private sites stay strictly in local gitignored out/batch2_pinpoints.json (never written to CSV/Git).
    b2_dir = Path("data/youtube_live_b2")
    b2_adsb = sorted(Path("data/batch2_adsb").glob("adsb_*_batch2.parquet"))
    pp_json = OUT_DIR / "batch2_pinpoints.json"
    loc_json = OUT_DIR / "batch2_localized.json"
    if b2_dir.exists() and b2_adsb:
        t_adsb_min = min(float(pd.read_parquet(p, columns=["t"])["t"].min()) for p in b2_adsb)
        t_adsb_max = max(float(pd.read_parquet(p, columns=["t"])["t"].max()) for p in b2_adsb)
        pp_map = json.loads(pp_json.read_text()) if pp_json.exists() else {}
        loc_map = json.loads(loc_json.read_text()) if loc_json.exists() else {}
        b2_specs: list[tuple[str, str, str, float, float, float, int, float, float]] = []
        # (folder, env, rec_group, lat, lon, elev_m, cal_chunk, init_lag_s, tz_offset_h)
        if gt is not None:
            b2_specs.append(("winterpark_eagle_fl_b2", "WinterPark", "WP_Dec13", gt[0], gt[1], 30.0, 1, 18.0, -5.0))
        # Landmark GT for two wildlife cams is kept out of Git (out/batch2_landmarks.json, also in the private HF dataset)
        lm_path = Path("out/batch2_landmarks.json")
        lm = json.loads(lm_path.read_text()) if lm_path.exists() else {}
        for folder, strm, elev_m, cal_ch, dt1, dt2 in [("cornell_feederwatch_ny", "Cornell_Dec13", 335.0, 53, 18.0, -5.0), ("hellgate_ospreys_mt", "Hellgate_Dec13", 978.0, 2, 20.0, -7.0)]:
            if folder in lm:
                b2_specs.append((folder, "Batch2", strm, lm[folder]["lat"], lm[folder]["lon"], elev_m, cal_ch, dt1, dt2))
            else:
                print(f"  [skip] {folder}: out/batch2_landmarks.json missing (sync from private HF dataset)")
        for folder, rg, elev_m, cal_ch, default_lag, tz_h in [
            ("kisatchie_eagle_la", "Kisatchie_Dec13", 55.0, 1, 17.0, -6.0),
            ("crittervision_sc", "LowcountrySC_Dec13", 5.0, 10, 15.0, -5.0),
            ("backwoods_deer_nc", "BackwoodsNC_Dec13", 340.0, 37, 25.0, -5.0),
            ("bigbear_eagle_ca", "BigBearCA_Dec13", 2057.0, 3, 20.0, -8.0),
        ]:
            meta = pp_map.get(folder) or loc_map.get(folder)
            if meta is not None and meta.get("locked", True):
                b2_specs.append((folder, "Batch2", rg, float(meta["pred_lat"]), float(meta["pred_lon"]), elev_m, cal_ch, float(meta.get("best_dt_s", default_lag)), tz_h))

        print("6. Scoring Batch-2 steady-clock sites (1 held-out calibration chunk -> lock_clock=False on remaining)...")
        mic_b2 = np.array([0.0, 0.0, 15.0])
        for folder, env, rg, slat, slon, elev_m, cal_ch, init_lag, tz_h in b2_specs:
            sdir = b2_dir / folder
            mf = sdir / "manifest.jsonl"
            if not mf.exists():
                continue
            entries = [json.loads(line) for line in mf.read_text().splitlines() if line.strip()]
            entries = [
                e for e in entries
                if e.get("exit_reason") == "chunk_done"
                and (sdir / e["file"]).exists()
                and float(e.get("duration_s", 0.0)) >= 1200.0
            ]
            entries = [
                e for e in entries
                if datetime.fromisoformat(e["utc_start"]).timestamp() + float(e["duration_s"]) > t_adsb_min + 120.0
                and datetime.fromisoformat(e["utc_start"]).timestamp() < t_adsb_max - 120.0
            ]
            cal_e = next((e for e in entries if int(e["chunk"]) == cal_ch), None)
            if cal_e is None:
                continue
            t_min = min(datetime.fromisoformat(e["utc_start"]).timestamp() for e in entries) - 180.0
            t_max = max(datetime.fromisoformat(e["utc_start"]).timestamp() + float(e["duration_s"]) for e in entries) + 180.0
            s_tracks = load_tracks(b2_adsb, slat, slon, t_min, t_max, radius_km=6.0, ground_m=elev_m)
            # Calibrate single fixed session offset on cal_ch ONLY (excluded from evaluation!)
            w0_cal = datetime.fromisoformat(cal_e["utc_start"]).timestamp() - init_lag
            au_cal = decode_audio(sdir / cal_e["file"], offset_s=0.0, duration_s=float(cal_e["duration_s"]), fs=FS)
            _, s_cal = _score_hour(env, f"{rg}_ch{cal_ch:03d}_CAL", au_cal, w0_cal, s_tracks, mic_b2, lock_clock=True)
            if not s_cal:
                continue
            dt_sess = -init_lag + float(s_cal["dt_lock"])
            print(f"   {rg}: calibrated fixed offset on ch{cal_ch:03d} = {dt_sess:+.1f} s (ch{cal_ch:03d} excluded from eval)")
            for e in entries:
                ch_i = int(e["chunk"])
                if ch_i == cal_ch:
                    continue
                w0 = datetime.fromisoformat(e["utc_start"]).timestamp() + dt_sess
                dur = float(e["duration_s"])
                # Skip decoding chunks with zero overlapping tracks to keep export fast
                if not any(tr.t[-1] >= w0 - 60.0 and tr.t[0] <= w0 + dur + 60.0 for tr in s_tracks):
                    continue
                au = decode_audio(sdir / e["file"], offset_s=0.0, duration_s=dur, fs=FS)
                if len(au) < 60 * FS:
                    continue
                cid = f"{rg.lower()}_ch{ch_i:03d}"
                p_rows, _ = _score_hour(env, cid, au, w0, s_tracks, mic_b2, lock_clock=False)
                lh = ((w0 % 86400.0) / 3600.0 + tz_h) % 24.0
                add_clip(p_rows, cid, rg, lh)

    df = pd.DataFrame(rows)
    df["slant_km"] = df["slant_m"] / 1000.0
    df["log_dist"] = np.log(np.maximum(df["slant_km"].to_numpy(dtype=float), 0.05))
    df["heard"] = df["heard"].astype(int)
    UNLOCKED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(UNLOCKED_CSV, index=False)
    print(f"\nBuilt 100% UNLOCKED dataset ({len(df)} passes across {df['clip_id'].nunique()} clips) in {time.perf_counter()-t0:.1f} s -> {UNLOCKED_CSV}")
    return df


def main() -> None:
    import sys
    t0 = time.perf_counter()
    df = build_unlocked_dataset(force=("--force" in sys.argv))
    y = df["heard"].to_numpy(dtype=float)
    ld = df["log_dist"].to_numpy(dtype=float)
    is_rotor = (df["cls"] == "rotor").to_numpy(dtype=float)
    is_jet = (df["cls"] == "jet").to_numpy(dtype=float)
    is_night = df["is_night"].to_numpy(dtype=float)
    ones = np.ones(len(df), dtype=float)
    clips, clip_idx = np.unique(df["clip_id"].to_numpy(), return_inverse=True)

    print(f"\n=== 100% UNLOCKED DATASET SUMMARY (N = {len(df)} passes, {len(clips)} clips) ===")
    for env, g in df.groupby("env", sort=False):
        n_c = g["clip_id"].nunique()
        n_z = sum(cg["heard"].sum() == 0 for _, cg in g.groupby("clip_id"))
        print(f"  {env:<12} | clips={n_c:2d} (zero-det={n_z:2d}) | passes={len(g):3d} | heard={g['heard'].sum():3d} ({100*g['heard'].mean():4.1f}%)")

    # Fit hierarchy
    X0 = ones[:, None]
    X1 = np.column_stack([ones, ld, is_rotor, is_jet])
    X2 = np.column_stack([ones, ld, is_rotor, is_jet, is_night])
    m0 = fit_logit(X0, y)
    m1 = fit_logit(X1, y)
    m1_re = fit_random_intercept_logit(X1, y, clip_idx, n_quad=21)
    m2 = fit_logit(X2, y)
    m2_re = fit_random_intercept_logit(X2, y, clip_idx, n_quad=21)

    lrt1 = max(0.0, 2.0 * (m1_re["ll"] - m1["ll"]))
    p1 = 0.5 * float(chi2.sf(lrt1, df=1)) if lrt1 > 1e-9 else 1.0
    lrt2 = max(0.0, 2.0 * (m2_re["ll"] - m2["ll"]))
    p2 = 0.5 * float(chi2.sf(lrt2, df=1)) if lrt2 > 1e-9 else 1.0

    print("\n=== IN-SAMPLE MODEL FITS (100% UNLOCKED) ===")
    print(f"  0. Null                  : LL={m0['ll']:.2f} | AIC={m0['aic']:.2f} | BIC={m0['bic']:.2f}")
    print(f"  1. Logit (dist+type)     : LL={m1['ll']:.2f} | AIC={m1['aic']:.2f} | BIC={m1['bic']:.2f} | AUC={_auc_score(y, m1['p_hat']):.3f}")
    for nm, b, se in zip(["intercept", "log(dist)", "is_rotor", "is_jet"], m1["beta"], m1["se"]):
        print(f"       {nm:<12}: {b:+7.3f} (SE={se:.3f}, z={b/se:+5.2f})")
    mean_n = len(df) / len(clips)
    deff1 = 1.0 + (mean_n - 1.0) * m1_re["icc"]
    print(f"  2. RE (dist+type)        : LL={m1_re['ll']:.2f} | AIC={m1_re['aic']:.2f} | BIC={m1_re['bic']:.2f} | AUC={_auc_score(y, m1_re['p_hat']):.3f}")
    print(f"       sigma_u = {m1_re['sigma_u']:.3f} | ICC = {100*m1_re['icc']:.1f}% | DEFF(m={mean_n:.1f}) = {deff1:.2f} | LRT = {lrt1:.2f} (boundary p = {p1:.4g})")
    for nm, b in zip(["intercept", "log(dist)", "is_rotor", "is_jet"], m1_re["beta"]):
        print(f"       {nm:<12}: {b:+7.3f}")
    print(f"  3. RE (dist+type+night)  : LL={m2_re['ll']:.2f} | AIC={m2_re['aic']:.2f} | BIC={m2_re['bic']:.2f} | sigma_u={m2_re['sigma_u']:.3f} | ICC={100*m2_re['icc']:.1f}% | LRT={lrt2:.2f} (p={p2:.4g}) | beta_night={m2_re['beta'][4]:+.3f}")

    # Leave-One-Recording-Out CV + unbiased P(zero detections)!
    rec_groups = sorted(df["rec_group"].unique())
    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)

    print(f"\n=== LEAVE-ONE-RECORDING-OUT CV ({len(rec_groups)} folds, 100% UNLOCKED) ===")
    for tag, use_night in [("dist + type", False), ("dist + type + is_night", True)]:
        oof_l, oof_r = np.zeros(len(df)), np.zeros(len(df))
        ll_l, ll_r = 0.0, 0.0
        clip_rows = []
        for rg in rec_groups:
            te_m = df["rec_group"].to_numpy() == rg
            tr_m = ~te_m
            cols_tr = [ones[tr_m], ld[tr_m], is_rotor[tr_m], is_jet[tr_m]] + ([is_night[tr_m]] if use_night else [])
            cols_te = [ones[te_m], ld[te_m], is_rotor[te_m], is_jet[te_m]] + ([is_night[te_m]] if use_night else [])
            X_tr, X_te = np.column_stack(cols_tr), np.column_stack(cols_te)
            _, c_tr = np.unique(df["clip_id"].to_numpy()[tr_m], return_inverse=True)
            c_names, c_te = np.unique(df["clip_id"].to_numpy()[te_m], return_inverse=True)
            ml = fit_logit(X_tr, y[tr_m])
            mr = fit_random_intercept_logit(X_tr, y[tr_m], c_tr, n_quad=21)
            pl = expit(np.clip(X_te @ ml["beta"], -30.0, 30.0))
            pr = np.sum(w_n[None, :] * expit(np.clip((X_te @ mr["beta"])[:, None] + mr["sigma_u"] * z_n[None, :], -30.0, 30.0)), axis=1)
            oof_l[te_m], oof_r[te_m] = pl, pr
            ll_l += _clip_marg_ll_logit(X_te, y[te_m], ml["beta"])
            r_ll, pz_r = _clip_marg_ll_re(X_te, y[te_m], c_te, mr)
            ll_r += r_ll
            for j, cn in enumerate(c_names):
                cm = c_te == j
                k_obs = int(y[te_m][cm].sum())
                clip_rows.append(dict(clip=cn, n=int(cm.sum()), k=k_obs, zero=int(k_obs == 0), p0_ind=float(np.prod(1.0 - pl[cm])), p0_re=float(pz_r[j])))
        crdf = pd.DataFrame(clip_rows)
        sp = crdf[crdf["n"] <= 5]
        print(f"  [{tag:<22}] Logit: OOF Clip-LL={ll_l:7.2f} | AUC={_auc_score(y, oof_l):.3f} | Brier={np.mean((y-oof_l)**2):.3f}")
        print(f"  [{tag:<22}] RE   : OOF Clip-LL={ll_r:7.2f} | AUC={_auc_score(y, oof_r):.3f} | Brier={np.mean((y-oof_r)**2):.3f}")
        if not use_night:
            print(f"    P(zero) all {len(crdf):2d} clips  : obs={100*crdf['zero'].mean():5.1f}% ({int(crdf['zero'].sum())}/{len(crdf)}) | Indep={100*crdf['p0_ind'].mean():5.1f}% | RE={100*crdf['p0_re'].mean():5.1f}%")
            print(f"    P(zero) sparse n<=5 ({len(sp):2d}): obs={100*sp['zero'].mean():5.1f}% ({int(sp['zero'].sum())}/{len(sp)}) | Indep={100*sp['p0_ind'].mean():5.1f}% | RE={100*sp['p0_re'].mean():5.1f}%")

    print(f"\nTotal runtime: {time.perf_counter()-t0:.1f} s")


if __name__ == "__main__":
    main()
