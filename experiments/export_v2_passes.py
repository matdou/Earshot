"""Export a unified, Jules-compatible v2 multi-site pass table (`tables/passes_v2.csv`).

Uses the exact schema expected by `origin/jules/decision` (`experiments/decision_common.py`):
  env, stream, hour, hex, type, cls, slant_m, alt_m, speed_ms, th_s, z, z_w00..z_w23

Includes all unlocked full-hour (3600 s) recordings across 4 setups (zero raw audio, zero private coordinates):
  - NYC Railcam (81zxtE82Eik, Oct 21-22, 2025): 10 full hours
  - Winter Park, FL (Dec 2, 2026): 2 full hours
  - Winter Park, FL (Dec 7, 2026): consecutive 30-min chunks paired into full 60-min hours (fixed -24.0 s offset from ch01)
  - A2O Australia (Jul 15, 2025): 3 Townsville pm hours (fixed device RTC offsets from am hours)

Uses 24 wrong-clock offsets spanning [-900 s, -150 s] and [+150 s, +900 s] so every pass in the middle 30 minutes
(th_s in [900, 2700]) has all 24 wrong clocks strictly inside the 1-hour recording (zero edge truncation).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

OUT_TABLE = Path("tables/passes_v2.csv")
# 24 symmetric off-time shifts from 150 s to 900 s (matching decision_common.py's MID_START_S=900..MID_END_S=2700)
WRONG_OFFSETS = np.concatenate([np.linspace(-900.0, -150.0, 12), np.linspace(150.0, 900.0, 12)])


def _score_hour_worker(task: dict) -> list[dict]:
    from earshot.core.audio import FS, decode_audio
    from earshot.core.doppler import predict_doppler
    from earshot.core.score import time_scan
    from earshot.core.tracks import load_tracks
    from .locate_audio import FAST_CFG, _medsub_spec, classify_type

    env = task["env"]
    stream = task["stream"]
    hour_id = task["hour"]
    w0 = float(task["w0"])
    lat, lon = float(task["lat"]), float(task["lon"])
    mic = np.array(task["mic"], dtype=float)
    adsb_paths = [Path(p) for p in task["adsb_paths"]]

    est_dur = sum(float(seg["duration_s"]) for seg in task["audio_segs"])
    tracks = load_tracks(adsb_paths, lat, lon, w0 - 120.0, w0 + est_dur + 180.0, radius_km=6.0, ground_m=float(task.get("ground_m", 0.0)))
    if not tracks:
        return []

    # Decode either a single 3600 s file slice or place two consecutive 1800 s chunks at exact wall-clock offsets
    if len(task["audio_segs"]) == 1:
        seg = task["audio_segs"][0]
        audio = decode_audio(Path(seg["path"]), offset_s=float(seg["offset_s"]), duration_s=float(seg["duration_s"]), fs=FS)
    else:
        s1, s2 = task["audio_segs"][0], task["audio_segs"][1]
        a1 = decode_audio(Path(s1["path"]), offset_s=float(s1["offset_s"]), duration_s=float(s1["duration_s"]), fs=FS)
        a2 = decode_audio(Path(s2["path"]), offset_s=float(s2["offset_s"]), duration_s=float(s2["duration_s"]), fs=FS)
        if "rel_start_s" in s2:
            i2 = max(0, int(round(float(s2["rel_start_s"]) * FS)))
            total_len = max(len(a1), i2 + len(a2))
            audio = np.zeros(total_len, dtype=a1.dtype)
            audio[: len(a1)] = a1
            audio[i2 : i2 + len(a2)] = a2
        else:
            audio = np.concatenate([a1, a2])
    dur = len(audio) / FS
    if dur < 1800.0:
        return []
    c_passes = []
    for tr in tracks:
        d = np.linalg.norm(tr.xyz - mic[None, :], axis=1)
        k = int(np.argmin(d))
        tc = float(tr.t[k])
        if float(d[k]) <= 5000.0 and (w0 + 20.0) <= tc <= (w0 + dur - 20.0):
            cls = classify_type(tr.aircraft_type)
            dt_tr = np.diff(tr.t)
            dxy = np.linalg.norm(np.diff(tr.xyz[:, :2], axis=0), axis=1)
            gs_ms = float(np.median(dxy / np.maximum(dt_tr, 0.1))) if len(dt_tr) else 60.0
            c_passes.append((cls, tr, float(d[k]), float(tr.xyz[k, 2]), gs_ms, tc - w0))
    if not c_passes:
        return []

    specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in {c[0] for c in c_passes}}
    all_shifts = np.concatenate([[0.0], WRONG_OFFSETS])
    rows: list[dict] = []
    for cls, tr, slant_m, alt_m, gs_ms, th_s in c_passes:
        cfg, spec = FAST_CFG[cls], specs[cls]
        fidx, ratio, _ = predict_doppler(tr, mic, w0, spec.t, window_half_s=cfg["window"])
        if len(fidx) < 10:
            continue
        zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
        if not np.isfinite(zs[0]):
            continue
        row = dict(
            env=env,
            stream=stream,
            hour=hour_id,
            hex=tr.hex,
            type=tr.aircraft_type,
            cls=cls,
            slant_m=round(slant_m, 1),
            alt_m=round(alt_m, 1),
            speed_ms=round(gs_ms, 1),
            th_s=round(th_s, 1),
            z=round(float(zs[0]), 4),
        )
        for j in range(24):
            v = float(zs[j + 1])
            row[f"z_w{j:02d}"] = round(v, 4) if np.isfinite(v) else float("-inf")
        rows.append(row)
    return rows


def main() -> None:
    from earshot.datasets.a2o import ADSB_DIR, AUDIO_DIR, load_sites
    from earshot.datasets.gt import load_gt
    from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID

    t0 = time.perf_counter()
    tasks: list[dict] = []

    # 1. NYC Railcam (10 full hours)
    cdf = pd.read_csv(CLOCKS_CSV)
    for _, cr in cdf[cdf["id"] == STREAM_ID].sort_values("hour").iterrows():
        h = int(cr["hour"])
        tasks.append(dict(
            env="NYC", stream=f"{STREAM_ID}_Oct21", hour=f"nyc_h{h}", w0=float(cr["start_unix"]),
            lat=CAM_LAT, lon=CAM_LON, mic=MIC_XYZ.tolist(),
            adsb_paths=[str(p) for p in ADSB_PATHS],
            audio_segs=[dict(path=str(AUDIO_PATH), offset_s=h * 3600.0, duration_s=3600.0)],
        ))

    # 2. Winter Park Dec 2 (2 full hours)
    wp_dir = Path("data/winterpark")
    gt_wp = load_gt(wp_dir)
    meta_wp = json.loads((wp_dir / "metadata.json").read_text())
    wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
    for idx, iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        tasks.append(dict(
            env="WinterPark", stream="wp_20261202", hour=f"wp_dec2_h{idx}",
            w0=datetime.fromisoformat(iso).timestamp(),
            lat=gt_wp[0], lon=gt_wp[1], mic=[0.0, 0.0, 15.0],
            adsb_paths=[str(wp_adsb)],
            audio_segs=[dict(path=str(wp_dir / meta_wp["clips"][idx]["file"]), offset_s=0.0, duration_s=3600.0)],
        ))

    # 3. Winter Park Dec 7: pair consecutive 30-min chunks (ch02..ch36) into clean 60-min hours (-24.0 s fixed offset from ch01)
    wp7_dir = Path("data/youtube_live/winterpark_eagle_fl")
    conus_dec7 = Path("data/conus/adsb_20261207_conus_low.parquet")
    manifest_p = wp7_dir / "manifest.jsonl"
    if gt_wp is not None and manifest_p.exists() and conus_dec7.exists():
        entries = [json.loads(line) for line in manifest_p.read_text().splitlines() if line.strip()]
        entries = [e for e in entries if e.get("exit_reason") == "chunk_done" and (wp7_dir / e["file"]).exists() and int(e["chunk"]) >= 2]
        by_ch = {int(e["chunk"]): e for e in entries}
        # Pair consecutive chunks (ch, ch+1) whose start times are ~1800 s apart (< 1900 s)
        used = set()
        pair_idx = 0
        for ch in sorted(by_ch):
            if ch in used or (ch + 1) not in by_ch:
                continue
            e1, e2 = by_ch[ch], by_ch[ch + 1]
            t1 = datetime.fromisoformat(e1["utc_start"]).timestamp()
            t2 = datetime.fromisoformat(e2["utc_start"]).timestamp()
            if abs((t2 - t1) - 1800.0) <= 60.0:
                used.update({ch, ch + 1})
                tasks.append(dict(
                    env="WinterPark", stream="wp_20261207", hour=f"wp_dec7_h{pair_idx:02d}_ch{ch:02d}_{ch+1:02d}",
                    w0=t1 - 24.0, lat=gt_wp[0], lon=gt_wp[1], mic=[0.0, 0.0, 15.0],
                    adsb_paths=[str(conus_dec7)],
                    audio_segs=[
                        dict(path=str(wp7_dir / e1["file"]), offset_s=0.0, duration_s=float(e1["duration_s"])),
                        dict(path=str(wp7_dir / e2["file"]), offset_s=0.0, duration_s=float(e2["duration_s"])),
                    ],
                ))
                pair_idx += 1

    # 4. A2O Australia (3 Townsville pm hours, fixed device RTC offsets calibrated from am hours)
    sites = load_sites()
    adsb_a2o = ADSB_DIR / "adsb_20250715_a2o.parquet"
    for sid, dt_dev in [(137, 11.0), (138, 3.0), (140, 7.0)]:
        paths = sorted(AUDIO_DIR.glob(f"site{sid}_20250715_*.opus"))
        if len(paths) < 2:
            continue
        site = next(s for s in sites if s.site_id == sid)
        w0_2 = float(paths[1].stem.split("_")[2]) + dt_dev
        tasks.append(dict(
            env="A2O", stream=f"a2o_townsville_{sid}", hour=f"a2o_{sid}_pm",
            w0=w0_2, lat=site.lat, lon=site.lon, mic=[0.0, 0.0, 2.0],
            adsb_paths=[str(adsb_a2o)],
            audio_segs=[dict(path=str(paths[1]), offset_s=0.0, duration_s=3600.0)],
        ))

    # 5. Batch-2 YouTube Live (Dec 12-14, 2026): pair consecutive 30-min chunks across all 7 retained locked sites
    #    (excluding held-out calibration chunk). Wild-nest / private GPS stays strictly in gitignored out/batch2_pinpoints.json.
    b2_dir = Path("data/youtube_live_b2")
    b2_adsb = sorted(Path("data/batch2_adsb").glob("adsb_*_batch2.parquet"))
    pp_json = Path("out/batch2_pinpoints.json")
    loc_json = Path("out/batch2_localized.json")
    if b2_dir.exists() and b2_adsb:
        t_adsb_min = min(float(pd.read_parquet(p, columns=["t"])["t"].min()) for p in b2_adsb)
        t_adsb_max = max(float(pd.read_parquet(p, columns=["t"])["t"].max()) for p in b2_adsb)
        pp_map = json.loads(pp_json.read_text()) if pp_json.exists() else {}
        loc_map = json.loads(loc_json.read_text()) if loc_json.exists() else {}
        b2_cfg = []
        if gt_wp is not None:
            b2_cfg.append(("winterpark_eagle_fl_b2", "WinterPark", "wp_20261213", gt_wp[0], gt_wp[1], 30.0, 1, -19.5))
        # Landmark GT for two wildlife cams is kept out of Git (out/batch2_landmarks.json, also in the private HF dataset)
        lm_path = Path("out/batch2_landmarks.json")
        lm = json.loads(lm_path.read_text()) if lm_path.exists() else {}
        for folder, strm, elev_m, cal_ch, dt in [("cornell_feederwatch_ny", "cornell_20261213", 335.0, 53, -18.0), ("hellgate_ospreys_mt", "hellgate_20261213", 978.0, 2, -19.75)]:
            if folder in lm:
                b2_cfg.append((folder, "Batch2", strm, lm[folder]["lat"], lm[folder]["lon"], elev_m, cal_ch, dt))
            else:
                print(f"  [skip] {folder}: out/batch2_landmarks.json missing (sync from private HF dataset)")
        for folder, strm, elev_m, cal_ch, default_dt in [
            ("kisatchie_eagle_la", "kisatchie_20261213", 55.0, 1, -17.25),
            ("crittervision_sc", "lowcountry_sc_20261213", 5.0, 10, -15.25),
            ("backwoods_deer_nc", "backwoods_nc_20261213", 340.0, 37, -24.75),
            ("bigbear_eagle_ca", "bigbear_ca_20261213", 2057.0, 3, -19.5),
        ]:
            meta = pp_map.get(folder) or loc_map.get(folder)
            if meta is not None and meta.get("locked", True):
                b2_cfg.append((folder, "Batch2", strm, float(meta["pred_lat"]), float(meta["pred_lon"]), elev_m, cal_ch, -float(meta.get("best_dt_s", -default_dt))))
        for folder, env, strm, slat, slon, elev_m, cal_ch, dt_sess in b2_cfg:
            sdir = b2_dir / folder
            mf = sdir / "manifest.jsonl"
            if not mf.exists():
                continue
            entries = [json.loads(line) for line in mf.read_text().splitlines() if line.strip()]
            entries = [
                e for e in entries
                if e.get("exit_reason") == "chunk_done"
                and (sdir / e["file"]).exists()
                and int(e["chunk"]) != cal_ch
                and abs(float(e.get("duration_s", 0.0)) - 1800.0) <= 60.0
            ]
            by_ch = {int(e["chunk"]): e for e in entries}
            used, pair_idx = set(), 0
            for ch in sorted(by_ch):
                if ch in used or (ch + 1) not in by_ch:
                    continue
                e1, e2 = by_ch[ch], by_ch[ch + 1]
                t1 = datetime.fromisoformat(e1["utc_start"]).timestamp()
                t2 = datetime.fromisoformat(e2["utc_start"]).timestamp()
                if abs((t2 - t1) - 1800.0) <= 15.0 and t1 >= t_adsb_min - 600.0 and (t1 + 3600.0) <= t_adsb_max + 600.0:
                    used.update({ch, ch + 1})
                    tasks.append(dict(
                        env=env, stream=strm, hour=f"{strm}_h{pair_idx:02d}_ch{ch:03d}_{ch+1:03d}",
                        w0=t1 + dt_sess, lat=slat, lon=slon, mic=[0.0, 0.0, 15.0], ground_m=elev_m,
                        adsb_paths=[str(p) for p in b2_adsb],
                        audio_segs=[
                            dict(path=str(sdir / e1["file"]), offset_s=0.0, duration_s=float(e1["duration_s"])),
                            dict(path=str(sdir / e2["file"]), offset_s=0.0, duration_s=float(e2["duration_s"]), rel_start_s=float(t2 - t1)),
                        ],
                    ))
                    pair_idx += 1

    print(f"Exporting v2 passes across {len(tasks)} full 60-min hours (4 workers)...")
    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_score_hour_worker, tasks):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_TABLE, index=False)
    print(f"\nWrote {len(df)} passes across {df['hour'].nunique()} full hours ({df['env'].nunique()} envs) in {time.perf_counter()-t0:.1f} s -> {OUT_TABLE}")
    for env, g in df.groupby("env", sort=False):
        print(f"  {env:<12}: {g['hour'].nunique():2d} hours | {len(g):4d} passes")


if __name__ == "__main__":
    main()
