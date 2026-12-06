"""Component ablation study on the rigid-comb 1-hour localization test (Hour 0, 81zxtE82Eik).

Tests what makes the comb spike (SNR at true mic) and spatial selectivity (0 m vs 1 km East)
go up or down when removing or changing one component at a time.

Usage:
  uv run python -m experiments.ablate_comb [--hour 0]
"""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earshot.core.audio import FS, Spectrogram, decode_audio, make_spectrogram
from .bench import OUT_DIR, log_timing
from .dataset import AUDIO_PATH, CLOCKS_CSV, MIC_XYZ, STREAM_ID, build_or_load_bench
from earshot.core.doppler import predict_doppler
from .scan_hour import BEST_CFG
from earshot.core.score import time_scan


def _get_spec(cache: dict, audio: np.ndarray, nperseg: int, hop: int, nfft: int, medsub: bool) -> Spectrogram:
    key = (nperseg, hop, nfft, medsub)
    if key not in cache:
        s = make_spectrogram(audio, fs=FS, nperseg=nperseg, hop=hop, nfft=nfft)
        if medsub:
            lp = np.ascontiguousarray(s.logpow - np.median(s.logpow, axis=0, keepdims=True), dtype=np.float32)
            s = Spectrogram(s.t, s.f, lp)
        cache[key] = s
    return cache[key]


def run_ablation(
    label: str,
    teeth,
    audio: np.ndarray,
    spec_cache: dict,
    hour_start_utc: float,
    shifts_s: np.ndarray,
    cfg_by_cls: dict[str, dict],
    medsub: bool = True,
    flat_doppler: bool = False,
    cls_filter: set[str] | None = None,
) -> dict:
    off_mask = np.abs(shifts_s) > 15.0
    sub_teeth = [c for c in teeth if cls_filter is None or c.cls in cls_filter]

    t0 = time.perf_counter()
    res_pos = {}
    for pos_name, dxyz in [("0m", np.zeros(3)), ("1kmE", np.array([1000.0, 0.0, 0.0]))]:
        mic = MIC_XYZ + dxyz
        z_list = []
        for c in sub_teeth:
            cfg = cfg_by_cls.get(c.cls, cfg_by_cls["rotor"])
            spec = _get_spec(spec_cache, audio, cfg["nperseg"], cfg["hop"], cfg["nfft"], medsub)
            fidx, ratio, _ = predict_doppler(c.track, mic, hour_start_utc, spec.t, window_half_s=cfg["window"])
            if len(fidx) < 10:
                continue
            r_use = np.ones_like(ratio) if flat_doppler else ratio
            zs, _ = time_scan(spec, fidx, r_use, shifts_s, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
            z_list.append(zs - float(np.nanmedian(zs)))
        Z = np.sum(z_list, axis=0)
        k = int(np.argmax(Z))
        bg_m, bg_s = float(np.mean(Z[off_mask])), float(np.std(Z[off_mask]))
        res_pos[pos_name] = dict(
            z_max=float(Z[k]), best_dt=float(shifts_s[k]),
            snr=(float(Z[k]) - bg_m) / max(bg_s, 1e-9), bg_max=float(np.max(Z[off_mask])),
        )
    wall = time.perf_counter() - t0
    r0, r1 = res_pos["0m"], res_pos["1kmE"]
    ratio_1km = r0["z_max"] / max(r1["z_max"], 1.0)
    print(f"  {label:28s} | 0m: Z={r0['z_max']:5.1f} ({r0['snr']:4.1f}σ, dt={r0['best_dt']:+4.0f}s) "
          f"| 1kmE: Z={r1['z_max']:5.1f} ({r1['snr']:4.1f}σ) | drop={ratio_1km:.2f}x | {wall:.1f}s")
    return dict(label=label, r0=r0, r1=r1, ratio_1km=ratio_1km, wall_s=wall, n_teeth=len(sub_teeth))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hour", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clocks = pd.read_csv(CLOCKS_CSV).set_index(["id", "hour"])
    hour_start_utc = float(clocks.loc[(STREAM_ID, args.hour), "start_unix"])

    t_all0 = time.perf_counter()
    audio = decode_audio(AUDIO_PATH, offset_s=args.hour * 3600.0, duration_s=3600.0, fs=FS)
    spec_cache: dict = {}

    # Select middle-30-min teeth using Full v2
    all_clips = build_or_load_bench(n_per_class=None)
    teeth = []
    for c in all_clips:
        if c.hour != args.hour:
            continue
        cfg = BEST_CFG.get(c.cls, BEST_CFG["rotor"])
        spec = _get_spec(spec_cache, audio, cfg["nperseg"], cfg["hop"], cfg["nfft"], True)
        fidx, _, slant = predict_doppler(c.track, MIC_XYZ, hour_start_utc, spec.t, window_half_s=cfg["window"])
        if len(fidx) >= 10 and 900.0 <= float(spec.t[fidx[int(np.argmin(slant))]]) <= 2700.0:
            teeth.append(c)

    shifts_s = np.arange(-180.0, 180.01, 1.0)
    print(f"=== RIGID-COMB ABLATION (Hour {args.hour}, {len(teeth)} teeth, {len(shifts_s)} shifts, 0m vs 1kmE) ===")

    unified = {k: dict(nperseg=2048, hop=1024, nfft=2048, window=25.0, n_harm=4, f_lo=60.0, f_hi=800.0) for k in BEST_CFG}
    one_harm = {k: {**v, "n_harm": 1} for k, v in BEST_CFG.items()}
    coarser_hop = {
        "prop":  {**BEST_CFG["prop"],  "hop": 2048, "nfft": 4096},
        "rotor": {**BEST_CFG["rotor"], "hop": 2048, "nfft": 4096},
        "jet":   {**BEST_CFG["jet"],   "hop": 256,  "nfft": 512},
    }

    rows = [
        run_ablation("1. Full v2 (best)",         teeth, audio, spec_cache, hour_start_utc, shifts_s, BEST_CFG, medsub=True),
        run_ablation("2. No median subtraction",   teeth, audio, spec_cache, hour_start_utc, shifts_s, BEST_CFG, medsub=False),
        run_ablation("3. Unified bins (2048/4h)",  teeth, audio, spec_cache, hour_start_utc, shifts_s, unified,  medsub=True),
        run_ablation("4. Only 1 harmonic (all)",   teeth, audio, spec_cache, hour_start_utc, shifts_s, one_harm, medsub=True),
        run_ablation("5. No Doppler (flat f=f0)",  teeth, audio, spec_cache, hour_start_utc, shifts_s, BEST_CFG, medsub=True, flat_doppler=True),
        run_ablation("6. Coarser hop (50% ovlp)",  teeth, audio, spec_cache, hour_start_utc, shifts_s, coarser_hop, medsub=True),
        run_ablation("7. Rotors only (5 teeth)",   teeth, audio, spec_cache, hour_start_utc, shifts_s, BEST_CFG, medsub=True, cls_filter={"rotor"}),
        run_ablation("8. Jets only (10 teeth)",    teeth, audio, spec_cache, hour_start_utc, shifts_s, BEST_CFG, medsub=True, cls_filter={"jet"}),
    ]

    total_wall = time.perf_counter() - t_all0
    print(f"\nTotal ablation runtime: {total_wall:.1f} s for {len(rows)} ablations × 2 positions.")

    # Plot horizontal bar chart: (Left) True-mic Comb SNR (σ), (Right) Spatial selectivity (0m vs 1km East)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160, sharey=True)
    y = np.arange(len(rows))[::-1]
    labels = [r["label"] for r in rows]
    snrs_0 = [r["r0"]["snr"] for r in rows]
    snrs_1 = [r["r1"]["snr"] for r in rows]
    cols = ["#1f77b4" if i == 0 else ("#2ca02c" if s >= snrs_0[0] else "#d62728" if s < snrs_0[0] * 0.7 else "#ff7f0e")
            for i, s in enumerate(snrs_0)]

    b1 = ax1.barh(y, snrs_0, height=0.62, color=cols, edgecolor="#222", lw=0.6)
    ax1.axvline(snrs_0[0], color="#1f77b4", ls="--", lw=1.2, alpha=0.8, label=f"Full v2 ({snrs_0[0]:.1f}σ)")
    for bar, r in zip(b1, rows):
        ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{r['r0']['snr']:.1f}σ (dt={r['r0']['best_dt']:+.0f}s)", va="center", fontsize=8.4, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.set_xlim(0, max(snrs_0) * 1.32)
    ax1.set_xlabel("Comb Peak SNR at True Mic 0 m (σ)")
    ax1.set_title("A. What Makes the Comb Spike Go Up or Down?", fontweight="bold")
    ax1.grid(axis="x", ls=":", alpha=0.6)

    h = 0.34
    ax2.barh(y + h / 2, [r["r0"]["z_max"] for r in rows], height=h, color="#1f77b4", edgecolor="#222", lw=0.5, label="0 m (True mic)")
    ax2.barh(y - h / 2, [r["r1"]["z_max"] for r in rows], height=h, color="#8c9ba5", edgecolor="#222", lw=0.5, label="1 km East")
    for yi, r in zip(y, rows):
        ax2.text(max(r["r0"]["z_max"], r["r1"]["z_max"]) + 2.0, yi, f"{r['ratio_1km']:.2f}× drop",
                 va="center", fontsize=8.3, fontweight="bold", color="#222")
    ax2.set_xlim(0, max(r["r0"]["z_max"] for r in rows) * 1.25)
    ax2.set_xlabel("Peak Comb Score Z_max")
    ax2.set_title("B. Spatial Contrast: 0 m vs 1 km East", fontweight="bold")
    ax2.grid(axis="x", ls=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(f"Rigid-Comb Component Ablation — 81zxtE82Eik Hour {args.hour} ({len(teeth)} teeth)",
                 fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = OUT_DIR / f"ablation_comb_hour{args.hour}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
