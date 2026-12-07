"""Benchmark Action 1 (earshot.search.detect) blindly on Winter Park Clip 1 (95 min)."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from earshot.core.audio import FS, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.tracks import load_tracks
from earshot.datasets.gt import load_gt
from earshot.search.detect import C_SOUND, detect_flybys
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

WP_DIR = Path("data/winterpark")
META_PATH = WP_DIR / "metadata.json"
ADSB_PATH = WP_DIR / "adsb" / "adsb_20261202_winterpark.parquet"

# Optional post-hoc ground truth loaded from gitignored data/winterpark/gt.json
_GT = load_gt(WP_DIR)
GT_LAT, GT_LON = _GT if _GT is not None else (float("nan"), float("nan"))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text())
    clip = meta["clips"][0]
    w0 = datetime.fromisoformat("2026-12-02T18:34:11+00:00").timestamp()
    dur = float(clip["duration_s"])

    t0 = time.perf_counter()
    audio = decode_audio(WP_DIR / clip["file"], 0.0, dur, fs=FS)
    spec = _medsub_spec(audio, FAST_CFG["prop"])
    t_spec = time.perf_counter() - t0

    t1 = time.perf_counter()
    events = detect_flybys(spec, f_lo=50.0, f_hi=260.0, n_harm=4)
    t_det = time.perf_counter() - t1
    print(f"Spectrogram prep: {t_spec:.1f} s | Blind Doppler detection ({dur/60:.1f} min): {t_det:.1f} s -> {len(events)} events")

    # Post-hoc evaluation against true ADS-B passes near Winter Park
    tracks = load_tracks([ADSB_PATH], GT_LAT, GT_LON, w0 - 60.0, w0 + dur + 60.0, radius_km=5.0)
    mic = np.array([0.0, 0.0, 15.0])
    true_passes = []
    for tr in tracks:
        sm, _, tc = tr.cpa(mic)
        t_arr = (tc + sm / C_SOUND) - w0
        if not (25.0 <= t_arr <= dur - 25.0) or sm > 4000.0:
            continue
        # Instantaneous speed near CPA
        i_min = int(np.clip(np.searchsorted(tr.t, tc), 0, len(tr.t) - 1))
        i0 = max(0, i_min - 2)
        i1 = min(len(tr.t) - 1, i_min + 2)
        dt_t = max(float(tr.t[i1] - tr.t[i0]), 1e-3)
        v_true = float(np.linalg.norm(tr.xyz[i1] - tr.xyz[i0]) / dt_t)
        cls = classify_type(tr.aircraft_type or "")
        true_passes.append({
            "t_arr": t_arr,
            "slant": sm,
            "v": v_true,
            "type": tr.aircraft_type or "?",
            "cls": cls,
            "tr": tr,
        })

    print(f"\nTrue ADS-B passes (<4 km): {len(true_passes)} total ({sum(p['slant'] < 2000 for p in true_passes)} <2 km)\n")
    print(f"{'#':>2} {'t_cpa':>7} {'margin':>6} {'z_dn':>5} {'f0':>5} {'v_est':>5} {'d_est':>6} | {'match?':>6} {'dt':>6} {'v_tru':>5} {'d_tru':>6} {'type':>5} {'cls'}")
    print("-" * 92)

    n_matched = 0
    dt_errs, v_errs, d_errs = [], [], []
    matched_idx = set()
    rows_for_plot = []
    for i, ev in enumerate(events, 1):
        best_p, best_pi, best_dt = None, -1, 999.0
        for pi, p in enumerate(true_passes):
            dt_err = ev.t_cpa_s - p["t_arr"]
            if abs(dt_err) < abs(best_dt):
                best_dt = dt_err
                best_p = p
                best_pi = pi
        is_hit = best_p is not None and abs(best_dt) <= 12.0
        if is_hit:
            n_matched += 1
            matched_idx.add(best_pi)
            dt_errs.append(best_dt)
            v_errs.append(ev.v_mps - best_p["v"])
            d_errs.append(ev.d_cpa_m - best_p["slant"])
            m_str = f"YES    {best_dt:+5.1f}s {best_p['v']:5.0f} {best_p['slant']:6.0f} {best_p['type']:>5} {best_p['cls']}"
        else:
            m_str = f"no     ({best_dt:+5.0f}s nearest)" if best_p is not None else "no"
        print(f"{i:2d} {ev.t_cpa_s:7.1f} {ev.margin:6.2f} {ev.z_down:5.1f} {ev.f0_hz:5.0f} {ev.v_mps:5.0f} {ev.d_cpa_m:6.0f} | {m_str}")
        if len(rows_for_plot) < 6:
            near_p = best_p if (best_p is not None and abs(best_dt) <= 30.0) else None
            rows_for_plot.append((ev, near_p, best_dt if near_p is not None else None, is_hit))

    # Precision @ top 10, top 20, all
    for k in (10, 20, len(events)):
        if k == 0 or k > len(events):
            continue
        hits_k = sum(
            1 for ev in events[:k]
            if any(abs(ev.t_cpa_s - p["t_arr"]) <= 12.0 for p in true_passes)
        )
        print(f"Precision@{k:2d}: {hits_k}/{k} ({100.0 * hits_k / k:.0f}%)")

    close_prop = [pi for pi, p in enumerate(true_passes) if p["slant"] < 2000.0 and p["cls"] in ("prop", "rotor")]
    rec = sum(1 for pi in close_prop if pi in matched_idx)
    if close_prop:
        print(f"Recall on close (<2 km) prop/rotor passes: {rec}/{len(close_prop)} ({100.0 * rec / len(close_prop):.0f}%)")
    if dt_errs:
        print(f"Matched timing error : median={np.median(dt_errs):+.2f} s, MAD={np.median(np.abs(dt_errs - np.median(dt_errs))):.2f} s")
        print(f"Matched speed  error : median |err|={np.median(np.abs(v_errs)):.1f} m/s")
        print(f"Matched slant  error : median |err|={np.median(np.abs(d_errs)):.0f} m")

    # Plot top 6 detected Doppler S-curves on the spectrogram + true ADS-B Doppler overlay
    if rows_for_plot:
        n_p = len(rows_for_plot)
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.8))
        for idx_p, (ax, (ev, tp, dt_err, is_hit)) in enumerate(zip(axes.flat, rows_for_plot)):
            i0 = max(0, int(np.searchsorted(spec.t, ev.t_cpa_s - 35.0)))
            i1 = min(len(spec.t), int(np.searchsorted(spec.t, ev.t_cpa_s + 35.0)))
            f_max = min(800.0, ev.f0_hz * 4.8)
            j1 = min(len(spec.f), int(np.searchsorted(spec.f, f_max)))
            sub = spec.logpow[i0:i1, :j1].T
            t_rel = spec.t[i0:i1] - ev.t_cpa_s
            vmin, vmax = np.percentile(sub, [15, 99])
            ax.imshow(sub, origin="lower", aspect="auto", extent=[t_rel[0], t_rel[-1], spec.f[0], spec.f[j1 - 1]], cmap="magma", vmin=vmin, vmax=vmax)

            # Blind audio-fitted S-curve (cyan dashed)
            u = np.linspace(-25.0, 25.0, 200)
            ratio = 1.0 / (1.0 + (ev.v_mps / C_SOUND) * u / np.sqrt(ev.tau_s**2 + u**2))
            for h in range(1, 5):
                ax.plot(u, h * ev.f0_hz * ratio, "--", color="cyan", lw=1.4, alpha=0.9, label="Blind audio fit" if h == 1 else None)

            # True ADS-B predicted Doppler curve overlay (lime solid)
            if tp is not None:
                fidx, ratio_true, _ = predict_doppler(tp["tr"], mic, w0, spec.t, window_half_s=30.0)
                if len(fidx) >= 5:
                    t_true_rel = spec.t[fidx] - ev.t_cpa_s
                    in_view = (t_true_rel >= t_rel[0]) & (t_true_rel <= t_rel[-1])
                    if np.any(in_view):
                        for h in range(1, 5):
                            ax.plot(
                                t_true_rel[in_view],
                                h * ev.f0_hz * ratio_true[in_view],
                                "-",
                                color="#39ff14",
                                lw=1.6,
                                alpha=0.85,
                                label="True ADS-B prediction" if h == 1 else None,
                            )
                ax.axvline(tp["t_arr"] - ev.t_cpa_s, color="#39ff14", lw=0.9, ls=":", alpha=0.8)

            ax.axvline(0.0, color="cyan", lw=0.8, ls=":", alpha=0.7)
            if idx_p == 0:
                ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85, facecolor="#1a1a1a", labelcolor="white")
            if tp is not None:
                tag = "ADS-B" if is_hit else "NEAR ADS-B"
                hit_lbl = f"{tag} {tp['type']} (dt={dt_err:+.1f}s, v={tp['v']:.0f}m/s, d={tp['slant']:.0f}m)"
            else:
                hit_lbl = "NO ADS-B MATCH"
            ax.set_title(f"t={ev.t_cpa_s:.0f}s | margin={ev.margin:.1f} | est v={ev.v_mps:.0f}, d={ev.d_cpa_m:.0f}m\n{hit_lbl}", fontsize=8.5)
            ax.set_xlabel("Time from est. CPA (s)", fontsize=8)
            ax.set_ylabel("Hz", fontsize=8)
            ax.set_xlim(t_rel[0], t_rel[-1])
            ax.set_ylim(spec.f[0], spec.f[j1 - 1])
        for ax in axes.flat[n_p:]:
            ax.axis("off")
        fig.suptitle(f"Blind Audio S-Curve Fit (cyan) vs True ADS-B Prediction (green) — Winter Park Clip 1 ({t_det:.1f} s)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        out_path = OUT_DIR / "reverse_doppler_wp.png"
        fig.savefig(out_path, dpi=150)
        print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
