"""Opening figure of the progress report: one heard A2O pass. The spectrogram around the time the flight archive
says the aircraft is closest, with the Doppler pitch curve it predicts (best harmonic set), at the true clock and at
a clock shifted by 5 minutes. No coordinates are drawn or printed.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/fig_hook.py [--stem 209_2026-02-11_05 --hex 7c8168 --shift -300]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from earshot import contrast as CT  # noqa: E402
from earshot import datasets as DS  # noqa: E402

OUT = HERE.parent / "report/progress_2a/figures/fig_hook.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="209_2026-02-11_05")
    ap.add_argument("--hex", default="7c8168")
    ap.add_argument("--shift", type=float, default=-300.0)
    a = ap.parse_args()
    CT.use("v2.1")
    sp, segs, O, start = DS.a2o(a.stem)
    seg = next(s for s, _, _ in CT.passes(segs, O, start, float(sp.t[-1]), **CT.FAR) if s.hex == a.hex)
    cls = CT.detector_class(seg.type)
    st = CT.SETTINGS[cls]
    tw, r = CT._window(sp, seg, O, start, st["window"], st.get("half"))
    F0, nh = CT.f0_grid(cls, seg.type)
    s = sp.blurred(st["blur"]) if st.get("blur") else sp
    Z = np.asarray(CT.contrast_z_numba(s, tw, r, F0, nh, -np.array([0.0, a.shift])), float)
    f0 = F0[int(np.nanargmax(Z[0]))]
    z = np.nanmax(Z, 1)
    tc = tw[int(np.argmax(np.abs(np.gradient(r))))]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    for ax, sh, zz, title in zip(axes, (0.0, a.shift), z, ("True clock", f"Clock shifted by {abs(a.shift) / 60:.0f} min")):
        m = (sp.t >= tc + sh - 60) & (sp.t <= tc + sh + 60)
        fm = sp.f <= 500
        ax.pcolormesh(sp.t[m] - sh - tc, sp.f[fm], sp.P[m][:, fm].T, cmap="magma", vmin=-1, vmax=4, shading="auto",
                      rasterized=True)
        for k in range(1, nh + 1):
            ax.plot(tw - tc, k * f0 * r, color="cyan", lw=0.9, ls="--", alpha=0.85)
        ax.set_xlim(-60, 60); ax.set_ylim(0, 500)
        ax.set_title(f"{title}: score z = {zz:.0f}", fontsize=10)
        ax.set_xlabel("seconds from predicted closest approach")
    axes[0].set_ylabel("frequency (Hz)")
    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print(dict(type=seg.type, cls=cls, f0=round(float(f0), 1), nh=nh, z=[round(float(v), 1) for v in z]))


if __name__ == "__main__":
    main()
