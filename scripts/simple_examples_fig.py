"""Figure: the contrast detector (v2.1) searched over the whole recording (earshot.simple), in the style of
scripts/fig_hook.py. One row per example: a synthetic C172 flyby at the listening point, then one real pass of each
class from NYC 81zxtE82Eik hour 2 (rotor, prop, jet) and the P337, the clearest flyby of that hour. Columns: the
curve predicted at the listening point, 300 m and 1 km north of it, each at its ADS-B moment (z with the class
rules), and the moment the free search over the whole hour chose for the listening-point curve.
Output: results/simple_nyc/examples.png (git-ignored; rerun to regenerate).
Usage: python scripts/simple_examples_fig.py
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from earshot import contrast as CT, datasets as DS, simple  # noqa: E402

warnings.simplefilter("ignore")
NORTH = np.array([0.0, 1.0, 0.0])
POINTS = (("listening point", 0.0), ("300 m", 300.0), ("1 km", 1000.0))


def curve(sp, seg, P, start, cls):
    """(frame times, Doppler ratio, f0, harmonics, z) of the pass seen from P at the ADS-B moment, or None."""
    st = CT.SETTINGS[cls]
    w = CT._window(sp, seg, P, start, st["window"], st.get("half"))
    if w is None:
        return None
    z, f0, _ = CT.contrast(sp, seg, P, start, cls)
    z_rules = float(CT.z_at(sp, seg, P, start, cls, [0.0])[0])
    if not np.isfinite(f0):  # a class rule rejected every f0: draw the best plain match
        F0, nh = CT.f0_grid(cls, seg.type)
        s = sp.blurred(st["blur"]) if st.get("blur") else sp
        Z = np.asarray(CT.contrast_z_numba(s, w[0], w[1], F0, nh, np.zeros(1)), float)[0]
        f0 = F0[int(np.nanargmax(Z))]
    return w[0], w[1], f0, CT.f0_grid(cls, seg.type)[1], z_rules


def draw(ax, sp, tw, r, f0, nh, tc, shift, fmax, title):
    t0 = tc + shift
    m = (sp.t >= t0 - 60) & (sp.t <= t0 + 60)
    fm = sp.f <= fmax
    ax.pcolormesh(sp.t[m] - t0, sp.f[fm], sp.P[m][:, fm].T, cmap="magma", vmin=-1, vmax=4, shading="auto", rasterized=True)
    for k in range(1, nh + 1):
        ax.plot(tw - tc, k * f0 * r, color="cyan", lw=0.9, ls="--", alpha=0.85)
    ax.set_xlim(-60, 60); ax.set_ylim(0, fmax)
    ax.set_title(title, fontsize=9)


def row(axs, sp, seg, O, start, cls, fmax, name):
    m = simple.find(sp, seg, O, start, cls)
    for ax, (lab, d) in zip(axs[:3], POINTS):
        c = curve(sp, seg, O + d * NORTH, start, cls)
        if c is None:
            ax.set_axis_off(); continue
        tw, r, f0, nh, z = c
        tc = simple.cpa_time(sp, seg, O + d * NORTH, start, cls)
        zt = "not heard (rule)" if z == -np.inf else f"z = {z:.0f}"
        draw(ax, sp, tw, r, f0, nh, tc, 0.0, fmax, f"{name}\n{lab}, ADS-B moment: {zt}")
    tw, r, f0, nh, _ = curve(sp, seg, O, start, cls)
    draw(axs[3], sp, tw, r, f0, nh, m.t_expected, m.dt, fmax,
         f"{name}\nfree search over the hour: z = {m.z:.0f}, {m.dt:+.0f} s ({m.seconds:.1f} s run)")
    axs[0].set_ylabel("frequency (Hz)")


def main():
    import test_simple_detection as T
    rows = []
    seg = T._plane(); sp, start = T._record(seg)
    rows.append((sp, seg, T.O, start, "prop", 600, "Synthetic C172, 150 m from the track"))
    sp, segs, O, start = DS.nyc("81zxtE82Eik", 2)
    P = {s.hex: (s, sl) for s, sl, _ in CT.passes(segs, O, start, float(sp.t[-1]), **CT.FAR)}
    for hx, fmax in (("a4e800", 800), ("a50247", 800), ("c07e33", 3500), ("a4a80e", 800)):
        s, sl = P[hx]
        cls = CT.detector_class(s.type)
        rows.append((sp, s, O, start, cls, fmax, f"NYC {s.type} ({cls}), {sl:.0f} m"))
    fig, axes = plt.subplots(len(rows), 4, figsize=(16, 3.3 * len(rows)), constrained_layout=True)
    for axs, (sp_, seg_, O_, start_, cls, fmax, name) in zip(axes, rows):
        row(axs, sp_, seg_, O_, start_, cls, fmax, name)
    for ax in axes[-1]:
        ax.set_xlabel("seconds from predicted closest approach")
    out = ROOT / "results/simple_nyc/examples.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
