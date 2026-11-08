"""Draw (or redraw) an explain figure from its saved plot data, without recomputing anything.

scripts/explain.py writes PREFIX.png and PREFIX_plot.npz (spectrogram slice, every predicted curve, labels).
Change the look here and rerun on the .npz:
  python scripts/plot_explain.py results/explain/denver_truth_vs_old_winner_plot.npz --out new.png \
      [--width 16 --row-height 4.2 --dpi 110 --cmap magma --vmin -5 --vmax 15 --fmax 450 --no-labels]
"""
import argparse
import json

import numpy as np

HEARD, MISSED, JET_HIT, JET_MISS, SWEEP_OK, SWEEP_BAD = "lime", "cyan", "white", "grey", "lime", "red"


def save(path, spec_f, spec_t, spec_db, points, sweeps):
    """points: list of dict(name, title, curves=[dict(t, f, heard, label, label_t)], jets=[(t, hit)], unexplained)."""
    arrays = dict(spec_f=spec_f.astype(np.float32), spec_t=spec_t.astype(np.float32), spec_db=spec_db.astype(np.float16))
    meta = dict(sweeps=sweeps, points=[])
    for i, p in enumerate(points):
        cm = []
        for j, c in enumerate(p["curves"]):
            arrays[f"c{i}_{j}_t"] = np.asarray(c["t"], np.float32)
            arrays[f"c{i}_{j}_f"] = np.asarray(c["f"], np.float32)
            cm.append({k: c[k] for k in ("heard", "label", "label_t")})
        meta["points"].append(dict(name=p["name"], title=p["title"], curves=cm, jets=p["jets"], unexplained=p["unexplained"]))
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def draw(path, png, width=16.0, row_height=4.2, dpi=110, cmap="magma", vmin=-5.0, vmax=15.0, fmin=40.0, fmax=450.0,
         labels=True, legend=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    f, t, db = d["spec_f"], d["spec_t"], d["spec_db"].astype(np.float32)
    n = len(meta["points"])
    fig, axes = plt.subplots(n, 1, figsize=(width, row_height * n), sharex=True, squeeze=False)
    for i, (ax, p) in enumerate(zip(axes[:, 0], meta["points"])):
        ax.imshow(db, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=[t[0], t[-1], f[0], f[-1]])
        for j, c in enumerate(p["curves"]):
            col = HEARD if c["heard"] else MISSED
            ct, cf = d[f"c{i}_{j}_t"], d[f"c{i}_{j}_f"]
            for h in (1, 2):
                ax.plot(ct, h * cf, color=col, lw=1.0, ls="-" if c["heard"] else "--", alpha=0.9)
            if labels:
                ax.text(c["label_t"], fmax - 15, c["label"], color=col, fontsize=7, rotation=90, va="top")
        for jt, hit in p["jets"]:
            ax.axvline(jt, color=JET_HIT if hit else JET_MISS, lw=0.8, ls=":")
        for st, _ in meta["sweeps"]:
            ax.plot(st, fmin + 20, marker="v", color=SWEEP_BAD if st in p["unexplained"] else SWEEP_OK, ms=8)
        ax.set_ylim(fmin, fmax)
        ax.set_ylabel("Hz")
        key = ("   solid green = heard, dashed cyan = not heard, white/grey dotted = jet peak yes/no, "
               "triangles = strong sweeps (red: unexplained here)") if legend else ""
        ax.set_title(p["title"] + key, fontsize=9)
    axes[-1, 0].set_xlabel("time in recording (s)")
    fig.tight_layout()
    fig.savefig(png, dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=float, default=16.0)
    ap.add_argument("--row-height", type=float, default=4.2)
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--cmap", default="magma")
    ap.add_argument("--vmin", type=float, default=-5.0)
    ap.add_argument("--vmax", type=float, default=15.0)
    ap.add_argument("--fmin", type=float, default=40.0)
    ap.add_argument("--fmax", type=float, default=450.0)
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--no-legend", action="store_true")
    a = ap.parse_args()
    draw(a.data, a.out, a.width, a.row_height, a.dpi, a.cmap, a.vmin, a.vmax, a.fmin, a.fmax, not a.no_labels,
         not a.no_legend)


if __name__ == "__main__":
    main()
