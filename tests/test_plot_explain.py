"""An explain figure can be redrawn from its saved plot data alone."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import plot_explain  # noqa: E402


def test_save_and_redraw(tmp_path):
    f, t = np.arange(40.0, 450.0, 2.0), np.arange(0.0, 100.0, 1.0)
    pts = [dict(name="truth", title="truth: score 7.1", unexplained=[50.0], jets=[(20.0, True)],
                curves=[dict(t=t[10:60], f=np.linspace(120, 100, 50), heard=True, label="C172 1.5km", label_t=35.0)])]
    path = tmp_path / "x_plot.npz"
    plot_explain.save(path, f, t, np.zeros((len(f), len(t))), pts, [(50.0, 12.0)])
    plot_explain.draw(path, tmp_path / "x.png", cmap="viridis", width=6, labels=False)
    assert (tmp_path / "x.png").stat().st_size > 1000
