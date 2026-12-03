"""Stored spectrogram (Spec.from_arrays) and the Eclipse found GT reader."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_spec_from_arrays_roundtrip():
    from earshot import contrast as CT
    x = np.random.default_rng(0).normal(size=CT.FS * 20)
    sp = CT.Spec(x)
    sb = CT.Spec.from_arrays(sp.t, sp.f, sp.P)
    assert np.array_equal(sp.P, sb.P) and np.array_equal(sp.C, sb.C) and sb.nf == sp.nf
    assert np.allclose(sp.blurred(2).P, sb.blurred(2).P)


def test_found_gt_reads_start(tmp_path, monkeypatch):
    from earshot import datasets as E
    (tmp_path / "results/eclipse_compare").mkdir(parents=True)
    (tmp_path / "results/eclipse_compare/found_gt.csv").write_text(
        "esid,dx_m,dy_m,start_utc,file_start,clock_s\n757,100,-275,2024-04-08 18:11:50.750 UTC,20240408_181154,-3.25\n")
    monkeypatch.setattr(E, "ROOT", tmp_path)
    dx, dy, st = E.eclipse_found_gt(757)
    assert (dx, dy) == (100.0, -275.0)
    assert abs(st - (1712599914.0 - 3.25)) < 1e-6  # start = file start + clock_s
    assert E.eclipse_found_gt(1) is None
