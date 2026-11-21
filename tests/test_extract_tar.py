"""extract_adsblol.tar_members: same members as tarfile on a clean archive, and it skips a corrupt stretch."""
import gzip
import importlib.util
import io
import json
import os
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("extract_adsblol", os.path.join(ROOT, "scripts", "extract_adsblol.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def _archive(n=40):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for i in range(n):
            d = gzip.compress(json.dumps({"icao": f"{i:06x}", "trace": [], "pad": "x" * (97 * i)}).encode())
            ti = tarfile.TarInfo(f"traces/{i:02x}/trace_full_{i:06x}.json")
            ti.size = len(d)
            tf.addfile(ti, io.BytesIO(d))
    return bytearray(b.getvalue())


def test_clean_archive_matches_tarfile():
    raw = bytes(_archive())
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r|") as tf:
        ref = [(m.name, tf.extractfile(m).read()) for m in tf if m.isfile()]
    assert list(E.tar_members(io.BytesIO(raw), chunk=1000)) == ref


def test_corrupt_stretch_is_skipped():
    raw = _archive()
    raw[5000:9000] = bytes(range(256)) * 15 + bytes(160)  # overwritten in place
    del raw[20000:20333]  # and bytes lost further on (misaligned)
    got = list(E.tar_members(io.BytesIO(bytes(raw)), chunk=777))
    files = [g for g in got if g[1] is not None]
    assert sum(g[1] is None for g in got) == 2
    good = 0
    for n, d in files:
        try:
            good += json.loads(gzip.decompress(d))["icao"] in n
        except Exception:  # the members cut by the corruption
            pass
    assert good >= 34
