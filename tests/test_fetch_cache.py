import gzip
import io
import json
import tarfile

import pandas as pd
import pytest

from fetch_adsblol_day import download, extract, select_assets


def test_download_reuse_corruption_and_failed_transfer(tmp_path, monkeypatch):
    payload = b"test audio"
    calls = []

    def response(*args, **kwargs):
        calls.append(1)
        stream = io.BytesIO(payload)
        stream.headers = {"Content-Length": str(len(payload))}
        return stream

    monkeypatch.setattr("urllib.request.urlopen", response)
    path = tmp_path / "audio"
    digest, hit = download("https://example.test/audio", path, len(payload))
    assert not hit
    assert download("https://example.test/audio", path, len(payload)) == (digest, True)
    assert len(calls) == 1
    path.write_bytes(b"corruption")
    assert not download("https://example.test/audio", path, len(payload))[1]
    assert path.read_bytes() == payload
    with pytest.raises(ValueError, match="Incomplete"):
        download("https://example.test/audio", path, len(payload) + 1, refresh=True)
    assert path.read_bytes() == payload
    assert not list(tmp_path.glob(".audio.*"))


def test_archive_manifest_uses_all_parts_and_rejects_gaps():
    assets = [{"name": "day.tar." + suffix} for suffix in ("ad", "ab", "aa", "ac")]
    assert [a["name"] for a in select_assets({"assets": assets}, "day")] == [
        "day.tar.aa", "day.tar.ab", "day.tar.ac", "day.tar.ad"]
    with pytest.raises(ValueError):
        select_assets({"assets": assets[:2]}, "day")


def test_split_archive_extracts_only_requested_region(tmp_path):
    data = gzip.compress(json.dumps({"icao": "abc123", "t": "C172", "timestamp": 1e9,
                                    "trace": [[0, 40.5, -73.5, 1000, 80, 20],
                                              [1, 42.5, -73.5, 1000, 80, 20]]}).encode())
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        member = tarfile.TarInfo("traces/trace_full_abc123.json")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    archive = buffer.getvalue()
    parts = [tmp_path / "aa", tmp_path / "ab"]
    parts[0].write_bytes(archive[:1234])
    parts[1].write_bytes(archive[1234:])
    out = tmp_path / "day.parquet"
    extract(parts, out, "40,41,-74,-73", 25000)
    result = pd.read_parquet(out)
    assert len(result) == 1
    assert result.iloc[0]["hex"] == "abc123"
