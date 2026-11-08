"""Local checkpoints and wall timings for expensive research stages.

Checkpoints contain Python objects: use only a cache directory you control.
Inputs are content hashed; code and numerical-library versions invalidate caches.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def code_signature():
    """The package and the running script only: editing an unrelated script must not throw away checkpoints."""
    root = Path(__file__).resolve().parents[1]
    main = Path(sys.argv[0]).resolve()
    files = sorted(root.glob("earshot/*.py")) + ([main] if main.is_file() and main.suffix == ".py" else [])
    versions = {}
    for name in ("numpy", "scipy", "pandas", "pyarrow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return fingerprint({"files": {p.name if p == main else str(p.relative_to(root)): file_hash(p) for p in files},
                        "versions": versions, "python": sys.version})


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class StageCache:
    def __init__(self, out, inputs=(), parameters=None, enabled=True):
        self.out = Path(out)
        self.enabled = enabled
        self.started = time.perf_counter()
        self.timings = []
        self.signature = {"code": code_signature(),
                          "inputs": {str(Path(p).resolve()): file_hash(p) for p in inputs if p is not None},
                          "parameters": parameters or {}}
        self.record("fingerprint inputs and code", self.started, "done")

    def record(self, label, started, status):
        elapsed = time.perf_counter() - started
        self.timings.append(dict(stage=label, seconds=elapsed, status=status))
        atomic_write(self.out / "timings.json", json.dumps({
            "elapsed_seconds": time.perf_counter() - self.started,
            "stages": self.timings,
        }, indent=2).encode())
        print(f"[{status}] {label}: {elapsed:.3f}s", flush=True)

    def run(self, label, fn, key=None, valid=None):
        started = time.perf_counter()
        digest = fingerprint({"signature": self.signature, "stage": label, "key": key})
        path = self.out / ".cache" / f"{digest}.pkl"
        if self.enabled and path.exists():
            try:
                with path.open("rb") as stream:
                    value = pickle.load(stream)
                if valid is None or valid(value):
                    self.record(label, started, "cached")
                    return value
            except (OSError, EOFError, pickle.UnpicklingError, ValueError, AttributeError, ImportError):
                pass
        print(f"[run] {label}", flush=True)
        try:
            value = fn()
            if self.enabled:
                atomic_write(path, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        except BaseException:
            self.record(label, started, "failed")
            raise
        self.record(label, started, "done")
        return value

    def clear(self):
        """Delete this run's checkpoints (they only serve to resume a crashed run; each run's take ~0.5-0.8 GB,
        and keeping them filled the disk). Call once the run's result is written."""
        import shutil
        shutil.rmtree(self.out / ".cache", ignore_errors=True)

    def artifact(self, label, path, fn, key=None):
        path = Path(path)

        def produce():
            fn()
            return file_hash(path)

        return self.run(label, produce, key={"path": str(path.resolve()), "key": key},
                        valid=lambda digest: path.is_file() and file_hash(path) == digest)
