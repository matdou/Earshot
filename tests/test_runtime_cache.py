"""StageCache.clear removes the checkpoints."""
from earshot.runtime import StageCache


def test_clear_removes_checkpoints(tmp_path):
    c = StageCache(tmp_path)
    assert c.run("x", lambda: 41 + 1) == 42
    assert any((tmp_path / ".cache").iterdir())
    c.clear()
    assert not (tmp_path / ".cache").exists()
