from types import SimpleNamespace

import pytest


@pytest.fixture
def publish_tiny_checkpoint(monkeypatch):
    """Exercise the real checkpoint writer with enough reported space for a small fixture."""
    from scripts.finetune_qwen import checkpoint

    monkeypatch.setattr(checkpoint.shutil, "disk_usage", lambda _path: SimpleNamespace(free=8 * 2**30))
    return checkpoint.publish_checkpoint
