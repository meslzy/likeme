from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point CLAUDE_PLUGIN_DATA at a scratch directory."""
    target = tmp_path / "likeme-data"
    target.mkdir()
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(target))
    return target


@pytest.fixture
def db(data_dir):
    from likeme import paths

    return paths.db_path()
