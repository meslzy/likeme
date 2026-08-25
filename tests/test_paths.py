"""Data-directory resolution.

Regression cover for a split-brain bug: only hooks receive
CLAUDE_PLUGIN_DATA, so a skill shelling out to the CLI resolved a different
directory than the capture hook wrote to. The corpus silently split in two and
the plugin looked like it never learned anything.
"""

from __future__ import annotations

from likeme import paths


def test_explicit_override_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(tmp_path / "from-env"))
    target = tmp_path / "explicit"
    assert paths.data_dir(target) == target


def test_env_var_used_when_no_override(tmp_path, monkeypatch):
    target = tmp_path / "from-env"
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(target))
    assert paths.data_dir() == target


def test_falls_back_to_installed_plugin_directory(tmp_path, monkeypatch):
    """Without this the CLI invents a fresh empty directory of its own."""
    monkeypatch.delenv("CLAUDE_PLUGIN_DATA", raising=False)
    home = tmp_path / "home"
    installed = home / ".claude" / "plugins" / "data" / "likeme-meslzy"
    installed.mkdir(parents=True)
    (installed / "corpus.db").write_bytes(b"")
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: home))
    assert paths.data_dir() == installed


def test_prefers_the_directory_that_holds_a_corpus(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_PLUGIN_DATA", raising=False)
    home = tmp_path / "home"
    root = home / ".claude" / "plugins" / "data"
    empty = root / "likeme-empty"
    real = root / "likeme-meslzy"
    empty.mkdir(parents=True)
    real.mkdir(parents=True)
    (real / "corpus.db").write_bytes(b"")
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: home))
    assert paths.data_dir() == real


def test_development_fallback_when_nothing_installed(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_PLUGIN_DATA", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: home))
    assert paths.data_dir() == home / ".claude" / "likeme"
