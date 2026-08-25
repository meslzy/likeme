"""Where likeme keeps its data, and how to write to it safely on Windows."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# CLAUDE_PLUGIN_DATA survives plugin updates; CLAUDE_PLUGIN_ROOT does not.
# Never write user data under the plugin root -- it is replaced wholesale on
# every update.
_ENV_DATA = "CLAUDE_PLUGIN_DATA"

_REPLACE_ATTEMPTS = 10
_REPLACE_BACKOFF_S = 0.02


def _discover_installed() -> Path | None:
    """Find the data directory of an installed copy of this plugin.

    Only *hooks* receive CLAUDE_PLUGIN_DATA in their environment. A skill that
    shells out to the CLI runs through the Bash tool, which does not have it,
    so without this the hook would write to the real directory while every
    skill read an empty one somewhere else -- the plugin would look like it
    never learned anything.

    Claude Code names the directory after the plugin id with non-alphanumeric
    characters replaced by a dash, so `likeme@meslzy` becomes `likeme-meslzy`.
    """
    root = Path.home() / ".claude" / "plugins" / "data"
    if not root.is_dir():
        return None
    candidates = [p for p in root.glob("likeme*") if p.is_dir()]
    if not candidates:
        return None
    # Prefer one that already holds a corpus; otherwise the most recent.
    with_data = [p for p in candidates if (p / "corpus.db").exists()]
    pool = with_data or candidates
    return max(pool, key=lambda p: p.stat().st_mtime)


def data_dir(override: str | Path | None = None) -> Path:
    """Return the persistent data directory, creating it if needed.

    Resolution order: explicit override, then the hook-provided environment
    variable, then an installed plugin's directory, then a development
    fallback. Every entry point must agree on this or the corpus splits in two.
    """
    raw = override or os.environ.get(_ENV_DATA)
    # The last fallback covers --plugin-dir development, and the known issue
    # where CLAUDE_PLUGIN_DATA can trip a protected-directory prompt.
    dev_fallback = Path.home() / ".claude" / "likeme"
    path = Path(raw) if raw else (_discover_installed() or dev_fallback)
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return data_dir() / "corpus.db"


def metrics_path() -> Path:
    return data_dir() / "metrics.json"


def profile_path() -> Path:
    return data_dir() / "profile.md"


def log_path() -> Path:
    return data_dir() / "likeme.log"


def config_path() -> Path:
    return data_dir() / "config.json"


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically enough for same-volume NTFS.

    os.replace is not documented as atomic on Windows, but is in practice on a
    same-volume NTFS rename. The real hazard is different: CPython opens files
    without FILE_SHARE_DELETE, so the replace raises PermissionError if any
    other process (another session's hook, an editor, Defender) has the
    destination open. Hence the bounded retry.
    """
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    # Temp file must live in the destination directory: same volume, and it
    # avoids %TEMP% landing on another drive.
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    tmp: Path | None = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        last_error: OSError | None = None
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                Path(tmp_name).replace(path)
            except PermissionError as exc:
                last_error = exc
                time.sleep(_REPLACE_BACKOFF_S * (attempt + 1))
            else:
                tmp = None
                return
        if last_error is not None:
            raise last_error
    finally:
        # No directory fsync: you cannot open a directory on Windows.
        if tmp is not None and tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
