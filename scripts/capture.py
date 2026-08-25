# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""UserPromptSubmit hook: record how the user writes. Inject nothing.

Contract, deliberately narrow:

* Reads the hook payload on stdin, screens it, stores at most one row.
* Prints NOTHING to stdout. For UserPromptSubmit, plain stdout is added to
  Claude's context, so anything printed here would tax every single turn.
  Style is injected only when the user invokes a likeme skill.
* Always exits 0. A non-zero exit shows a hook-error banner on every prompt,
  which is a terrible trade for a best-effort capture hook. Failures go to a
  log file in the data directory instead.

Stdlib only: this runs on every prompt, and import time is the constraint.
Measured on the development machine: ~150 ms CPython spawn on Windows, plus
~15 ms of imports.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_REGISTER = "cli-prompt"
SOURCE = "hook"
_MAX_LOG_BYTES = 64 * 1024

# Imported lazily inside main(). A module-level import that raises -- a bad
# regex, a corrupt install -- would escape every try block below and surface a
# hook-error banner on every prompt the user types, which is precisely the
# failure this script exists to avoid.
filters: Any = None
paths: Any = None
store: Any = None


def _load_modules() -> bool:
    global filters, paths, store
    try:
        from likeme import filters as _filters
        from likeme import paths as _paths
        from likeme import store as _store
    except Exception:
        return False
    filters, paths, store = _filters, _paths, _store
    return True


def _log(message: str) -> None:
    """Best-effort diagnostics. Never raises, never grows without bound."""
    try:
        # paths may not have loaded yet; fall back to the same default it uses.
        path = (
            paths.log_path()
            if paths is not None
            else Path.home() / ".claude" / "likeme" / "likeme.log"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > _MAX_LOG_BYTES:
            path.unlink()
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} {message}\n")
    except OSError:
        pass


def extract_prompt(payload: dict[str, Any]) -> str:
    """Pull the user's text out of the hook payload.

    The documented field is ``prompt_text``. Older builds used ``prompt``, and
    at least one third-party client sends a list of content parts, so a bare
    ``.strip()`` can raise AttributeError. Read all three shapes.
    """
    for key in ("prompt_text", "prompt"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):
            parts = [
                part.get("text", "")
                for part in value
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            joined = "".join(parts).strip()
            if joined:
                return joined
    return ""


def capture(text: str, *, register: str = DEFAULT_REGISTER, source: str = SOURCE) -> str:
    """Screen and store one sample. Returns the outcome reason."""
    now = time.time()
    db = paths.db_path()

    with store.connect(db, write=True) as con:
        # Calibrate the length cap on the user's own distribution rather than a
        # fixed threshold; falls back to the module default while the corpus is
        # too small to have a percentile.
        p95 = store.length_percentile(con)
        cap = filters.length_cap(p95)

        verdict = filters.screen(text, max_chars=cap)
        if not verdict.keep:
            store.record_reject(con, verdict.reason, now)
            return verdict.reason

        if verdict.is_steering:
            # A stated preference, not a style sample. Worth far more each,
            # and it belongs in its own store.
            store.add_preference(con, verdict.text, now)
            return "steering"

        inserted = store.insert_sample(
            con, text=verdict.text, register=register, source=source, now=now
        )
        if not inserted:
            return "duplicate"

        if store.should_compact(con):
            store.compact(con, now)
        return "stored"


def main() -> int:
    try:
        raw = sys.stdin.read()
    except (OSError, ValueError):
        return 0
    if not raw.strip():
        return 0

    try:
        payload = json.loads(raw)
    except ValueError:
        _log("could not parse hook payload as JSON")
        return 0
    if not isinstance(payload, dict):
        return 0

    text = extract_prompt(payload)
    if not text.strip():
        return 0

    if not _load_modules():
        return 0

    try:
        capture(text)
    except Exception as exc:
        _log(f"capture failed: {type(exc).__name__}: {exc}")

    # Deliberately no stdout.
    return 0


if __name__ == "__main__":
    sys.exit(main())
