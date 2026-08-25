"""The capture hook runs on every prompt, so its import cost is a tax on typing.

capture.py imports its dependencies lazily inside ``_load_modules`` so that a
broken module cannot raise at import time and put an error banner on every
prompt. The probe below calls it explicitly for that reason -- a bare ``import
capture`` loads almost nothing and would pass no matter what got added.

The stdlib-only rule for the hot path was previously stated in a docstring and
enforced by nobody. It is easy to break by accident: one `from likeme import
mail` in a module capture.py already reaches would pull in quotequail, lxml,
and a few hundred milliseconds, on every prompt, forever.

These run in a subprocess because the pytest process has the dev venv fully
imported already, so an in-process check would measure nothing.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Anything that is not stdlib and not this package. Kept as a prefix list
# rather than a "not in sys.stdlib_module_names" check so that a new
# third-party dependency shows up by name in the failure message.
_FORBIDDEN_ROOTS = {"quotequail", "lxml", "numpy", "detect_secrets", "lingua", "pytest"}

_PROBE = """
import json, sys
sys.path.insert(0, {scripts!r})
import capture
assert capture._load_modules(), "capture could not load its own modules"
loaded = sorted(m for m in sys.modules if m.split(".")[0] in {forbidden!r})
print(json.dumps({{
    "third_party": loaded,
    "likeme_modules": sorted(m for m in sys.modules if m.startswith("likeme.")),
}}))
"""


def _probe() -> dict:
    code = _PROBE.format(scripts=str(ROOT / "scripts"), forbidden=_FORBIDDEN_ROOTS)
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_capture_imports_no_third_party_packages():
    loaded = _probe()["third_party"]
    assert loaded == [], f"the capture hook now pulls in {loaded}"


def test_capture_does_not_reach_cold_path_modules():
    """mail and render are cold path: they may import third-party libraries."""
    modules = _probe()["likeme_modules"]
    assert "likeme.mail" not in modules
    assert "likeme.render" not in modules


def test_capture_reaches_exactly_the_modules_it_needs():
    """A tripwire, not a straitjacket -- update it deliberately, not by accident."""
    expected = {
        "likeme.filters",
        "likeme.outliers",
        "likeme.paths",
        "likeme.redact",
        "likeme.simhash",
        "likeme.store",
    }
    assert set(_probe()["likeme_modules"]) == expected
