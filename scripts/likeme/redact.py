"""Secret and PII scrubbing. Runs before any write to disk, always.

Policy is fail-closed: if a sample trips a secret rule we drop the *entire*
sample rather than salvage the clean portion. Salvage code is where leaks live.

Patterns are a stdlib-only subset distilled from the gitleaks ruleset and
Yelp's detect-secrets. The cold path (train/import) layers the real libraries
on top; the hot path must never depend on a resolved venv, so this is
deliberately duplicated.
"""

from __future__ import annotations

import math
import re
from collections import Counter

# --- High-confidence credential prefixes. A hit here drops the sample. -----

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("anthropic", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}")),
    ("github-pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}")),
    ("github-fine", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("aws-akid", re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b")),
    ("slack", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google-api", re.compile(r"\bAIza[A-Za-z0-9_-]{35}\b")),
    ("stripe", re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("private-key", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("npm", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("hf", re.compile(r"\bhf_[A-Za-z0-9]{34,}\b")),
    ("conn-string", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:@/]+:[^\s:@/]+@[^\s/]+")),
    # `API_KEY = "..."` style assignments, which prefix rules miss.
    (
        "assigned-secret",
        re.compile(
            r"""(?ix)
            \b(?:api[_-]?key|secret|token|password|passwd|pwd|auth|credential)
            \s*[:=]\s*
            ['"]?[A-Za-z0-9/+_-]{12,}['"]?
            """
        ),
    ),
)

# --- PII we replace in place rather than dropping the sample. -------------

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{7,17}\d(?![\w.])")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_WIN_PATH = re.compile(r"\b[A-Za-z]:\\[^\s\"'<>|]+")
_POSIX_PATH = re.compile(r"(?:(?<=\s)|^)(?:/[\w.-]+){2,}/?")
_URL = re.compile(r"\bhttps?://[^\s<>\"')]+")

# Entropy screening. Gated behind a length+charset check so it does not flag
# every git SHA, UUID and content hash in the corpus.
_ENTROPY_CANDIDATE = re.compile(r"\b[A-Za-z0-9+/=_-]{24,}\b")
_ENTROPY_THRESHOLD = 4.0
_HEX_ONLY = re.compile(r"\A[0-9a-fA-F]+\Z")
_UUID = re.compile(r"\A[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\Z")


def shannon_entropy(value: str) -> float:
    """Bits per character. gitleaks' practical base64 threshold is ~3.5-4.0."""
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def find_secret(text: str) -> str | None:
    """Return the name of the first secret rule that matches, else None."""
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return name

    for match in _ENTROPY_CANDIDATE.finditer(text):
        token = match.group(0)
        # Hex digests and UUIDs are high-entropy but rarely secret. Excluding
        # them is the difference between a usable filter and a useless one.
        if _HEX_ONLY.match(token) or _UUID.match(token):
            continue
        if shannon_entropy(token) >= _ENTROPY_THRESHOLD:
            return "high-entropy"
    return None


def scrub_pii(text: str) -> str:
    """Replace PII with stable placeholders. Order matters: URLs before paths."""
    text = _URL.sub("<url>", text)
    text = _EMAIL.sub("<email>", text)
    text = _CARD.sub("<card>", text)
    text = _PHONE.sub("<phone>", text)
    text = _IPV4.sub("<ip>", text)
    text = _WIN_PATH.sub("<path>", text)
    return _POSIX_PATH.sub(" <path>", text)
