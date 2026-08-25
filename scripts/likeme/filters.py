"""Decide whether a piece of text is genuinely something the user typed.

Ordered cheap-first, and deliberately biased toward throwing away good
samples: the user types a lot, so losing samples is cheap while poisoning the
profile is expensive.

Deliberately absent: an AI-text detector. GPTZero abandoned
perplexity/burstiness in 2023; such detectors score badly against edited
content and misclassify most non-native English writing as machine-generated,
and all of that is measured on essays -- on a six-word CLI prompt it is noise.
Outlier scoring against the user's *own* corpus (see ``outliers``) does the
same job properly because it is calibrated on the individual.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from likeme import redact

MIN_CHARS = 15
# Absolute backstop only. The real length test is a percentile of the user's
# own distribution, applied by the caller.
MAX_CHARS = 4000

_FENCE = re.compile(r"(?ms)^[ \t]*(?:```|~~~).*?(?:^[ \t]*(?:```|~~~)\s*$|\Z)")
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_QUOTED_LINE = re.compile(r"(?m)^\s*>")

_TRACE_SIGNS = (
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r'(?m)^\s+File "[^"]+", line \d+'),
    re.compile(r"(?m)^\s+at [\w$.]+\([\w.]+:\d+\)"),
    re.compile(r"(?m)^[\w.]+(?:Error|Exception):"),
    re.compile(r"Exception in thread"),
    re.compile(r"(?m)^\s+at .+\.(?:js|ts|py|java|cs):\d+"),
)

_LOG_LINE = re.compile(
    r"(?m)^\s*(?:\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}|\[(?:INFO|WARN|WARNING|ERROR|DEBUG|TRACE)\])"
)

_DIFF_SIGNS = (
    re.compile(r"(?m)^diff --git "),
    re.compile(r"(?m)^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@"),
    re.compile(r"(?m)^(?:\+\+\+|---) [ab]?/"),
    re.compile(r"(?m)^index [0-9a-f]{7,}\.\.[0-9a-f]{7,}"),
)

_EMAIL_QUOTE_SIGNS = (
    re.compile(r"(?m)^-{2,}\s*Original Message\s*-{2,}", re.I),
    re.compile(r"(?m)^On .{3,80}\bwrote:\s*$"),
    re.compile(r"(?m)^(?:From|Sent|To|Cc|Subject):\s", re.I),
    re.compile(r"(?m)^_{10,}$"),
)

_URL_OR_PATH = re.compile(
    r"https?://\S+|\b[A-Za-z]:\\[^\s\"'<>|]+|(?:(?<=\s)|^)(?:/[\w.-]+){2,}/?|\b[0-9a-fA-F]{16,}\b"
)

# A terminal essentially never emits these. Their presence in an otherwise
# ASCII corpus is a strong paste tell. Written as escapes so the source file
# stays ASCII-clean.
_SMART_TYPOGRAPHY = re.compile("[\u2018\u2019\u201c\u201d\u2013\u2014\u2026]")

_CODE_PUNCT = re.compile(r"[{}();=<>\[\]|&]")
_IDENTIFIER = re.compile(r"\b(?:[a-z]+_[a-z_]+|[a-z]+[A-Z][A-Za-z]*)\b")
_WORD = re.compile(r"[A-Za-z']+")

# Two patterns rather than one alternation: Python rejects an inline (?m)
# that is not at the start of the expression.
_STRUCTURED_OPEN = re.compile(r"\A\s*[\[{<]")
_STRUCTURED_KEYVALUE = re.compile(r"(?m)^[ \t]*[\w-]+:[ \t]+\S+[ \t]*$")
_STRUCTURED_KEYVALUE_MIN = 3

# Prompts that are instructions *about* style rather than samples *of* it.
# These are worth far more each than a style sample, and belong in their own
# store rather than in the corpus.
_STEERING = re.compile(
    r"""(?ix)
    ^\s*(?:
        (?:make\s+it|be|write\s+it|keep\s+it|sound|say\s+it)\s+
            (?:a\s+bit\s+|way\s+|much\s+|more\s+|less\s+)*
            (?:short|brief|concise|long|formal|casual|friendly|direct|blunt|
               polite|warm|dry|punchy|terse|simple|clear)\w*
      | (?:shorter|longer|simpler|punchier|less\s+formal|more\s+formal|less\s+wordy)
      | (?:stop|don'?t|do\s+not|never|avoid|no\s+more|quit)\s+
            (?:using|saying|writing|adding|starting|ending)
      | use\s+(?:fewer|more|less)\s+\w+
      | drop\s+the\s+(?:bullets?|lists?|preamble|greeting|intro|emoji|jargon|headers?)
      | no\s+(?:bullets?|lists?|preamble|emoji|fluff|headers?)
    )\b
    """
)
# Steering instructions only ever arrive as live prompts. Imported prose can
# coincidentally match ("drop the feature flag" is a commit message, not an
# instruction about writing style), so the caller opts in.
_STEERING_MAX_CHARS = 200

FENCE_CHAR_LIMIT = 0.40
QUOTED_LINE_LIMIT = 0.30
URL_CHAR_LIMIT = 0.40
CODE_PUNCT_LIMIT = 0.12
SMART_TYPOGRAPHY_LIMIT = 2

# Two screening modes, because the same text means different things depending
# on where it came from.
#
# CAPTURE guards the hook. Everything arriving there was typed at a terminal,
# so smart quotes, em-dashes and mail headers are paste tells: the user did not
# type a curly apostrophe into a shell prompt, so its presence means the text
# came from somewhere else and is not a sample of how they write.
#
# PROSE guards harvest and import, where those same marks are simply how
# written English looks. Applying the capture rules there rejects every real
# email, document and PR description -- the registers the corpus most needs.
MODE_CAPTURE = "capture"
MODE_PROSE = "prose"

# Prose legitimately uses parentheses and angle brackets in a way terse CLI
# text does not. Provisional: it is a judgement, not a measurement, and it
# should be recalibrated against real rejection samples rather than left to
# stand on this comment.
PROSE_CODE_PUNCT_LIMIT = 0.18

# Calibrated length cap: 3x the user's own p95, floored so a terse writer's
# occasional longer message still gets through.
_LENGTH_CAP_MULTIPLIER = 3
_MIN_LENGTH_CAP = 400


@dataclass(frozen=True)
class Verdict:
    """Outcome of screening one candidate sample."""

    keep: bool
    reason: str
    text: str = ""
    is_steering: bool = False


def length_cap(p95: int | None) -> int:
    """Length ceiling calibrated on the user's own distribution.

    A fixed threshold is wrong in both directions: too tight for someone who
    writes long prompts, too loose for someone who writes three words. Until
    there are enough samples to have a percentile, fall back to the absolute
    backstop rather than to something restrictive -- an early tiny cap would
    silently reject almost everything and the corpus would never grow.
    """
    if not p95:
        return MAX_CHARS
    return max(_MIN_LENGTH_CAP, min(MAX_CHARS, p95 * _LENGTH_CAP_MULTIPLIER))


def _reject(reason: str) -> Verdict:
    return Verdict(keep=False, reason=reason)


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _strip_blocks(text: str) -> tuple[str, float, float]:
    """Remove fenced code and quoted lines; report how much they covered."""
    original = len(text)
    without_fences = _FENCE.sub(" ", text)
    without_fences = _INLINE_CODE.sub(" ", without_fences)
    fence_share = _ratio(original - len(without_fences), original)

    lines = without_fences.splitlines() or [""]
    kept = [line for line in lines if not _QUOTED_LINE.match(line)]
    quote_share = _ratio(len(lines) - len(kept), len(lines))
    return "\n".join(kept).strip(), fence_share, quote_share


def screen(
    text: str,
    max_chars: int = MAX_CHARS,
    *,
    detect_steering: bool = True,
    mode: str = MODE_CAPTURE,
) -> Verdict:
    """Screen one candidate sample.

    ``max_chars`` should normally be a percentile of the user's own length
    distribution rather than the module default.

    ``detect_steering`` should be False for imported or harvested text: a
    commit message like "drop the feature flag" is prose, not an instruction
    about how to write.

    ``mode`` selects which rules apply -- see MODE_CAPTURE / MODE_PROSE. Mail
    arriving in prose mode is expected to have been unwrapped by ``mail`` first;
    this function only stops rejecting it.
    """
    prose = mode == MODE_PROSE
    raw = text.strip()
    if not raw:
        return _reject("empty")
    if raw.startswith("/"):
        return _reject("slash-command")

    # Fail closed on credentials: drop the whole sample, never salvage. This
    # has to precede the steering short-circuit below, which returns text that
    # gets stored -- "stop using AKIA..." is steering-shaped and would
    # otherwise reach the prefs table unscanned.
    secret = redact.find_secret(raw)
    if secret is not None:
        return _reject(f"secret:{secret}")

    if detect_steering and len(raw) <= _STEERING_MAX_CHARS and _STEERING.search(raw):
        # A stated preference, not a style sample. Kept whole rather than
        # stripped to a body, but PII-scrubbed like everything else we store.
        return Verdict(keep=True, reason="steering", text=redact.scrub_pii(raw), is_steering=True)

    if len(raw) > max_chars:
        return _reject("too-long")

    for pattern in _TRACE_SIGNS:
        if pattern.search(raw):
            return _reject("stack-trace")
    if _LOG_LINE.search(raw):
        return _reject("log-output")
    for pattern in _DIFF_SIGNS:
        if pattern.search(raw):
            return _reject("diff")
    if not prose:
        for pattern in _EMAIL_QUOTE_SIGNS:
            if pattern.search(raw):
                return _reject("quoted-email")

    body, fence_share, quote_share = _strip_blocks(raw)
    if fence_share > FENCE_CHAR_LIMIT:
        return _reject("mostly-code-block")
    if quote_share > QUOTED_LINE_LIMIT:
        return _reject("mostly-quoted")
    if len(body) < MIN_CHARS:
        return _reject("too-short")

    if _STRUCTURED_OPEN.match(body) or (
        len(_STRUCTURED_KEYVALUE.findall(body)) >= _STRUCTURED_KEYVALUE_MIN
    ):
        return _reject("structured-blob")

    url_chars = sum(len(m.group(0)) for m in _URL_OR_PATH.finditer(body))
    if _ratio(url_chars, len(body)) > URL_CHAR_LIMIT:
        return _reject("mostly-urls")

    words = _WORD.findall(body)
    if not words:
        return _reject("no-prose")
    punct = len(_CODE_PUNCT.findall(body))
    identifiers = len(_IDENTIFIER.findall(body))
    punct_limit = PROSE_CODE_PUNCT_LIMIT if prose else CODE_PUNCT_LIMIT
    if _ratio(punct, len(body)) > punct_limit or _ratio(identifiers, len(words)) > 0.5:
        return _reject("code-like")

    if not prose and len(_SMART_TYPOGRAPHY.findall(body)) > SMART_TYPOGRAPHY_LIMIT:
        return _reject("smart-typography")

    return Verdict(keep=True, reason="ok", text=redact.scrub_pii(body))
