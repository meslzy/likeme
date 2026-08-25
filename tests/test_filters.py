from __future__ import annotations

import pytest

from likeme import filters, redact

CLEAN = [
    "plz fix the login bug its been broken since friday",
    "basily i want the button smaller and move it to the right",
    "can you write a reply to sara about the meeting thanks",
    "i dont think we need the extra config, lets just ship it",
]


@pytest.mark.parametrize("text", CLEAN)
def test_ordinary_prompts_are_kept(text):
    verdict = filters.screen(text)
    assert verdict.keep, verdict.reason
    assert not verdict.is_steering


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("hi", "too-short"),
        ("/compact now please do it", "slash-command"),
        ("my key is sk-abcdefghijklmnopqrstuvwx1234 ok", "secret:openai"),
        ("token AKIAIOSFODNN7EXAMPLE is the one", "secret:aws-akid"),
        ('Traceback (most recent call last):\n  File "a.py", line 2, in <module>', "stack-trace"),
        ("diff --git a/x.py b/x.py\n@@ -1,2 +1,3 @@\n+import os", "diff"),
        ("2024-01-02 11:22 something happened\n2024-01-02 11:23 again now", "log-output"),
        ("-----Original Message-----\nFrom: bob\nplease advise", "quoted-email"),
    ],
)
def test_contaminated_input_is_rejected(text, reason):
    verdict = filters.screen(text)
    assert not verdict.keep
    assert verdict.reason == reason


def test_mostly_quoted_reply_is_rejected():
    text = "> can we move the meeting\n> to thursday\n> thanks\nsure that works"
    verdict = filters.screen(text)
    assert not verdict.keep
    assert verdict.reason == "mostly-quoted"


def test_fenced_code_dominant_is_rejected():
    text = "fix\n```python\ndef foo():\n    return 1\n\n\nx = 2\n```"
    verdict = filters.screen(text)
    assert not verdict.keep
    assert verdict.reason == "mostly-code-block"


@pytest.mark.parametrize(
    "text",
    ["make it shorter", "less formal plz", "stop using bullet points", "no emoji"],
)
def test_steering_instructions_are_routed_separately(text):
    verdict = filters.screen(text)
    assert verdict.keep
    assert verdict.is_steering, "steering instructions must not become style samples"


def test_pii_is_redacted_not_rejected():
    verdict = filters.screen("email me at bob@example.com when the deploy is done thanks")
    assert verdict.keep
    assert "bob@example.com" not in verdict.text
    assert "<email>" in verdict.text


def test_secret_drops_whole_sample_never_partial():
    """Fail closed: salvaging the clean half is where leaks come from."""
    verdict = filters.screen("here is the key sk-abcdefghijklmnopqrst1234 use it for the deploy")
    assert not verdict.keep
    assert verdict.text == ""


def test_length_cap_falls_back_to_backstop_when_uncalibrated():
    """A tiny cap on an empty corpus would reject everything forever."""
    assert filters.length_cap(None) == filters.MAX_CHARS
    assert filters.length_cap(0) == filters.MAX_CHARS
    assert filters.length_cap(50) >= 400


def test_high_entropy_token_is_caught_but_hashes_are_not():
    assert redact.find_secret("deploy commit a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0") is None
    assert redact.find_secret("use Xk9$mQ2vLp8ZrT4wNc7bYh3JdF6gSa5E as the value") is not None


def test_steering_text_is_scanned_for_secrets_before_it_is_kept():
    """The steering short-circuit returns text that gets stored verbatim.

    It used to return before the secret scan, so a steering-shaped prompt was
    the one path into the corpus that skipped credential detection entirely.
    """
    verdict = filters.screen("stop using sk-abcdefghijklmnopqrst1234 for the deploy")
    assert not verdict.keep
    assert verdict.reason.startswith("secret:")
    assert verdict.text == ""


def test_steering_text_is_pii_scrubbed_like_everything_else():
    verdict = filters.screen("stop using bob@example.com in the templates")
    assert verdict.keep
    assert verdict.is_steering
    assert "bob@example.com" not in verdict.text
    assert "<email>" in verdict.text


def test_steering_detection_is_off_for_harvested_prose():
    """ "drop the bullets" is a style instruction; as a commit message it is not."""
    verdict = filters.screen("drop the bullet list from the report", detect_steering=False)
    assert verdict.keep
    assert not verdict.is_steering


def test_prose_mode_accepts_ordinary_written_typography():
    """Curly quotes and em-dashes are a paste tell at a terminal, and are simply
    how written English looks in an email. The same rule cannot serve both."""
    para = (
        "I've asked the team \u2014 they think it's fine \u2014 but I'd like your view "
        "first. Sara's note said \u201cship it\u201d, though she hadn't seen the "
        "numbers\u2026 which changed things."
    )
    assert filters.screen(para, detect_steering=False).reason == "smart-typography"
    assert filters.screen(para, detect_steering=False, mode=filters.MODE_PROSE).keep


def test_prose_mode_still_rejects_code_and_secrets():
    """Relaxing typography must not relax the rules that matter."""
    code = "for (i = 0; i < n; i++) { total += weights[i] & mask; }"
    assert not filters.screen(code, detect_steering=False, mode=filters.MODE_PROSE).keep

    secret = "the deploy key is sk-abcdefghijklmnopqrst1234 keep it safe"  # noqa: S105
    verdict = filters.screen(secret, detect_steering=False, mode=filters.MODE_PROSE)
    assert not verdict.keep
    assert verdict.reason.startswith("secret:")


def test_capture_mode_is_the_default():
    """The hook must never accidentally get the permissive ruleset."""
    para = "she said \u201cyes\u201d \u2014 and then \u2014 nothing\u2026"
    assert filters.screen(para, detect_steering=False).reason == "smart-typography"
