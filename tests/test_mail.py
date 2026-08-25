"""Tests for recovering the user's own words from mail.

The capture filter rejects mail outright -- correctly, since at a terminal it
could only be a paste. Applied to an import of sent mail that rule rejected
100% of the corpus, so these tests pin the unwrapping that replaces it.
"""

from __future__ import annotations

import builtins

import pytest

from likeme import filters, mail

EML = """From: Mohammed <me@example.com>
To: Sara <sara@example.com>
Subject: Re: parser fix
Date: Mon, 3 Aug 2026 09:40:00 +0300
Content-Type: text/plain; charset="utf-8"

Thanks for the patch. I merged it this morning and cut a release.

I don't love the extra config flag. Can we drop it and read the value from
the environment instead?

On Mon, Aug 3, 2026 at 9:14 AM Sara <sara@example.com> wrote:
> Any chance you can look at the parser fix today?
> It is blocking the release.

--
Mohammed
"""


def test_raw_eml_is_rejected_by_the_capture_filter():
    """The bug this module exists to fix, pinned so it cannot come back."""
    assert filters.screen(EML, detect_steering=False).reason == "quoted-email"


def test_unwrapped_mail_survives_the_prose_filter():
    own = mail.extract_own_text(EML)
    for para in [p for p in own.split("\n\n") if p.strip()]:
        verdict = filters.screen(para, detect_steering=False, mode=filters.MODE_PROSE)
        assert verdict.keep, f"{para!r} -> {verdict.reason}"


def test_headers_are_removed():
    own = mail.extract_own_text(EML)
    for header in ("From:", "To:", "Subject:", "Content-Type:"):
        assert header not in own


def test_the_other_persons_words_are_removed():
    """Quoted text is the sender's voice; measuring it would teach the wrong one."""
    own = mail.extract_own_text(EML)
    assert "blocking the release" not in own
    assert "Any chance you can look" not in own


def test_attribution_line_is_removed():
    """quotequail leaves it attached to the author's half, where it reads as prose."""
    own = mail.extract_own_text(EML)
    assert "wrote:" not in own
    assert "On Mon" not in own


def test_signature_is_removed():
    own = mail.extract_own_text(EML)
    assert not own.rstrip().endswith("Mohammed")


def test_the_authors_own_prose_is_kept_whole():
    own = mail.extract_own_text(EML)
    assert "Thanks for the patch. I merged it this morning and cut a release." in own
    assert "read the value from" in own


def test_plain_text_without_mail_structure_is_untouched():
    plain = "Just a note about the release.\n\nNothing mail-shaped here."
    assert not mail.looks_like_mail(plain)
    assert mail.extract_own_text(plain) == plain


def test_looks_like_mail_detects_the_shapes_we_unwrap():
    assert mail.looks_like_mail("From: a@b.com\n\nhello there friend")
    assert mail.looks_like_mail("hi\n\nOn Mon, 3 Aug 2026, Sara wrote:\n> yes")
    assert mail.looks_like_mail("hi\n\n---- Original Message ----\nstuff")


def test_forwarded_chain_is_cut():
    text = "My own note about it.\n\n---- Original Message ----\nFrom: someone\nTheir words."
    own = mail.extract_own_text(text)
    assert "My own note about it." in own
    assert "Their words." not in own


def test_falls_back_to_regex_when_quotequail_is_missing(monkeypatch):
    """The dependency is optional, so the degraded path has to work too."""
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "quotequail":
            msg = "blocked for test"
            raise ImportError(msg)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    own = mail.extract_own_text(EML)
    assert "Thanks for the patch." in own
    assert "blocking the release" not in own, "quoted lines must still be stripped"
    assert "wrote:" not in own


@pytest.mark.parametrize("suffix", ["", "\n", "\r\n"])
def test_line_endings_do_not_change_the_result(suffix):
    own = mail.extract_own_text(EML.replace("\n", suffix or "\n"))
    assert "Thanks for the patch." in own
