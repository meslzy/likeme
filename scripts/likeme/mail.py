"""Recover the user's own words from a mail-shaped file.

Cold path only -- never imported by ``capture.py``.

The filter that guards the capture hook rejects anything carrying ``From:`` or
``To:`` headers, and anything with an ``On ... wrote:`` attribution line. That
is correct for a terminal prompt, where such text can only be a paste. Applied
to ``/likeme:harvest <dir> --register email`` it rejects every ``.eml`` file
there is, which is precisely the register the corpus is most starved of.

So mail is unwrapped rather than screened out. Three passes, each removing
something that is provably not the user's writing:

1. Headers, via the stdlib ``email`` parser -- structured metadata, not prose.
2. The quoted reply chain, via ``quotequail`` -- somebody else's words, and
   including them would teach the profile to write like the sender.
3. The attribution line and signature block, which quotequail leaves attached
   to the author's half.

``quotequail`` is optional. Without it the regex fallback handles the common
shapes; it is worse on unusual clients, which is a better failure than
importing nothing.
"""

from __future__ import annotations

import re
from email import message_from_string
from email.message import Message

# "On Mon, 3 Aug 2026 at 09:14, Sara <s@example.com> wrote:" and its many
# client-specific spellings. Anchored and length-bounded so it cannot eat a
# real sentence that happens to begin with "On".
_ATTRIBUTION = re.compile(r"(?m)^\s*On\b.{3,200}?\bwrote:\s*$")
_FORWARD_MARKER = re.compile(
    r"(?m)^\s*-{2,}\s*(?:Original Message|Forwarded message)\s*-{2,}", re.I
)
# The RFC 3676 signature separator, plus the looser forms clients emit.
_SIGNATURE = re.compile(r"(?m)^--\s*$|^_{10,}\s*$|^\s*Sent from my \w+")
_QUOTED_LINE = re.compile(r"(?m)^\s*>.*$")
_HEADER_BLOCK = re.compile(r"(?im)^(?:From|To|Cc|Bcc|Subject|Date|Sent|Reply-To|Message-ID):\s")


def looks_like_mail(text: str) -> bool:
    """True when the text carries mail structure worth unwrapping."""
    return bool(
        _HEADER_BLOCK.search(text) or _ATTRIBUTION.search(text) or _FORWARD_MARKER.search(text)
    )


def _plain_body(message: Message) -> str:
    """The first text/plain part, ignoring attachments and HTML alternatives."""
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                payload = part.get_payload(decode=True)
                if payload is None:
                    continue
                charset = part.get_content_charset() or "utf-8"
                return payload.decode(charset, errors="replace")
        return ""
    payload = message.get_payload(decode=True)
    if payload is None:
        return str(message.get_payload())
    charset = message.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def _strip_headers(text: str) -> str:
    if not _HEADER_BLOCK.search(text):
        return text
    try:
        body = _plain_body(message_from_string(text))
    except Exception:
        # A malformed .eml is not worth a traceback; fall through to the raw
        # text and let the quote stripping below do what it can.
        return text
    return body or text


def _strip_quoted(text: str) -> str:
    try:
        import quotequail
    except ImportError:
        return _QUOTED_LINE.sub("", text)
    try:
        segments = quotequail.quote(text)
    except Exception:
        return _QUOTED_LINE.sub("", text)
    own = "".join(segment for keep, segment in segments if keep)
    # quotequail is conservative: if it cannot find a split it returns the
    # whole message as the author's. Falling back to the raw text in that case
    # is the same thing, so only the empty result needs guarding.
    return own or text


def _cut_at(text: str, pattern: re.Pattern[str]) -> str:
    match = pattern.search(text)
    return text[: match.start()] if match else text


def extract_own_text(raw: str) -> str:
    """Return only the portion of a mail-shaped document the user wrote."""
    body = _strip_headers(raw)
    body = _cut_at(body, _FORWARD_MARKER)
    body = _strip_quoted(body)
    # Attribution and signature are cut last: quotequail leaves the "On ...
    # wrote:" line attached to the author's half, where it reads as their
    # prose and would be measured as such.
    body = _cut_at(body, _ATTRIBUTION)
    body = _cut_at(body, _SIGNATURE)
    return body.strip()
