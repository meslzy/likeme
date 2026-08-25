"""64-bit SimHash over word trigrams, for near-duplicate rejection.

Exact repeats are caught by a UNIQUE constraint on a normalised hash. This
catches the rest, so that running "fix the tests" fifty times does not become
the defining trait of your writing voice.
"""

from __future__ import annotations

import hashlib
import re

_BITS = 64
_MASK = (1 << _BITS) - 1
_WS = re.compile(r"\s+")
_TRIVIA = re.compile(r"[^\w\s']+")

# Hamming distance at or below this counts as a near-duplicate.
#
# The conventional operating point is 3/64, but that is calibrated for long
# documents where a small edit moves few of the 64 bits. On ten-word prompts
# almost every bit is decided by a handful of trigrams, so the same edit moves
# far more of them. Measured on realistic prompts:
#
#   unrelated prompts   min 24, median 31
#   one-word variants   median 9, p90 17, max 20
#
# 12 sits in the gap: it catches the common variants while staying well clear
# of the closest genuinely distinct pair.
NEAR_DUPLICATE_DISTANCE = 12


def normalize(text: str) -> str:
    """Casefold, strip punctuation, collapse whitespace."""
    return _WS.sub(" ", _TRIVIA.sub(" ", text.casefold())).strip()


def norm_hash(text: str) -> str:
    return hashlib.blake2b(normalize(text).encode("utf-8"), digest_size=16).hexdigest()


def simhash(text: str) -> int:
    tokens = normalize(text).split()
    if not tokens:
        return 0
    # Trigrams keep word order significant; unigrams alone make anagrams
    # collide.
    span = 3
    grams = (
        [" ".join(tokens[i : i + span]) for i in range(len(tokens) - span + 1)]
        if len(tokens) >= span
        else [" ".join(tokens)]
    )

    vector = [0] * _BITS
    for gram in grams:
        digest = int.from_bytes(
            hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big"
        )
        for bit in range(_BITS):
            vector[bit] += 1 if (digest >> bit) & 1 else -1

    out = 0
    for bit in range(_BITS):
        if vector[bit] > 0:
            out |= 1 << bit
    return out


def hamming(left: int, right: int) -> int:
    return ((left ^ right) & _MASK).bit_count()


def to_signed(value: int) -> int:
    """SQLite INTEGER is signed 64-bit; fold the unsigned hash into range."""
    return value - (1 << _BITS) if value >= (1 << (_BITS - 1)) else value


def from_signed(value: int) -> int:
    return value + (1 << _BITS) if value < 0 else value
