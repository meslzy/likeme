"""Find samples that do not look like the rest of the corpus.

This is the honest replacement for an AI-text detector. Off-the-shelf
detectors are calibrated on a global human/machine prior, which is why they
misclassify most non-native English writing and collapse on short text. This
is calibrated on *the individual user*: a sample that is perfectly
capitalised, semicolon-using and serial-comma'd, sitting inside a corpus that
is 95% lowercase fragments, is very probably not something the user typed --
regardless of who or what wrote it.

Robust statistics (median + MAD) rather than mean + stdev, because the
contaminants we are hunting are exactly the points that would drag a mean.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_WORD = re.compile(r"[A-Za-z']+")
_SENTENCE = re.compile(r"[.!?]+")
_FORMAL_PUNCT = re.compile(r"[;:]")
_SMART = re.compile("[\u2018\u2019\u201c\u201d\u2013\u2014\u2026]")

# 0.6745 converts MAD to a standard-deviation-equivalent for normal data, so
# the resulting score reads on the usual z scale.
_MAD_TO_SIGMA = 0.6745
MIN_CORPUS = 40
DEFAULT_THRESHOLD = 3.5


@dataclass(frozen=True)
class Outlier:
    index: int
    score: float
    text: str


def _features(text: str) -> tuple[float, ...]:
    stripped = text.strip()
    if not stripped:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    words = _WORD.findall(stripped)
    n_words = len(words) or 1
    n_chars = len(stripped)
    return (
        float(len(stripped)),
        n_chars / n_words,
        float(len(_SENTENCE.findall(stripped))) / n_words,
        float(stripped[:1].isupper()),
        len(_FORMAL_PUNCT.findall(stripped)) / n_words,
        len(_SMART.findall(stripped)) / n_words,
    )


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _mad(values: Sequence[float], centre: float) -> float:
    return _median([abs(v - centre) for v in values])


def score_all(texts: Sequence[str], threshold: float = DEFAULT_THRESHOLD) -> list[Outlier]:
    """Return samples whose robust z-score exceeds ``threshold``.

    Returns nothing on a small corpus: with too few samples there is no stable
    centre to measure against, and flagging on noise is worse than not
    flagging at all.
    """
    if len(texts) < MIN_CORPUS:
        return []

    matrix = [_features(t) for t in texts]
    n_features = len(matrix[0])
    centres: list[float] = []
    scales: list[float] = []
    for j in range(n_features):
        column = [row[j] for row in matrix]
        centre = _median(column)
        mad = _mad(column, centre)
        centres.append(centre)
        # A zero MAD means the feature is constant; treat it as uninformative
        # rather than dividing by zero and declaring everything an outlier.
        scales.append(mad / _MAD_TO_SIGMA if mad > 0 else 0.0)

    found: list[Outlier] = []
    for i, row in enumerate(matrix):
        deviations = [
            abs(row[j] - centres[j]) / scales[j] for j in range(n_features) if scales[j] > 0
        ]
        if not deviations:
            continue
        # Max rather than mean: one wildly wrong feature is enough. Averaging
        # would let five normal features hide a sixth that is a dead giveaway.
        score = max(deviations)
        if score >= threshold:
            found.append(Outlier(index=i, score=score, text=texts[i]))
    found.sort(key=lambda o: o.score, reverse=True)
    return found
