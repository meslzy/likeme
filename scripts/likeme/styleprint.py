"""Stylometric fingerprints, stdlib only.

This is the measurement likeme did not have. Without it there is no way to
tell whether any change to the prompt made drafts sound more like the user or
less, and the README's advice -- "judge it by whether you edit the drafts less
over time" -- is the only feedback available.

Two independent views, because the literature is emphatic that a single style
metric decides its own answer. Measured across 50 authors and 1,000
generations, authorship-embedding similarity, an LLM judge and function-word
stylometry agreed with each other at |r| < 0.07: whichever one you ship
determines which method you conclude is best. So both of these are reported
separately and are allowed to disagree.

**Character n-grams.** The strongest known feature for short text, and robust
to the misspellings that dominate a corpus of typed prompts -- their power
comes from frequent recurring patterns, not from clean text.

Sapkota et al. (NAACL 2015) decomposed them by category and found affix and
punctuation n-grams carry nearly all the discriminative power, so this
originally counted only those two. Measured on four contrasting authors
(``tests/test_styleprint.py``) that restriction was clearly worse: 32%
leave-one-out attribution against 48% for the full set, at a chance rate of
25%. The likely reason is regime rather than a flaw in the paper -- their
result comes from feature selection over documents, and at the ~100 words per
author this tool actually has, discarding two thirds of the n-grams costs more
in sparsity than it gains in precision. So every n-gram is counted, tagged by
category so position is still distinguished.

That is a measurement overriding a citation, and the test is there so the
choice can be re-checked rather than believed.

**Function words.** The stable half of a voice. High-frequency, largely
unconscious, and the most topic-robust family there is -- which matters here
because likeme compares text across registers, where content words are
actively misleading. This is the vector Burrows's Delta runs on; ``metrics``
has excluded function words from the surfaced lexicon since the beginning and
promised them to "Delta-style verification" that did not exist until now.

Neither view is a detector, and neither is calibrated in absolute terms. A
cosine of 0.6 means nothing on its own -- see ``evaluate`` for why every score
is reported against a measured ceiling and floor instead.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

# 3 and 4 together: 3 catches inflection ("ing", "ed "), 4 catches short
# whole-word habits without drifting into topic vocabulary.
NGRAM_SIZES = (3, 4)

_WORD = re.compile(r"[A-Za-z']+")
_PUNCT = set(".,;:!?-—…'\"()[]{}/\\&*_`~<>|@#")

# The closed-class inventory. Deliberately not derived from the user's corpus:
# the point of function words is that they are the same set for everybody, so
# only the *frequencies* carry the signal.
FUNCTION_WORDS: tuple[str, ...] = tuple(
    """
    a about above after again against all am an and any are aren't as at be because been
    before being below between both but by can cannot could couldn't did didn't do does
    doesn't doing don't down during each few for from further had hadn't has hasn't have
    haven't having he her here hers herself him himself his how i i'd i'll i'm i've if in
    into is isn't it it's its itself just me more most my myself no nor not now of off on
    once only or other ought our ours ourselves out over own same shan't she should
    shouldn't so some such than that that's the their theirs them themselves then there
    these they this those through to too under until up very was wasn't we were weren't
    what when where which while who whom why will with won't would wouldn't you your
    yours yourself yourselves
    """.split()  # noqa: SIM905 - a wrapped block beats a 130-item literal
)
_FUNCTION_INDEX = {w: i for i, w in enumerate(FUNCTION_WORDS)}


def _is_punct_ngram(gram: str) -> bool:
    return any(c in _PUNCT for c in gram)


def ngram_profile(text: str, sizes: Sequence[int] = NGRAM_SIZES) -> Counter[str]:
    """Character n-grams, tagged by category.

    The tag matters: ``b:the`` (a word opening) and ``e:the`` (a word ending)
    are different habits and must not collide in the vector, and a punctuation
    n-gram is counted over the raw stream so that spacing around a mark
    ("word -- word" versus "word--word") is captured rather than normalised
    away.

    Case is folded throughout. Whether a word happened to begin a sentence is
    a function of position, not of the author.
    """
    profile: Counter[str] = Counter()
    lowered = text.lower()

    for size in sizes:
        for i in range(len(lowered) - size + 1):
            gram = lowered[i : i + size]
            profile[f"p:{gram}" if _is_punct_ngram(gram) else f"m:{gram}"] += 1

        # Affixes additionally, so a habit at a word boundary counts more than
        # the same letters appearing mid-word. A word must be longer than the
        # gram, or its prefix and suffix are the same token.
        for match in _WORD.finditer(lowered):
            word = match.group(0)
            if len(word) > size:
                profile[f"b:{word[:size]}"] += 1
                profile[f"e:{word[-size:]}"] += 1
    return profile


def function_word_profile(text: str) -> Counter[str]:
    """Relative frequencies of the closed-class inventory."""
    profile: Counter[str] = Counter()
    for match in _WORD.finditer(text.lower()):
        word = match.group(0)
        if word in _FUNCTION_INDEX:
            profile[word] += 1
    return profile


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    # Iterate the smaller side; the vectors are sparse and mostly disjoint.
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(count * large.get(key, 0) for key, count in small.items())
    if not dot:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b)


def _pool(texts: Iterable[str], fn: Callable[[str], Counter[str]]) -> Counter[str]:
    total: Counter[str] = Counter()
    for text in texts:
        total.update(fn(text))
    return total


def ngram_similarity(left: Iterable[str], right: Iterable[str]) -> float:
    """Cosine between the pooled affix/punctuation profiles of two corpora."""
    return _cosine(_pool(left, ngram_profile), _pool(right, ngram_profile))


def function_word_similarity(left: Iterable[str], right: Iterable[str]) -> float:
    """Cosine between pooled function-word frequencies.

    Pooled rather than per-sample: a single short message contains too few
    function words for its frequencies to mean anything, which is the same
    reason classical stylometry wants thousands of words per sample.
    """
    return _cosine(_pool(left, function_word_profile), _pool(right, function_word_profile))


def word_count(texts: Iterable[str]) -> int:
    return sum(len(_WORD.findall(t)) for t in texts)
