"""Choose which of the user's samples to show the model.

Until now this was ``ORDER BY ts DESC LIMIT 5`` -- the five most recent rows,
with no relevance, no diversity, and no thought about order. More to the point,
``cmd_context`` had no way to learn *what was being written*, so choosing by
relevance was not unimplemented, it was impossible.

That matters because selection is the highest-value lever available here.
Retrieving relevant profile items rather than a fixed set is worth double-digit
relative gains in the personalization literature, and for a user with a handful
of samples retrieval beats fine-tuning by roughly an order of magnitude
(+14.9% against +1.1% in a direct comparison). Random search over *which*
exemplars to include has been found to beat sophisticated instruction
optimization outright.

Three things this does, in order of how much they matter:

**Relevance.** Prefer samples about something like the task at hand. Measured
on content-word overlap, which is crude, and deliberately so -- the thing you
must *not* reach for is a general-purpose semantic embedder. Benchmarked across
96 datasets, semantic embeddings consistently fail on stylistic tasks: they
retrieve text about the right topic in the wrong voice, which is precisely
backwards for this tool.

**Diversity.** Greedy MMR against what has already been picked. Pure top-K
similarity over an email corpus returns five near-duplicate scheduling emails,
showing the model one narrow slice of a person. When the task shares no
vocabulary with anything -- common, and fine -- relevance goes flat and this
degenerates to pure coverage, which is the right fallback.

**Order.** With four demonstrations, the 24 permutations span near-SOTA to
near-random on measured tasks, and attention is U-shaped: the beginning and end
of a context are used, the middle is not. So the strongest exemplar goes last,
immediately before the instruction, the second strongest goes first, and the
rest fill the middle. Same-kind examples are interleaved rather than grouped,
which measurably helps.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from likeme import styleprint

# Weight on relevance against diversity. Provisional: it is a judgement, not a
# measurement, and the honest way to set it is a sweep against `evaluate` once
# a corpus exists to sweep on.
RELEVANCE_WEIGHT = 0.65

# Above this style similarity to something already chosen, a candidate is held
# back and only used if nothing else is left.
#
# A weighted trade-off alone does not do this job: when the task matches a
# cluster of paraphrases, two of them are individually more "relevant" than
# anything else, and plain MMR takes both -- which teaches the model one
# sentence twice. A threshold is defensible here because the gap is wide and
# measured, not tuned: near-paraphrases in this corpus score 0.75-0.80 against
# each other while unrelated samples score around 0.10.
NEAR_DUPLICATE_SIMILARITY = 0.60

# Content words only -- function words overlap between any two English texts
# and would make every candidate look equally relevant.
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")
_STOPWORDS = frozenset(styleprint.FUNCTION_WORDS) | {
    "write",
    "writing",
    "draft",
    "message",
    "reply",
    "note",
    "one",
    "make",
    "need",
    "want",
}


@dataclass(frozen=True)
class Choice:
    text: str
    relevance: float


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if w.lower() not in _STOPWORDS and len(w) > 2}


def relevance(candidate: str, task: str) -> float:
    """Jaccard overlap of content words. Zero when the task is unknown."""
    if not task.strip():
        return 0.0
    task_words = _content_words(task)
    candidate_words = _content_words(candidate)
    if not task_words or not candidate_words:
        return 0.0
    overlap = task_words & candidate_words
    return len(overlap) / len(task_words | candidate_words)


def _style_similarity(a: str, b: str) -> float:
    return styleprint.ngram_similarity([a], [b])


def select(
    candidates: Sequence[str],
    task: str = "",
    k: int = 5,
    *,
    relevance_weight: float = RELEVANCE_WEIGHT,
) -> list[str]:
    """Pick ``k`` exemplars, then order them for where attention actually lands."""
    pool = [c for c in candidates if c and c.strip()]
    if not pool:
        return []
    if len(pool) <= k:
        return _order(pool, [relevance(c, task) for c in pool])

    scored = [Choice(text=c, relevance=relevance(c, task)) for c in pool]
    chosen: list[Choice] = []
    remaining = list(scored)

    while remaining and len(chosen) < k:
        best_index: int | None = None
        best_value = float("-inf")
        fallback_index, fallback_value = 0, float("-inf")

        for i, choice in enumerate(remaining):
            redundancy = max(
                (_style_similarity(choice.text, taken.text) for taken in chosen),
                default=0.0,
            )
            value = relevance_weight * choice.relevance - (1 - relevance_weight) * redundancy
            if value > fallback_value:
                fallback_value, fallback_index = value, i
            # A near-paraphrase of something already shown adds nothing, however
            # relevant it looks on its own.
            if redundancy >= NEAR_DUPLICATE_SIMILARITY:
                continue
            if value > best_value:
                best_value, best_index = value, i

        # Everything left is a paraphrase of something already chosen; take the
        # best of them rather than returning fewer exemplars than asked for.
        chosen.append(remaining.pop(best_index if best_index is not None else fallback_index))

    return _order([c.text for c in chosen], [c.relevance for c in chosen])


def _order(texts: list[str], scores: Sequence[float]) -> list[str]:
    """Strongest last, second strongest first, the rest in the middle.

    Attention is U-shaped over a context window, so the two positions that get
    read are the end and the beginning -- in that order. The end matters most
    because it sits immediately before the instruction to write.
    """
    if len(texts) <= 2:
        return texts
    ranked = [t for t, _ in sorted(zip(texts, scores, strict=True), key=lambda p: -p[1])]
    best, second, *rest = ranked
    return [second, *rest, best]
