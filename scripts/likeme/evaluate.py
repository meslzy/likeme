"""Score how much a draft sounds like the user, against calibrated baselines.

A raw similarity number is uninterpretable. Cosine 0.62 is meaningless unless
you also know what the user scores against *themselves* (the ceiling any
method could reach) and what they score against *somebody else* (the floor
below which the score is not evidence of anything). Reporting the bare number
is how a tool convinces itself it is working.

The calibration matters more than usual here because of what it exposed
elsewhere. Evaluated properly, four published inference-time personalization
methods scored 0.484-0.508 against a cross-author floor of 0.626 -- generated
text sat *further* from its target author than two random humans sit from each
other, a gap invisible to any uncalibrated metric. Expect likeme to be in that
territory too, and expect the ceiling to be well under 1.0.

Three things this deliberately does not do:

* **No LLM judge.** It disagrees with authorship measurement at |r| < 0.07 and
  will confidently declare a winner that no stylometric method can see. The
  README already says it: "not by asking a model whether it sounds like you --
  it will say yes."
* **No single score.** Two independent views are reported and allowed to
  disagree; disagreement is information, not a bug to average away.
* **No cross-register pooling.** Style imitation is measurably easier in
  structured registers (email, commit) than informal ones (chat), so a single
  aggregate number hides where the tool actually fails.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from likeme import styleprint

# Below this there is not enough text for a split-half ceiling to be stable,
# and a ceiling computed from noise is worse than no ceiling.
MIN_CALIBRATION_WORDS = 200
MIN_CALIBRATION_SAMPLES = 6

# Style drift is only claimed above this much older writing. Measured on
# four contrasting authors at ~100 words each, the comparison does not
# separate drift from noise -- see Drift.drifting. This is the neural
# authorship floor, the point where short-text methods start working.
MIN_DRIFT_WORDS = 500
# And then only on a clear margin, not any difference at all.
_DRIFT_MARGIN = 0.05


@dataclass
class Metric:
    """One view's reading, with the baselines that make it interpretable."""

    name: str
    score: float
    ceiling: float | None = None
    floor: float | None = None

    @property
    def verdict(self) -> str:
        """Where the score sits relative to the calibrated band."""
        if self.ceiling is None or self.floor is None:
            return "uncalibrated"
        if self.ceiling <= self.floor:
            return "uncalibrated"
        if self.score >= self.ceiling:
            return "at the ceiling"
        if self.score <= self.floor:
            return "below the floor"
        share = (self.score - self.floor) / (self.ceiling - self.floor)
        return f"{share:.0%} of the way from floor to ceiling"

    def as_dict(self) -> dict[str, object]:
        return {
            "metric": self.name,
            "score": round(self.score, 4),
            "ceiling": None if self.ceiling is None else round(self.ceiling, 4),
            "floor": None if self.floor is None else round(self.floor, 4),
            "verdict": self.verdict,
        }


@dataclass
class Report:
    register: str
    corpus_samples: int
    corpus_words: int
    metrics: list[Metric] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "register": self.register,
            "corpus_samples": self.corpus_samples,
            "corpus_words": self.corpus_words,
            "metrics": [m.as_dict() for m in self.metrics],
            "notes": self.notes,
            "agreement": self.agreement,
        }

    @property
    def agreement(self) -> str:
        """Whether the views agree, stated rather than averaged away."""
        calibrated = [m for m in self.metrics if m.ceiling is not None and m.floor is not None]
        if len(calibrated) < 2:
            return "not enough calibrated metrics to compare"
        spread = max(m.score for m in calibrated) - min(m.score for m in calibrated)
        if spread <= 0.10:
            return "views agree"
        return (
            f"views disagree by {spread:.2f} -- treat any single number here as a "
            "choice rather than a measurement"
        )


_VIEWS = (
    ("char-ngram", styleprint.ngram_similarity),
    ("function-word", styleprint.function_word_similarity),
)


Similarity = Callable[[Iterable[str], Iterable[str]], float]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _chunks(texts: Sequence[str], target_words: int) -> list[list[str]]:
    """Group texts into blocks of roughly ``target_words`` words each.

    Cosine against a pooled profile rises with the length of the thing being
    scored -- a five-paragraph draft simply shares more n-grams with the
    corpus than a one-line prompt does. So comparing a long draft's score to a
    ceiling built from single short samples is not a comparison, and it showed
    up exactly as you would expect: every draft came out "at the ceiling",
    including deliberately bad ones.

    Matching the length as well as the shape is what fixes it.
    """
    if target_words <= 0:
        return [[t] for t in texts]
    blocks: list[list[str]] = []
    current: list[str] = []
    count = 0
    for text in texts:
        current.append(text)
        count += styleprint.word_count([text])
        if count >= target_words:
            blocks.append(current)
            current, count = [], 0
    if current:
        blocks.append(current)
    return blocks


def _ceiling(samples: Sequence[str], similarity: Similarity, target_words: int) -> float | None:
    """How close genuine writing of the user's sits to the rest of their corpus.

    Leave-one-block-out: each held-out block is about as long as the draft
    being scored, and is compared against everything else. This is the honest
    upper bound -- no method can place a draft closer to the corpus than the
    user's own held-out writing sits.
    """
    if len(samples) < MIN_CALIBRATION_SAMPLES:
        return None
    blocks = _chunks(samples, target_words)
    if len(blocks) < 2:
        # Not enough text to hold anything out at this draft length.
        return None
    scores: list[float] = []
    for i, block in enumerate(blocks):
        rest = [t for j, other in enumerate(blocks) if j != i for t in other]
        scores.append(similarity(block, rest))
    return _mean(scores)


def _floor(
    others: Sequence[str], corpus: Sequence[str], similarity: Similarity, target_words: int
) -> float | None:
    """How close somebody else's writing of the same length sits to the corpus."""
    if not others:
        return None
    return _mean([similarity(block, corpus) for block in _chunks(others, target_words)])


def evaluate(
    draft: str,
    corpus: Sequence[str],
    *,
    register: str = "all",
    others: Sequence[str] = (),
) -> Report:
    """Score ``draft`` against the user's ``corpus``.

    ``others`` is text known not to be the user's -- another author, or the
    assistant's own earlier drafts. Without it the floor is unknown and every
    score is reported as uncalibrated, which is the truthful answer rather
    than a reassuring one.
    """
    report = Report(
        register=register,
        corpus_samples=len(corpus),
        corpus_words=styleprint.word_count(corpus),
    )

    if not draft.strip():
        report.notes.append("empty draft; nothing to score")
        return report
    if not corpus:
        report.notes.append("no corpus for this register; run /likeme:harvest")
        return report

    if report.corpus_words < MIN_CALIBRATION_WORDS:
        report.notes.append(
            f"{report.corpus_words} words is below the {MIN_CALIBRATION_WORDS}-word "
            "calibration floor; the ceiling and floor below are not stable"
        )
    if not others:
        report.notes.append(
            "no contrast text supplied, so there is no floor. A similarity with no "
            "floor cannot distinguish 'sounds like you' from 'sounds like English'."
        )

    # Calibrate at the draft's own length, not at the corpus's.
    draft_words = styleprint.word_count([draft])
    for name, similarity in _VIEWS:
        report.metrics.append(
            Metric(
                name=name,
                score=similarity([draft], corpus),
                ceiling=_ceiling(corpus, similarity, draft_words),
                floor=_floor(others, corpus, similarity, draft_words),
            )
        )
    return report


def self_check(corpus: Sequence[str], *, register: str = "all") -> Report:
    """Calibration only: what the ceiling and floor are for this corpus.

    Useful before there is anything to score, to answer "is there enough data
    here for a measurement to mean anything yet".
    """
    report = Report(
        register=register,
        corpus_samples=len(corpus),
        corpus_words=styleprint.word_count(corpus),
    )
    if len(corpus) < MIN_CALIBRATION_SAMPLES:
        report.notes.append(
            f"{len(corpus)} samples is below the {MIN_CALIBRATION_SAMPLES} needed for a "
            "leave-one-out ceiling"
        )
        return report
    # No draft to match, so calibrate at the length of a typical sample.
    typical = max(1, report.corpus_words // max(1, report.corpus_samples))
    for name, similarity in _VIEWS:
        report.metrics.append(Metric(name=name, score=_ceiling(corpus, similarity, typical) or 0.0))
    report.notes.append(
        "these are self-similarity ceilings, not scores for any draft: the most any "
        "method could achieve against this corpus"
    )
    return report


# --------------------------------------------------------------------------
# drift


@dataclass
class Drift:
    """Whether recent writing still looks like the older writing."""

    older_samples: int
    recent_samples: int
    similarity: float | None
    baseline: float | None
    first_person_older: float
    first_person_recent: float
    notes: list[str] = field(default_factory=list)

    style_comparable: bool = False

    @property
    def drifting(self) -> bool:
        """Only claimed when there is enough text for the claim to mean anything.

        Measured on four contrasting authors at ~100 words each, the
        style-similarity comparison does not separate drift from noise: the
        margins are a few hundredths and the ordering sometimes inverts,
        because a writer with inconsistent typos has *low* self-similarity and
        generic fluent English beats it. Reporting "you are drifting" from
        that would be inventing a finding.

        So below the word floor this stays False regardless of the numbers,
        and the first-person canary -- which does separate cleanly -- carries
        the signal instead.
        """
        if not self.style_comparable or self.similarity is None or self.baseline is None:
            return False
        return self.similarity < self.baseline - _DRIFT_MARGIN

    def as_dict(self) -> dict[str, object]:
        return {
            "older_samples": self.older_samples,
            "recent_samples": self.recent_samples,
            "similarity_to_older": None if self.similarity is None else round(self.similarity, 4),
            "expected": None if self.baseline is None else round(self.baseline, 4),
            "first_person_rate": {
                "older": round(self.first_person_older, 4),
                "recent": round(self.first_person_recent, 4),
            },
            "drifting": self.drifting,
            "style_comparable": self.style_comparable,
            "notes": self.notes,
        }


def drift(older: Sequence[str], recent: Sequence[str]) -> Drift:
    """Compare recent writing against the user's own earlier writing.

    Working with a writing assistant pulls people toward its register: measured
    in a controlled study, suggestions moved participants' style toward a
    Western-professional norm, and *they did not notice*, because the meaning
    they intended survived. A separate pre-registered study found people
    believed their edits had restored their own voice while measurement said
    otherwise.

    So self-report cannot be the check. This one compares the user against
    themselves over time, which needs no external standard and no judgement
    about what good writing is.
    """
    from likeme import metrics

    report = Drift(
        older_samples=len(older),
        recent_samples=len(recent),
        similarity=None,
        baseline=None,
        first_person_older=metrics.analyse(older, "older")
        .measures.get("first_person", metrics.Measure(0.0, 0, 0))
        .value,
        first_person_recent=metrics.analyse(recent, "recent")
        .measures.get("first_person", metrics.Measure(0.0, 0, 0))
        .value,
    )
    if len(older) < MIN_CALIBRATION_SAMPLES or len(recent) < 2:
        report.notes.append("not enough history yet to say whether anything has moved")
        return report

    older_words = styleprint.word_count(older)
    report.style_comparable = older_words >= MIN_DRIFT_WORDS
    if not report.style_comparable:
        report.notes.append(
            f"{older_words} words of history is below the {MIN_DRIFT_WORDS}-word floor "
            "for the style comparison, so the similarity below is reported but not "
            "acted on. The first-person rate is still worth reading."
        )
    report.similarity = styleprint.ngram_similarity(recent, older)
    # What the older corpus scores against itself when the held-out piece is
    # the same *total* size as the recent set. Per-sample blocks would be the
    # length confound again: `recent` is compared as one pooled profile, so
    # the baseline has to be pooled to the same extent or the comparison
    # measures sample size rather than voice.
    report.baseline = _ceiling(
        older, styleprint.ngram_similarity, max(1, styleprint.word_count(recent))
    )

    if report.drifting:
        report.notes.append(
            "recent writing sits further from your earlier writing than your earlier "
            "writing sits from itself. That is what assistant drift looks like, and it "
            "is not something you can spot by reading it back."
        )
    if report.first_person_older and report.first_person_recent < report.first_person_older * 0.6:
        report.notes.append(
            "first-person expression has dropped sharply. Polishing passes strip 'I' "
            "and raise formality while leaving the meaning intact."
        )
    return report
