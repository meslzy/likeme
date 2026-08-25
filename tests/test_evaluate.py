"""Tests for the calibrated scoring layer.

The point of this layer is that a bare similarity number is not evidence. Most
of what is tested here is the calibration -- that the ceiling and floor are
comparable to the score, and that the report says "uncalibrated" rather than
inventing confidence when they are not.
"""

from __future__ import annotations

import pytest

from authors import ASSISTANT, TERSE_L2
from likeme import evaluate

# Longer than any single corpus sample, which is the case that exposed the
# length confound: a multi-paragraph draft shares more n-grams with a pooled
# corpus than a one-line prompt does, whatever wrote it.
VOICE_DRAFT = (
    "tbh the retry loop was the problem not the cache. it re-encoded the body every "
    "time round so a request that failed twice showed up wrapped in three layers of "
    "quoting. moved the encode call out of the loop.\n\n"
    "also dropped the config flag. nobody asked for it and its one more thing to "
    "document. value comes from env now which is where everyone was setting it."
)
ASSISTANT_DRAFT = (
    "I have refactored the retry mechanism to resolve the double-encoding issue. "
    "Previously, the request body was being re-encoded on every iteration of the "
    "retry loop. Consequently, a request that failed twice would ultimately arrive "
    "at the server wrapped in three distinct layers of quoting.\n\n"
    "Additionally, I have removed the supplementary configuration flag, as the "
    "value can be read directly from the environment."
)


def test_a_draft_in_the_users_voice_outscores_one_in_the_assistants():
    """The ranking the whole tool depends on."""
    mine = evaluate.evaluate(VOICE_DRAFT, TERSE_L2, others=ASSISTANT)
    theirs = evaluate.evaluate(ASSISTANT_DRAFT, TERSE_L2, others=ASSISTANT)
    for a, b in zip(mine.metrics, theirs.metrics, strict=True):
        assert a.name == b.name
        assert a.score > b.score, f"{a.name}: {a.score:.3f} !> {b.score:.3f}"


def test_calibration_is_length_matched_to_the_draft():
    """A long draft must not be compared against a ceiling built from one-liners.

    Before this, every draft scored "at the ceiling" -- including deliberately
    bad ones -- because the ceiling was one short sample against the corpus
    while the score was a five-paragraph draft against the same corpus.
    """
    short = evaluate.evaluate("moved the encode call out of the loop", TERSE_L2, others=ASSISTANT)
    long = evaluate.evaluate(VOICE_DRAFT, TERSE_L2, others=ASSISTANT)
    short_ceiling = short.metrics[0].ceiling
    long_ceiling = long.metrics[0].ceiling
    assert short_ceiling is not None
    assert long_ceiling is not None
    assert long_ceiling > short_ceiling, "a longer draft must get a higher ceiling"


def test_no_contrast_text_means_no_floor_and_says_so():
    report = evaluate.evaluate(VOICE_DRAFT, TERSE_L2)
    assert all(m.floor is None for m in report.metrics)
    assert all(m.verdict == "uncalibrated" for m in report.metrics)
    assert any("no floor" in note for note in report.notes)


def test_a_thin_corpus_is_flagged_rather_than_scored_confidently():
    report = evaluate.evaluate(VOICE_DRAFT, TERSE_L2[:3], others=ASSISTANT)
    assert any("calibration floor" in note for note in report.notes)


def test_an_inverted_band_reports_uncalibrated_rather_than_a_percentage():
    """floor above ceiling means the measurement failed, not that the draft did."""
    metric = evaluate.Metric(name="x", score=0.5, ceiling=0.3, floor=0.4)
    assert metric.verdict == "uncalibrated"


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.9, "at the ceiling"),
        (0.1, "below the floor"),
        (0.5, "50% of the way from floor to ceiling"),
    ],
)
def test_verdict_places_the_score_in_the_band(score, expected):
    assert evaluate.Metric(name="x", score=score, ceiling=0.8, floor=0.2).verdict == expected


def test_disagreement_between_views_is_reported_not_averaged():
    """Metric choice determines the conclusion, so the report must not hide it."""
    report = evaluate.Report(register="test", corpus_samples=10, corpus_words=300)
    report.metrics = [
        evaluate.Metric("a", score=0.20, ceiling=0.9, floor=0.1),
        evaluate.Metric("b", score=0.80, ceiling=0.9, floor=0.1),
    ]
    assert "disagree" in report.agreement

    report.metrics[1] = evaluate.Metric("b", score=0.22, ceiling=0.9, floor=0.1)
    assert report.agreement == "views agree"


def test_empty_draft_and_empty_corpus_are_handled():
    assert evaluate.evaluate("", TERSE_L2).metrics == []
    assert evaluate.evaluate(VOICE_DRAFT, []).metrics == []
    assert any("harvest" in n for n in evaluate.evaluate(VOICE_DRAFT, []).notes)


def test_self_check_reports_the_ceiling_without_a_draft():
    report = evaluate.self_check(TERSE_L2, register="cli-prompt")
    assert report.metrics
    assert all(0.0 < m.score < 1.0 for m in report.metrics)
    assert any("ceiling" in note for note in report.notes)


def test_self_check_refuses_on_too_few_samples():
    report = evaluate.self_check(TERSE_L2[:2])
    assert report.metrics == []
    assert report.notes


# --------------------------------------------------------------------------
# drift
#
# The drift this checks for is silent: in a controlled study AI suggestions
# moved participants toward a Western-professional register and they did not
# notice, and in a pre-registered study people believed post-editing had
# restored their voice while measurement disagreed. So the check compares the
# user against their own earlier writing rather than asking them.


def test_no_drift_when_recent_writing_is_the_same_voice():
    older, recent = TERSE_L2[:7], TERSE_L2[7:]
    assert not evaluate.drift(older, recent).drifting


def test_style_drift_is_not_claimed_below_the_word_floor():
    """The honest answer at this corpus size is "cannot tell".

    Measured on four contrasting authors at ~100 words each, the style
    comparison does not separate drift from noise -- margins are a few
    hundredths and the ordering sometimes inverts, because a writer with
    inconsistent typos has low self-similarity and generic fluent English
    beats it. Claiming drift from that would be inventing a finding.
    """
    report = evaluate.drift(TERSE_L2, ASSISTANT[:4])
    assert not report.style_comparable
    assert not report.drifting
    assert any("below the" in n and "floor" in n for n in report.notes)


def test_style_drift_is_claimed_once_there_is_enough_history():
    """Above the floor the comparison is acted on rather than only reported."""
    # x8 gets the older corpus past MIN_DRIFT_WORDS while keeping the voice.
    report = evaluate.drift(TERSE_L2 * 8, ASSISTANT[:4])
    assert report.style_comparable
    assert report.drifting
    assert any("further from your earlier writing" in n for n in report.notes)


def test_no_drift_claimed_for_the_same_voice_above_the_floor():
    report = evaluate.drift(TERSE_L2 * 8, TERSE_L2[7:])
    assert report.style_comparable
    assert not report.drifting


def test_first_person_collapse_is_flagged_separately():
    """A cheap canary: polishing strips 'I' while the meaning survives."""
    mine = ["i think we should ship it", "i dont like the config flag", "i moved my code over"]
    impersonal = ["the change was shipped", "the flag was removed"]
    report = evaluate.drift(mine * 3, impersonal)
    assert report.first_person_recent < report.first_person_older
    assert any("first-person" in n for n in report.notes)


def test_drift_refuses_on_too_little_history():
    report = evaluate.drift(TERSE_L2[:3], TERSE_L2[3:5])
    assert report.similarity is None
    assert not report.drifting
    assert any("not enough history" in n for n in report.notes)
