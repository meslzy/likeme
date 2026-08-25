"""Tests for the measurement layer.

Every number in here reaches the model as a stated fact about the user, so a
wrong one is worse than a missing one: it is a confident instruction to write
in a way they do not. These tests exist because the whole feature set shipped
untested, and a measure that was structurally incapable of returning anything
but 100% survived for exactly that reason.
"""

from __future__ import annotations

from likeme import metrics

OXFORD = [
    "i bought apples, bananas, and pears",
    "we shipped the parser, the linter, and the formatter",
]
NO_OXFORD = [
    "i bought apples, bananas and pears",
    "we need a, b, c and d",
    "red, green or blue",
]


def _value(texts, key):
    return metrics.analyse(texts, "test").measures[key]


# --------------------------------------------------------------------------
# oxford comma


def test_oxford_comma_counts_lists_without_the_comma_as_candidates():
    """The denominator has to admit negative cases.

    The original candidate pattern required two `word,` groups immediately
    before the conjunction, which only a list that already has the serial
    comma can supply. Denominator and numerator matched the same substring, so
    the ratio was 1.0 for every user who had ever written a list at all.
    """
    measure = _value(NO_OXFORD, "oxford_comma")
    assert measure.d == 3, "all three are 3+ item lists and must be counted"
    assert measure.n == 0, "none of them uses a serial comma"
    assert measure.value == 0.0


def test_oxford_comma_detects_the_comma_when_present():
    measure = _value(OXFORD, "oxford_comma")
    assert measure.d == 2
    assert measure.n == 2
    assert measure.value == 1.0


def test_oxford_comma_is_a_real_ratio_on_mixed_input():
    measure = _value(OXFORD + NO_OXFORD, "oxford_comma")
    assert measure.d == 5
    assert measure.n == 2
    assert 0.0 < measure.value < 1.0, "a mixed corpus must not report 0% or 100%"


def test_two_item_lists_are_not_oxford_candidates():
    measure = _value(["just this and that", "ship it or drop it"], "oxford_comma")
    assert measure.d == 0, "a 2-item list offers no choice about a serial comma"


# --------------------------------------------------------------------------
# rates that render prints as percentages


def test_missing_apostrophes_is_per_message_not_per_occurrence():
    """Rendered as "% of captured samples", so it must not exceed 1.0.

    Counting occurrences over a message denominator let a single message with
    three dropped apostrophes report 300%.
    """
    measure = _value(["i dont think im ready and it wont work"], "missing_apostrophes")
    assert measure.n == 1
    assert measure.d == 1
    assert measure.value == 1.0


def test_every_rate_measure_stays_within_its_denominator():
    dense = [
        "i dont think im ready... and it wont work -- really",
        "PLZ FIX IT!!! why is it so slow??",
        "maybe we could probably ship it, i think, sort of",
    ]
    profile = metrics.analyse(dense, "cli-prompt")
    for key, measure in profile.measures.items():
        if key.endswith("_per_msg") or key.startswith("mean_"):
            continue  # genuinely unbounded counts, not proportions
        assert measure.n <= measure.d, f"{key}: {measure.n}/{measure.d} exceeds 1.0"


def test_contraction_rate_is_measured_over_opportunities():
    """Not per 1000 words, which would be confounded with message length."""
    measure = _value(["i dont think it is ready", "im sure that is fine"], "contraction_rate")
    assert measure.d == 4, "two contracted plus two expanded forms"
    assert measure.n == 2


# --------------------------------------------------------------------------
# artifact / voice separation


def test_artifact_flags_match_the_documented_split():
    profile = metrics.analyse(["plz fix it", "i dont think so"], "cli-prompt")
    artifacts = {"sentence_initial_caps", "terminal_punctuation", "missing_apostrophes"}
    for key, measure in profile.measures.items():
        assert measure.artifact is (key in artifacts), key


# --------------------------------------------------------------------------
# vocabulary


def test_vocabulary_requires_a_second_occurrence():
    """One occurrence is as likely a typo as it is vocabulary."""
    profile = metrics.analyse(["ship the parser now", "ship the parser again"], "test")
    assert "ship" in profile.vocabulary
    assert "parser" in profile.vocabulary
    assert "now" not in profile.vocabulary, "appears once"
    assert "again" not in profile.vocabulary, "appears once"


def test_vocabulary_is_absent_from_the_json_report():
    """metrics.json is a report, not a store; a word set would bloat it."""
    profile = metrics.analyse(["ship it", "ship it twice"], "test")
    assert "vocabulary" not in profile.as_dict()


# --------------------------------------------------------------------------
# degenerate input


def test_empty_corpus_produces_an_empty_profile_rather_than_dividing_by_zero():
    profile = metrics.analyse([], "test")
    assert profile.samples == 0
    assert profile.measures == {}


def test_blank_samples_are_dropped_before_measuring():
    profile = metrics.analyse(["", "   ", "a real sample here"], "test")
    assert profile.samples == 1


# --------------------------------------------------------------------------
# representative sentences
#
# These replace "average words per sentence: 11.4" in the prompt. Models
# follow a stated word count badly, and a stated *average* worse still, so the
# number is shown as real sentences of that shape instead.


def test_representative_sentences_sit_near_the_median_length():
    corpus = ["short one here.", "a b c d e f g h i j k l m n o p.", "this is a middling one."]
    picked = metrics.representative_sentences(corpus, k=1)
    assert picked == ["this is a middling one."]


def test_list_markers_do_not_leak_into_the_exemplar():
    """A numbered prompt with no terminal punctuation runs two items together.

    "...its fking default\n4." was being shown as one sentence, which reads as
    a formatting error rather than as the user's rhythm.
    """
    corpus = ["1. tbh the hardest is getting a good server\n2. u are right tbh."]
    picked = metrics.representative_sentences(corpus, k=2)
    assert all("\n" not in s for s in picked)
    assert not any(s.rstrip().endswith(("2.", "3.", "4.")) for s in picked)
    assert not any(s.startswith(("1.", "2.")) for s in picked)


def test_fragments_too_short_to_show_rhythm_are_dropped():
    assert metrics.representative_sentences(["ok.", "yes.", "no."]) == []


def test_representative_sentences_handles_an_empty_corpus():
    assert metrics.representative_sentences([]) == []
