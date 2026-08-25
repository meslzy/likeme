"""Does the fingerprint actually tell authors apart?

A style metric that cannot discriminate is worse than none: it produces a
number that looks like evidence. So the central test here is an attribution
task rather than a set of assertions about internals.

Four deliberately contrasting authors, ~100 words each -- roughly the scale
likeme really operates at, not the thousands of words classical stylometry
assumes. The thresholds are set where measurement put them, and they are
modest on purpose: at this corpus size the signal is real but weak, which is
exactly what the sample-size literature predicts and what `evaluate` warns
about in its notes.
"""

from __future__ import annotations

from collections import Counter

import pytest

from authors import AUTHORS, FORMAL, TERSE_L2
from likeme import styleprint

VIEWS = {
    "char-ngram": styleprint.ngram_similarity,
    "function-word": styleprint.function_word_similarity,
}


def _attribution_rate(similarity) -> float:
    """Leave-one-out: is each sample closest to its own author's corpus?"""
    correct = total = 0
    for name, texts in AUTHORS.items():
        others = [v for k, v in AUTHORS.items() if k != name]
        for i, text in enumerate(texts):
            own = similarity([text], texts[:i] + texts[i + 1 :])
            best_other = max(similarity([text], other) for other in others)
            correct += own > best_other
            total += 1
    return correct / total


CHANCE = 1 / len(AUTHORS)


@pytest.mark.parametrize("view", sorted(VIEWS))
def test_each_view_beats_chance_at_attribution(view):
    """The floor test. Below this the metric is decoration."""
    rate = _attribution_rate(VIEWS[view])
    assert rate > CHANCE * 1.5, f"{view} attributed {rate:.0%}, chance is {CHANCE:.0%}"


def test_char_ngrams_beat_the_affix_only_restriction():
    """Pins the measurement that overrode the citation.

    Sapkota et al. found affix and punctuation n-grams carry nearly all the
    discriminative power, and this module originally counted only those. At
    the ~100 words per author likeme actually has, that was measurably worse
    -- sparsity costs more than precision gains. If a future change
    reinstates the restriction, this fails.
    """
    full = _attribution_rate(styleprint.ngram_similarity)

    def affix_only(left, right):
        def keep(text):
            return Counter(
                {k: v for k, v in styleprint.ngram_profile(text).items() if not k.startswith("m:")}
            )

        pooled_left, pooled_right = Counter(), Counter()
        for t in left:
            pooled_left.update(keep(t))
        for t in right:
            pooled_right.update(keep(t))
        return styleprint._cosine(pooled_left, pooled_right)

    assert full > _attribution_rate(affix_only)


# Pairs far enough apart in style that a ~50-word half is enough to separate
# them. The user versus the assistant is the pairing likeme actually turns on.
DISTANT_PAIRS = [
    ("terse_l2", "assistant"),
    ("terse_l2", "formal"),
    ("dev_chat", "formal"),
]

# Pairs this much data cannot separate, kept as an explicit finding rather
# than quietly excluded. Both members of each pair are fluent, formal-ish
# English; what separates them is diction, which needs more text than this.
CLOSE_PAIRS = [("formal", "assistant")]


def _separates(similarity, name: str, other: str) -> bool:
    """Does this view place the author nearer themselves than the other?

    Both sides pool the same amount of text. Comparing half a corpus against
    half, versus a *whole* other corpus, is not a comparison: cosine rises
    with pool size on both sides, so the larger pairing wins regardless of
    authorship. The same mistake was in evaluate._ceiling and made every draft
    appear to beat the ceiling.
    """
    own = similarity(AUTHORS[name][::2], AUTHORS[name][1::2])
    against = similarity(AUTHORS[name][::2], AUTHORS[other][1::2])
    return own > against


@pytest.mark.parametrize(("name", "other"), DISTANT_PAIRS)
def test_the_ensemble_separates_distant_authors(name, other):
    """An ensemble claim, because that is what the evidence supports.

    Neither view separates every pair on its own: the function-word view goes
    unstable on very short messages (dev_chat halves hold barely a dozen
    function words), and the n-gram view is the weaker of the two on longer
    formal prose. Requiring both to agree would be asserting something the
    data does not support; requiring neither would assert nothing. So the
    claim is the one `evaluate` actually makes -- together they discriminate.
    """
    assert any(_separates(fn, name, other) for fn in VIEWS.values()), (
        f"no view separated {name} from {other}"
    )


@pytest.mark.parametrize(("name", "other"), CLOSE_PAIRS)
def test_stylistically_close_authors_do_not_separate_at_this_scale(name, other):
    """A documented limitation, not a bug to tune away.

    At ~50 words a side, two fluent formal English writers are not
    distinguishable by either view. This is what the sample-size literature
    predicts, and it is why `evaluate` refuses to report a bare number and
    warns below its calibration floor. If a future change makes this pass,
    the metric got genuinely better and the test should be promoted.
    """
    separated = 0
    for similarity in VIEWS.values():
        own = similarity(AUTHORS[name][::2], AUTHORS[name][1::2])
        against = similarity(AUTHORS[name][::2], AUTHORS[other][1::2])
        separated += own > against
    assert separated < len(VIEWS), (
        "close authors now separate on every view -- the metric improved, "
        "so move this pair into DISTANT_PAIRS"
    )


@pytest.mark.parametrize("view", sorted(VIEWS))
def test_the_user_is_measurably_unlike_the_assistant(view):
    """The comparison the whole tool turns on, and the one pairing strong
    enough that every view must get it right on its own."""
    assert _separates(VIEWS[view], "terse_l2", "assistant")


# --------------------------------------------------------------------------
# properties


def test_similarity_is_symmetric_and_bounded():
    for similarity in VIEWS.values():
        forward = similarity(TERSE_L2, FORMAL)
        assert similarity(FORMAL, TERSE_L2) == pytest.approx(forward)
        assert 0.0 <= forward <= 1.0


def test_identical_corpora_score_one():
    for similarity in VIEWS.values():
        assert similarity(TERSE_L2, TERSE_L2) == pytest.approx(1.0)


def test_empty_input_scores_zero_rather_than_raising():
    for similarity in VIEWS.values():
        assert similarity([], TERSE_L2) == 0.0
        assert similarity(TERSE_L2, [""]) == 0.0


def test_ngram_profile_distinguishes_word_start_from_word_end():
    """`b:` and `e:` must not collide, or opening and closing habits merge."""
    profile = styleprint.ngram_profile("theory lathe")
    assert profile["b:the"] >= 1, "theory opens with 'the'"
    assert profile["e:the"] >= 1, "lathe closes with 'the'"


def test_words_no_longer_than_the_gram_have_no_affix():
    """Otherwise a 3-letter word counts as both its own prefix and suffix."""
    profile = styleprint.ngram_profile("the")
    assert profile["b:the"] == 0
    assert profile["e:the"] == 0


def test_punctuation_spacing_is_captured():
    tight = styleprint.ngram_profile("one--two")
    spaced = styleprint.ngram_profile("one -- two")
    assert tight != spaced


def test_function_words_ignore_topic_vocabulary():
    """The property that makes this view survive a register change."""
    a = styleprint.function_word_profile("I would not have done it that way")
    b = styleprint.function_word_profile("I would not have shipped it that way")
    assert a == b
