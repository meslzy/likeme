"""Tests for exemplar selection.

Selection used to be `ORDER BY ts DESC LIMIT 5`, and the CLI was never told
what was being written, so relevance was not merely unimplemented -- it was
impossible. These pin the three things that replaced it: relevance, diversity,
and where in the prompt each exemplar lands.
"""

from __future__ import annotations

from likeme import retrieve

CORPUS = [
    "Thanks for the patch. I merged it this morning and cut a release.",
    "Dropped the config flag, nobody asked for it.",
    "The retry loop was re-encoding the body every time round.",
    "Can you look at the parser fix today? It is blocking the release.",
    "I will be out Thursday, ping Omar if it is urgent.",
    "Timeout on the health check is too tight, bumping it.",
]


def test_the_most_relevant_exemplar_lands_last():
    """Last is the position immediately before the instruction to write.

    Attention over a context window is U-shaped: the beginning and end are
    used and the middle is not. Last matters most, so the strongest exemplar
    goes there.
    """
    chosen = retrieve.select(CORPUS, task="I am away on Thursday, tell them", k=5)
    assert "Thursday" in chosen[-1]


def test_relevance_actually_changes_the_selection():
    parser = retrieve.select(CORPUS, task="the parser fix and the release", k=5)
    away = retrieve.select(CORPUS, task="I am away on Thursday", k=5)
    assert parser[-1] != away[-1], "different tasks must not produce the same ordering"
    assert "parser" in parser[-1] or "release" in parser[-1]


def test_second_most_relevant_lands_first():
    chosen = retrieve.select(CORPUS, task="the parser fix and the release", k=5)
    assert len(chosen) == 5
    # Both high-relevance items occupy the two positions that get read.
    ends = chosen[0] + chosen[-1]
    assert "parser" in ends
    assert "release" in ends


def test_no_task_still_returns_a_diverse_selection():
    """Relevance goes flat, so this degenerates to coverage -- the right fallback."""
    chosen = retrieve.select(CORPUS, task="", k=3)
    assert len(chosen) == 3
    assert len(set(chosen)) == 3


def test_near_duplicates_are_not_all_selected():
    """Pure top-K similarity returns five near-identical samples.

    That shows the model one narrow slice of a person, which is exactly what
    the diversity term exists to prevent.
    """
    duplicates = [
        "Thanks for the patch, I merged it this morning.",
        "Thanks for the patch, I merged it this afternoon.",
        "Thanks for the patch, I merged it just now.",
        "Thanks for the patch, I merged it today.",
    ]
    distinct = ["I will be out Thursday, ping Omar if it is urgent."]
    chosen = retrieve.select(duplicates + distinct, task="thanks for the patch merged", k=2)
    assert distinct[0] in chosen, "the diverse sample must survive a field of duplicates"


def test_selection_is_capped_and_never_invents_text():
    chosen = retrieve.select(CORPUS, task="release", k=3)
    assert len(chosen) == 3
    assert all(c in CORPUS for c in chosen)


def test_small_pools_are_returned_whole():
    small = CORPUS[:2]
    assert sorted(retrieve.select(small, task="anything", k=5)) == sorted(small)


def test_empty_and_blank_input():
    assert retrieve.select([], task="x", k=5) == []
    assert retrieve.select(["", "   "], task="x", k=5) == []


def test_relevance_ignores_function_words():
    """Otherwise every candidate looks equally relevant to every task."""
    assert retrieve.relevance("the and of it is that", "the and of it is that") == 0.0


def test_relevance_is_zero_without_a_task():
    assert retrieve.relevance("anything at all here", "") == 0.0


def test_relevance_rises_with_shared_content_words():
    task = "the parser and the release"
    on_topic = retrieve.relevance("the parser fix is blocking the release", task)
    off_topic = retrieve.relevance("I will be out Thursday, ping Omar", task)
    assert on_topic > off_topic
