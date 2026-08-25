"""Tests for turning git history into writing samples.

Git history is the best corpus already on disk, and most of what is in it was
not written by the user. Everything here is about telling those apart.
"""

from __future__ import annotations

import pytest

from likeme import gitlog

NUL = chr(0)


@pytest.mark.parametrize(
    "subject",
    [
        "Merge branch 'main' into feature/parser",
        "Merge pull request #42 from acme/fix-thing",
        "Merge remote-tracking branch 'origin/main'",
        'Revert "add the config flag"',
        "fixup! tighten the parser",
        "squash! tighten the parser",
        "Bump lodash from 4.17.20 to 4.17.21",
        "Initial commit",
        "Update README.md",
    ],
)
def test_generated_subjects_are_dropped(subject):
    """Git and GitHub wrote these. Measuring them measures a tool, not a person."""
    assert gitlog.clean_subject(subject) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("feat: add the retry loop", "add the retry loop"),
        ("fix(api): stop double-encoding the body", "stop double-encoding the body"),
        ("chore(deps)!: drop python 3.10", "drop python 3.10"),
        ("REFACTOR: pull the parser apart", "pull the parser apart"),
        ("wip: still thinking about this", "still thinking about this"),
    ],
)
def test_conventional_prefixes_are_stripped(raw, expected):
    """A linter's schema, not a habit.

    Left in, every sample appears to open with `feat` or `fix`, and the
    "words they habitually open with" measurement becomes a description of
    the commit convention rather than of the author.
    """
    assert gitlog.clean_subject(raw) == expected


def test_ordinary_subjects_survive_untouched():
    assert gitlog.clean_subject("drop the feature flag") == "drop the feature flag"
    assert gitlog.clean_subject("Revert the parser to the old behaviour") != ""


def test_subject_that_is_only_a_prefix_is_dropped():
    assert gitlog.clean_subject("chore:") == ""


def test_trailers_are_stripped():
    body = (
        "The parser was double-encoding the body on retry.\n"
        "\n"
        "Co-authored-by: Sara <sara@example.com>\n"
        "Signed-off-by: Mohammed <me@example.com>\n"
        "Fixes: #412\n"
    )
    assert gitlog.clean_body(body) == "The parser was double-encoding the body on retry."


def test_trailer_stripping_keeps_prose_that_contains_a_colon():
    body = "One problem: the retry loop never backed off.\n\nSigned-off-by: M <m@e.com>\n"
    cleaned = gitlog.clean_body(body)
    assert cleaned.startswith("One problem: the retry loop never backed off.")
    assert "Signed-off-by" not in cleaned


def test_bare_url_lines_are_removed():
    body = "See the upstream discussion.\n\nhttps://example.com/a/very/long/issue/link/1234\n"
    cleaned = gitlog.clean_body(body)
    assert "https://" not in cleaned
    assert "See the upstream discussion." in cleaned


@pytest.mark.parametrize(
    "author",
    [
        "dependabot[bot]",
        "49699333+dependabot[bot]@users.noreply.github.com",
        "github-actions@github.com",
        "renovate[bot]",
    ],
)
def test_bot_authors_are_recognised(author):
    assert gitlog.is_bot(author)


def test_real_authors_are_not_mistaken_for_bots():
    for author in ("me@example.com", "Mohammed Albalawi", "robert@example.com"):
        assert not gitlog.is_bot(author)


def test_parse_log_splits_subject_from_body():
    raw = NUL.join(
        [
            "fix(api): stop double-encoding\n\nThe retry path re-encoded the body.\n",
            "add the changelog\n",
            "Merge branch 'main'\n",
        ]
    )
    commits, _ = gitlog.parse_log(raw)
    assert [c.subject for c in commits] == ["stop double-encoding", "add the changelog"]
    assert commits[0].body == "The retry path re-encoded the body."
    assert commits[1].body == ""


def test_parse_log_keeps_a_commit_whose_subject_was_generated_but_body_is_prose():
    """The body is still the user's writing even when git wrote the subject."""
    raw = 'Revert "add the flag"\n\nThis broke the nightly build, so I put it back.\n'
    commits, _ = gitlog.parse_log(raw)
    assert len(commits) == 1
    assert commits[0].subject == ""
    assert "nightly build" in commits[0].body


# --------------------------------------------------------------------------
# agent-written commits
#
# The important filter here. Most commit messages written since 2023 are
# drafted by a coding agent, so harvesting git history uncritically trains
# likeme on the assistant's voice -- precisely the voice it exists to avoid.

CLAUDE_COMMIT = """stop double-encoding the body on retry

The retry path re-encoded the body every time round.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
"""


@pytest.mark.parametrize(
    "message",
    [
        CLAUDE_COMMIT,
        "fix the thing\n\nCo-authored-by: Copilot <copilot@github.com>",
        "add retries\n\n\U0001f916 Generated with [Claude Code](https://claude.com/claude-code)",
        "tidy up\n\nGenerated with [Claude Code]",
        "refactor\n\nCo-Authored-By: Cursor <c@example.com>",
        "aider: refactor the parser",
    ],
)
def test_agent_written_commits_are_detected(message):
    assert gitlog.is_ai_authored(message)


def test_human_commits_with_a_human_coauthor_are_kept():
    """Pair programming is not agent authorship."""
    assert not gitlog.is_ai_authored("drop the flag\n\nCo-authored-by: Sara <sara@example.com>")


def test_agent_written_commits_are_dropped_by_parse_log():
    raw = NUL.join([CLAUDE_COMMIT, "drop the extra config flag\n"])
    commits, dropped = gitlog.parse_log(raw)
    assert dropped == 1
    assert [c.subject for c in commits] == ["drop the extra config flag"]


def test_detection_runs_before_trailers_are_stripped():
    """The regression that motivated the ordering.

    strip_trailers deletes Co-authored-by lines, which is exactly where the
    signature lives. Cleaning first destroys the evidence, and the commit is
    then indistinguishable from something the user wrote.
    """
    assert "anthropic" not in gitlog.clean_body(CLAUDE_COMMIT)
    commits, dropped = gitlog.parse_log(CLAUDE_COMMIT)
    assert dropped == 1
    assert commits == []


def test_agent_commits_can_be_kept_deliberately():
    commits, dropped = gitlog.parse_log(CLAUDE_COMMIT, allow_ai=True)
    assert dropped == 0
    assert len(commits) == 1
