"""Turn git history into writing samples.

Git history is the best corpus a developer already has: real prose, in a real
register, written by them, sitting on disk for free. It is also full of text
they did not write, and text that is convention rather than voice. Both are
poison to a style profile, and neither is obvious from the raw log.

What gets removed, and why each one matters:

* **Merge, revert, fixup and squash subjects.** Git wrote those, not the user.
  "Merge branch 'main' into feature/x" would otherwise be measured as their
  sentence structure.
* **Bot authors.** dependabot commits under a name matching the user's is
  rare, but a shared CI account is not.
* **Conventional-commit prefixes.** ``feat(api):`` is a schema imposed by a
  linter. Left in, it dominates the "words they habitually open with"
  measurement -- every sample appears to start with `feat` or `fix`, which
  says nothing about how the person writes.
* **Trailers.** ``Co-authored-by:``, ``Signed-off-by:`` and friends are
  machine-generated key-value lines, and ``structured-blob`` in the filter
  would reject an otherwise good body for containing three of them.

Subject and body are returned separately because they are different registers.
A subject is a terse imperative fragment; a body is prose with paragraphs.
Pooling them produces a mean sentence length that describes neither.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

GIT_TIMEOUT = 30
DEFAULT_LIMIT = 2000

# Subjects that git or a tool generated. Anchored: a commit legitimately
# about revert handling should not be dropped for saying "revert" later on.
_GENERATED_SUBJECT = re.compile(
    r"""(?ix)
    ^(?:
        Merge\s+(?:branch|pull\s+request|remote-tracking|tag|commit)\b
      | Revert\s+"
      | (?:fixup|squash)!\s
      | Bump\s+\S+\s+from\s+\S+\s+to\s+\S+
      | Initial\s+commit\s*$
      | Update\s+\S+\s*$
    )
    """
)

# feat: / fix(api)!: / chore(deps):
_CONVENTIONAL_PREFIX = re.compile(
    r"""(?ix)
    ^(?:feat|fix|chore|docs|style|refactor|perf|test|build|ci|revert|wip)
    (?:\([^)]{0,40}\))?
    !?:\s*
    """
)

# A trailing block of "Key: value" lines, which is what git calls a trailer.
_TRAILER_LINE = re.compile(
    r"""(?ix)
    ^(?:
        Co-authored-by | Signed-off-by | Reviewed-by | Acked-by | Tested-by
      | Reported-by | Suggested-by | Helped-by | Cc | Closes | Fixes | Refs
      | Resolves | Change-Id | BREAKING[-\ ]CHANGE | Reviewed-on
    )\s*:\s
    """
)

_BOT_AUTHOR = re.compile(
    r"(?i)\[bot\]|\bbot@|noreply|dependabot|renovate|github-actions|semantic-release"
)

_URL_ONLY_LINE = re.compile(r"(?m)^\s*https?://\S+\s*$")

# Commit messages written by an assistant rather than by the user.
#
# This is the single most important filter in this module, and it did not use
# to exist. Most commit messages written since 2023 are drafted by a coding
# agent, so harvesting git history uncritically teaches likeme to imitate the
# assistant -- the exact voice the whole tool exists to avoid.
#
# The saving grace is that the major agents identify themselves, so this is a
# precise test rather than a guess. It must run BEFORE ``strip_trailers``,
# which deletes exactly these lines.
_AI_AUTHORED = re.compile(
    r"""(?ix)
    noreply@anthropic\.com
  | Co-?Authored-?By:\s*(?:Claude|Copilot|Cursor|Codex|Devin|aider|Gemini|Junie)\b
  | Generated\s+with\s+\[?(?:Claude\s+Code|opencode|Cursor)
  | \U0001F916\s*Generated\s+with
  | copilot@(?:github|users\.noreply\.github)\.com
  | Generated\s+by\s+(?:Codeium|Windsurf|Devin|Aider)
  | ^\s*aider:\s
    """
)


def is_ai_authored(message: str) -> bool:
    """True when a coding agent signed this commit.

    Only catches agents that identify themselves. An untagged message drafted
    by a model is indistinguishable here, which is why the harvest skill has
    to say so rather than promise a clean corpus.
    """
    return bool(_AI_AUTHORED.search(message))


@dataclass(frozen=True)
class Commit:
    """One commit's prose, already cleaned."""

    subject: str
    body: str


def is_bot(author: str) -> bool:
    return bool(_BOT_AUTHOR.search(author))


def clean_subject(subject: str) -> str:
    """Strip conventional-commit scaffolding. Empty means "do not keep"."""
    text = subject.strip()
    if not text or _GENERATED_SUBJECT.search(text):
        return ""
    # A subject that was nothing but its prefix carries no voice, and .strip()
    # leaves it empty, which the caller already treats as "do not keep".
    return _CONVENTIONAL_PREFIX.sub("", text).strip()


def strip_trailers(body: str) -> str:
    """Remove the trailing key-value block git appends to a message."""
    lines = body.rstrip().splitlines()
    while lines and (not lines[-1].strip() or _TRAILER_LINE.match(lines[-1].strip())):
        lines.pop()
    return "\n".join(lines).strip()


def clean_body(body: str) -> str:
    text = strip_trailers(body)
    # Bare URLs on their own line are references, not sentences, and they push
    # a short body over the filter's url-density limit.
    return _URL_ONLY_LINE.sub("", text).strip()


def parse_log(raw: str, *, allow_ai: bool = False) -> tuple[list[Commit], int]:
    """Parse ``git log --pretty=format:%B%x00`` output.

    Returns the commits kept and the number dropped as agent-written. The
    count is reported rather than swallowed: if it is most of the history,
    the user needs to know their git corpus is not their voice.
    """
    commits: list[Commit] = []
    ai_dropped = 0
    for entry in raw.split("\0"):
        message = entry.strip()
        if not message:
            continue
        # Before any cleaning: strip_trailers would remove the signature.
        if not allow_ai and is_ai_authored(message):
            ai_dropped += 1
            continue
        lines = message.splitlines()
        subject = clean_subject(lines[0] if lines else "")
        body = clean_body("\n".join(lines[1:]))
        if subject or body:
            commits.append(Commit(subject=subject, body=body))
    return commits, ai_dropped


def config_author(repo: str) -> str:
    try:
        result = subprocess.run(
            ["git", "config", "user.email"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT,
            check=False,
            cwd=repo,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


@dataclass(frozen=True)
class LogResult:
    commits: list[Commit]
    ai_dropped: int
    error: str


def read_log(
    repo: str,
    author: str,
    limit: int = DEFAULT_LIMIT,
    *,
    since: str = "",
    until: str = "",
    allow_ai: bool = False,
) -> LogResult:
    """Read one repository's history.

    ``since`` / ``until`` take any date git understands. They matter more than
    they look: a window that ends before the user adopted a coding agent is
    the only way to get commit prose that is certainly theirs, since untagged
    agent-written messages cannot be detected after the fact.
    """
    argv = [
        "git",
        "log",
        # Merges have no prose of their own; their subject is generated.
        "--no-merges",
        # Match name as well as email: people commit from more than one
        # address, and --author matches either field.
        f"--author={author}",
        "--pretty=format:%B%x00",
        f"-n{limit}",
    ]
    if since:
        argv.append(f"--since={since}")
    if until:
        argv.append(f"--until={until}")

    try:
        result = subprocess.run(  # noqa: S603
            argv,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT,
            check=False,
            cwd=repo,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return LogResult([], 0, f"{repo}: {exc}")
    if result.returncode != 0:
        return LogResult([], 0, f"{repo}: {result.stderr.strip() or 'git log failed'}")
    commits, ai_dropped = parse_log(result.stdout, allow_ai=allow_ai)
    return LogResult(commits, ai_dropped, "")
