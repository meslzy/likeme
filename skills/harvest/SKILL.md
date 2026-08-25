---
name: harvest
description: Learn the user's voice from real writing they already have - git commit messages, PR descriptions, review comments, or a folder of sent emails and documents. Run this first, before likeme write.
argument-hint: "[optional path to import]"
disable-model-invocation: true
allowed-tools:
  - Bash(uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py:*)
  - Bash(git config:*)
  - Bash(git log:*)
  - Bash(gh api:*)
---

# Seed the corpus from real writing

Prompts typed into a terminal are a poor basis for learning how someone writes
an email. They are terse, lowercase and imperative; emails are none of those.
This skill fixes that by ingesting writing that is already in the target
register.

Argument, if given: **$ARGUMENTS**

## If given a path

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" import "<path>" --register <register>
```

Pick the register from what the files are: `email` for sent mail or `.eml`
files, `doc` for notes and design docs, `chat` for exported messages,
`code-review` for saved review comments. Ask if it isn't obvious - mislabelled
data is worse than no data, because it teaches the wrong register.

## If given no path

Harvest git history, which is free and already on disk -- but read the warning
below before treating the result as the user's voice:

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" harvest --repo . --register commit
```

Then offer to widen it:

1. **Other repos.** `--repo` is repeatable, so pass several at once. More
   repos means more prose and better coverage of how they explain things.
   Older repos are more valuable than recent ones here, for the reason below.
2. **PR descriptions and review comments** - the closest thing to real prose a
   developer produces at volume. If `gh` is authenticated:

   ```bash
   gh api "search/issues?q=type:pr+author:@me&per_page=100" --jq '.items[].body'
   gh api "repos/{owner}/{repo}/pulls/comments?per_page=100" --jq '.[].body'
   ```

   Pipe each body through `remember --register code-review` (or `doc` for PR
   descriptions). Skip anything empty or template-generated.

## Git history is not automatically the user's writing

Most commit messages written since 2023 were drafted by a coding agent. If the
user has been using Claude Code, Copilot or Cursor, a large part of their git
history is the assistant's voice, and harvesting it uncritically trains likeme
to imitate the thing it exists to avoid.

The harvester drops commits that carry an agent signature -- `Co-Authored-By:
Claude`, `Generated with [Claude Code]`, a Copilot co-author line -- and reports
the count as `agent_authored_dropped`. **Untagged agent-written messages cannot
be detected.** A high tagged ratio is evidence that the untagged remainder is
also suspect.

So when `agent_authored_dropped` is a meaningful share of the total, say so
plainly and offer the two real fixes:

1. `--until <date>` -- a window that ends before they started using an agent is
   the only way to be sure. Ask them roughly when that was.
2. Sources an agent never touched: sent mail, exported chat, and their own
   corrections via `/likeme:remember`.

Do not paper over this by reporting a large `stored` count. A corpus of
agent-written commits is worse than no corpus, because it is confidently wrong.

## Then

Report what landed: how many candidates were seen, how many stored, how many
rejected and why, and how many were dropped as agent-written. Rejections are
expected and healthy - the filter is deliberately biased toward discarding.

If total samples now exceed 50, suggest `/likeme:train`. Below that, say
plainly that the corpus is still too thin for a useful profile.
