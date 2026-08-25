# likeme

A Claude Code plugin that learns how *you* write, then drafts emails, replies
and review comments in your voice instead of the assistant's.

It captures what you type in the background and does nothing with it until you
ask. There is no injection on ordinary turns and no token cost until you invoke
a skill.

## Install

```bash
claude --plugin-dir /path/to/likeme
```

Requires [uv](https://docs.astral.sh/uv/). The capture hook runs through
`uv run --script`, so no Python installation or virtualenv is needed.

## Use it

```
/likeme:harvest                     # learn from your git history (do this first)
/likeme:harvest ~/sent-mail         # or a folder of real writing
/likeme:train                       # distil a written profile
/likeme:write a reply to Sara declining Thursday
/likeme:status                      # what it knows, and whether it is enough
/likeme:forget acme                 # delete matching samples
/likeme:remember "<final text>"     # add something you actually sent
```

The CLI underneath has a few more, mostly for checking rather than teaching:

```bash
likeme eval --file draft.txt --register email --against other-writing.txt
likeme drift                        # has your recent writing moved?
likeme harvest --dry-run            # what would be rejected, and why
```

**Run `/likeme:harvest` before anything else.** Terminal prompts are terse,
lowercase and imperative; emails are none of those things. Learning email style
from CLI prompts alone does not work. Your git history is real prose, in the
right register, and it is already on disk.

**But git history is not automatically yours any more.** Most commit messages
written since 2023 were drafted by a coding agent, and harvesting those trains
likeme to imitate the assistant — exactly the voice it exists to avoid. Harvest
drops commits carrying an agent signature (`Co-Authored-By: Claude`, a Copilot
co-author line, `Generated with [Claude Code]`) and reports the count. Untagged
ones cannot be detected, so a high tagged ratio is evidence the rest is suspect
too.

Two real defences: `--until <a date before you started using an agent>`, and
sources an agent never touched — sent mail, exported chat, and your own rewrites
via `/likeme:remember`.

## How it works

**Capture.** A `UserPromptSubmit` hook stores one row per prompt and prints
nothing. It always exits 0 — a capture hook that shows an error banner on every
prompt is worse than one that quietly misses a sample.

**Filter.** Before anything is stored: code fences, quoted email, stack traces,
logs, diffs and structured blobs are rejected; secrets drop the entire sample
(never a partial salvage); emails, phone numbers and paths are replaced with
placeholders. Rejections are counted by reason, never kept as text.

**Bound.** SQLite in WAL mode, capped at 256 KB of text — *bytes*, not rows,
because rows do not bound a file's size. Retention is a weighted reservoir with
a 90-day half-life rather than a ring buffer, so a busy week does not erase a
year of writing. Exact and near duplicates are rejected on admission.

**Distil.** Deterministic metrics in Python, plus a prose profile written by
Claude on `/likeme:train`. Only the distilled artifacts are ever injected.

**Inject.** On `/likeme:write` only, and the block is built to do three things:
switch persona explicitly rather than layer a style hint over the assistant;
warn about the register gap between typed prompts and written prose; and state
measured numbers rather than adjectives, because models follow numbers.

## Two things this deliberately does not do

**No AI-text detection.** Perplexity and burstiness detection was abandoned by
its own inventors in 2023. Detectors score badly on edited text and misclassify
most non-native English writing as machine-generated — and that is measured on
essays, not on six-word prompts. Instead, samples are scored against *your own*
corpus with a robust median/MAD z-score, per register. A perfectly punctuated,
semicolon-using sample inside a corpus of lowercase fragments is not something
you typed, whoever wrote it.

The same word list, inverted, *is* useful: as a generation blocklist. `delve`,
`tapestry`, "It's not X, it's Y" and the rest go into every injection as
constructions never to produce.

**No attempt to beat detectors.** Even style-matched output is classified human
less than 55% of the time. That is not a winnable game and this does not play
it. The goal is prose that reads like you, not prose that fools a classifier.

## What to expect

Inference-time style personalisation is not a solved problem. A 2026 evaluation
scored four such methods below the cross-author floor, and its three metrics
correlated at |r| < 0.07 — the LLM judge confidently picked a winner the
authorship model could not see. A larger study (40,000+ generations, 400+
authors) found imitation works on structured formats — email, commit messages —
and degrades badly on informal chat.

So: aim for "noticeably more like me", not "indistinguishable". The two things
that actually move the needle are real in-register data (`/likeme:harvest`) and
correcting the drafts (`/likeme:remember`).

`likeme eval` will score a draft for you, against a measured ceiling — how close
your own held-out writing sits to the rest of your corpus — and a floor, taken
from writing that is not yours. A number without both is not evidence, so it
refuses to give you one. It reports two independent views and tells you when
they disagree, because whichever single metric a tool ships determines the
conclusion it reaches.

Do not judge it by asking a model whether it sounds like you — it will say yes.
Do not judge it by reading the draft back, either: in a pre-registered study of
81 people, participants edited AI text, believed they had made it their own
voice, and measurement disagreed.

**How much data you need.** Classical stylometry wants ~2,000 words before its
numbers mean anything; the neural methods work from ~500. `/likeme:status`
reports where you are against both, per register, and says plainly when a
profile would be fiction.

## Your data

Everything is local, in `~/.claude/plugins/data/likeme*/`. Nothing is uploaded.
`/likeme:status` shows the exact path; `/likeme:forget` deletes; removing
`corpus.db` removes everything.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest
claude plugin validate .
```

The capture hot path is stdlib-only — not because dependencies are unavailable,
but because it runs on every prompt and import time is the binding constraint
(~150 ms of that is CPython process spawn on Windows). Analysis code runs on
demand and uses pinned libraries freely.
