---
name: remember
description: Add a piece of writing to the corpus explicitly - the final version of something the user actually sent, or a rewrite of a draft likeme produced. The highest-value sample type there is.
argument-hint: "[text to remember]"
disable-model-invocation: true
allowed-tools:
  - Bash(uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py:*)
---

# Remember this as mine

Text to store: **$ARGUMENTS**

Pick the register (`email`, `chat`, `code-review`, `commit`, `commit-body`,
`doc`), then choose one of two commands.

**If this is a rewrite of a draft likeme just produced** - use `correct`:

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" correct "<their version>" --register <register>
```

This stores their version as a sample *and* pairs it with the draft it
replaced. The pair is worth far more than either half: same content, different
style, so the difference between them is a clean signal about the voice.

**Otherwise** - something they wrote and sent independently - use `remember`:

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" remember "<text>" --register <register>
```

## Why this one matters more than the others

Passive capture only ever sees terminal prompts. What lands here is different:
prose the user actually shipped, in the register they shipped it in.

A rewrite is worth the most of all. If they took a `/likeme:write` draft and
changed it before sending, the changed version is direct evidence of the gap
between what the profile predicted and what they actually wanted.

Keep **both halves**. The rejected draft is not waste - it is the negative
example, and without it the correction is just another sample with no
indication of what was wrong. `correct` handles this; use it rather than
`remember` whenever there is a draft to pair with.

If the text was passed as a file path rather than inline, read it first and
store its contents.

The same filter applies as everywhere else: secrets cause the whole sample to
be dropped, and emails, phone numbers and file paths are redacted before
storage. If the command reports a rejection, say which rule fired rather than
retrying with the text mangled to sneak past it.
