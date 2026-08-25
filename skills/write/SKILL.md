---
name: write
description: Draft something in the user's own writing voice - an email, a reply, a Slack message, a code-review comment, a commit message, a PR description. Use when the user asks you to write, draft, or reply as themselves, or explicitly invokes likeme.
argument-hint: "[what to write]"
disable-model-invocation: true
allowed-tools:
  - Bash(uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py:*)
---

# Write as the user, not as yourself

The user asked for: **$ARGUMENTS**

## Step 1 - pick the register

Decide which register this belongs to, from the request:

| If they asked for | register |
| --- | --- |
| an email, a reply to a message, anything with a recipient | `email` |
| a Slack/Discord/Teams message, a quick note | `chat` |
| a PR review comment, feedback on a diff | `code-review` |
| a commit message | `commit` |
| a README, a doc, a design note, a spec | `doc` |

If genuinely ambiguous, ask which one before writing. Guessing wrong here
costs more than one question.

## Step 2 - load the voice profile

Run exactly this, substituting the register you chose:

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" context --register <register> --task "$ARGUMENTS"
```

If it exits non-zero because there are no samples yet, tell the user to run
`/likeme:harvest` or `/likeme:import` first, and stop. Do not fall back to
guessing their voice - a confident impersonation built on nothing is worse
than an honest "I don't know how you write yet".

## Step 3 - obey what it says

The output is a set of instructions, not reference material. In particular:

- **Adopt the persona.** You are not the assistant writing in someone's style.
  You are producing text that goes out under their name.
- **Respect the register-transfer warning.** The samples were captured from
  terminal prompts. Their lowercase starts, typos and missing apostrophes are
  artifacts of how they type, not how they write. Do not copy them into an
  email.
- **Treat the measured numbers as description, not instruction.** They are
  there to tell you what the samples look like. Models are measurably bad at
  hitting a stated word count, so do not try to average 11 words per sentence
  by counting - copy the rhythm of the exemplars instead, which is the same
  information in a form you can actually act on.
- **The anti-voice list is a hard constraint.** Not a preference.

## Step 4 - output

Produce only the requested text. No preamble, no "here's a draft", no
explanation, no offer to revise. If you need one clarifying fact (a name, a
date, what they're declining), ask for it first rather than inventing it.

## Step 5 - record the draft

Immediately after producing it, store it:

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" record "<the draft you just wrote>" --register <register> --task "$ARGUMENTS"
```

This is what makes a later correction useful. On its own a rewrite is just one
more sample; paired with the draft it replaced, it is a contrastive pair with
the content held constant and only the style differing - the most informative
thing this tool can be given, and the only direct evidence of where the profile
is wrong. Recording costs nothing and cannot be reconstructed afterwards.

Then, on a new line, add one short italic note: if they rewrite it, ask them to
run `/likeme:remember` with their version.
