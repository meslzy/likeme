---
name: train
description: Analyse the captured corpus and write a distilled prose description of the user's writing voice to profile.md. Run occasionally, or when likeme status says the profile is stale.
disable-model-invocation: true
allowed-tools:
  - Bash(uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py:*)
  - Write
---

# Distil a voice profile

## Step 1 - read the corpus

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" corpus
```

You get JSON: per-register sample counts, the raw samples, computed metrics,
and any verbatim steering instructions the user has given.

If the total sample count is under 50, say so and recommend `/likeme:harvest`
before training. A profile built on 12 samples is fiction.

## Step 2 - write the profile

Produce a markdown document, and hold yourself to these rules:

**Every claim needs evidence.** A rule without a count and at least two
verbatim quotes is a guess. Write `Opens with the ask, no greeting (31/40
samples)` and quote two. If you cannot find the evidence, cut the claim.

**Separate voice from artifacts.** Two headed sections, and this split is the
whole point of the exercise:

- `## Voice` - what transfers to any channel: word choice, directness,
  hedging or its absence, humour, brevity, how they open and close, which
  jargon they reach for, lists versus prose.
- `## Capture artifacts - do not reproduce` - lowercase starts, typos, missing
  apostrophes, dropped terminal punctuation, fragments. These are typing
  behaviour. Record them as observations, and state plainly that they must not
  appear in written output.

**Per-register sections** for any register with 20+ samples. An email section
should cover greeting and sign-off habits, typical length, and formality.

**Prefer specifics over adjectives.** "Uses `basily` as a sentence opener"
beats "writes casually". Adjectives are unfalsifiable and models ignore them.

**Say what you could not determine.** If there is no email data, write that
the email register is unmeasured rather than extrapolating from CLI prompts.
The gap is useful information; a confident invention is not.

**Do not include any sample verbatim that contains a name, an address or
anything that looks personal**, even though the corpus is already redacted.

## Step 3 - save it

Write the document to a temp file, then:

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" save --file <path>
```

Then tell the user how many samples it was built from, and which registers are
still thin.
