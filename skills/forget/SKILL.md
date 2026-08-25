---
name: forget
description: Delete captured samples matching a phrase, or clear the corpus entirely. Use when something was recorded that should not have been.
argument-hint: "[phrase to forget]"
disable-model-invocation: true
allowed-tools:
  - Bash(uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py:*)
---

# Forget captured samples

Delete anything matching: **$ARGUMENTS**

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" forget "<phrase>"
```

This is a substring match against stored sample text, and it is permanent.

Before running it, show the user how many samples match so they can see the
blast radius:

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" status
```

If they asked to forget **everything**, do not guess at a phrase that would
match it all. Tell them the data directory path from `status` and let them
delete `corpus.db` themselves - an explicit `rm` they perform is safer than an
implicit wipe you perform.

Note that `profile.md` is a separate, already-distilled artifact. Deleting
samples does not retroactively change it; recommend `/likeme:train` afterwards
so the profile is rebuilt from what remains.
