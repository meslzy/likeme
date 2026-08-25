---
name: status
description: Show what likeme has learned - sample counts per register, storage used against the budget, profile age, and what is being rejected and why.
disable-model-invocation: true
allowed-tools:
  - Bash(uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py:*)
---

# What likeme knows

```bash
uv run --script ${CLAUDE_PLUGIN_ROOT}/scripts/likeme_cli.py --data-dir "${CLAUDE_PLUGIN_DATA}" status
```

Show the output, then interpret it in two or three lines. Worth pointing out:

- **A register with very few samples** is a register the profile cannot speak
  for. Say which, and suggest `/likeme:harvest`.
- **A large `outlier` or `too-long` reject count** suggests the filter is
  eating real input. Mention it rather than leaving it to be discovered.
- **A stale `profile.md`** relative to sample growth means `/likeme:train` is
  due.
- **Storage near the budget** is normal, not a problem - retention is a
  weighted reservoir, so it holds a representative sample rather than just the
  most recent writing.

Rejected text is never stored, only counted by reason. If the user wants
specific samples removed, that is `/likeme:forget`.
