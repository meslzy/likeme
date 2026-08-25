"""Assemble the block that gets injected when a likeme skill is invoked.

Structure, in order, because order is doing work here:

1. Persona switch -- an explicit instruction to stop being the assistant and
   write as this person. "Match this style" leaves the assistant persona in
   place and layers a costume on it; that produces assistant prose with the
   user's vocabulary sprinkled in.
2. Register contrast -- the samples are terse CLI prompts, the output is
   prose. Naming the source and target registers explicitly, and naming the
   artifacts not to carry across, is the single highest-leverage line here.
3. Habits as rules, not as percentages. This section used to argue the
   opposite -- that "models follow numbers far better than adjectives", so
   "avg 11 words/sentence" beat "writes casually". The first half is right and
   the conclusion was wrong. Models comply well with a *decision* ("never use
   an exclamation mark") and badly with a *distributional target*: asked for
   16 words, 5 of 26 tested models produced more than twice that, because a
   tokenizer offers no reliable introspective access to a word count. So
   binary habits are stated as rules, and length and rhythm are shown as real
   sentences instead of described as an average.
4. Lexicon, anti-voice, corrections, stated preferences, exemplars.

Exemplar count is capped at 5. That cap is inherited and unverified -- the
original comment cited a sweep over 2/4/5/6/8/10 demonstrations that does not
exist in this repository. Now that `evaluate` can score a draft, it is worth
running for real rather than repeating.
"""

from __future__ import annotations

from likeme import antivoice, metrics

MAX_EXEMPLARS = 5
INJECTION_BUDGET_CHARS = 6000

# Habits stated as a rule rather than a percentage.
#
# The distinction is what a model can actually comply with. "Never use an
# exclamation mark" is a decision it makes once per sentence and can obey.
# "average 11 words per sentence" is a distributional target over a whole
# draft, and models are measurably bad at those -- asked for a 16-word output,
# 5 of 26 tested models produced more than twice that, because a tokenizer
# counts tokens and gives no reliable introspective access to a word count.
#
# So everything here is a binary or near-binary choice. Length and rhythm are
# handled by showing real sentences instead: see _rhythm.
_RULE_LABELS: dict[str, str] = {
    "contraction_rate": "contract words (don't, it's) where a contraction is possible",
    "exclamation_use": "use an exclamation mark",
    "question_use": "ask a question",
    "emoji_use": "use emoji",
    "oxford_comma": "put a comma before the final 'and' in a list",
    "list_vs_prose": "reach for a bullet list rather than prose",
    "politeness_marker": "say please",
    "indirect_ask": "phrase an ask indirectly ('could you', 'would you mind')",
    "profanity": "swear, mildly",
    "em_dash_per_msg": "use an em-dash",
    "ellipsis_per_msg": "use an ellipsis",
    "allcaps_emphasis": "put a word in ALL CAPS for emphasis",
    "hedging_per_msg": "hedge ('maybe', 'i think', 'sort of')",
    "intensifiers_per_msg": "reach for an intensifier ('really', 'very', 'so')",
}

# Rate -> imperative. The bands are coarse on purpose: the underlying rates
# come from a corpus of a few hundred words, where the difference between 38%
# and 44% is noise, and stating it to the percentage point invents precision
# the measurement does not have.
_FREQUENCY_BANDS: tuple[tuple[float, str], ...] = (
    (0.02, "Never"),
    (0.20, "Rarely"),
    (0.45, "Sometimes"),
    (0.80, "Usually"),
    (1.01, "Always"),
)


def _band(value: float) -> str:
    for threshold, word in _FREQUENCY_BANDS:
        if value < threshold:
            return word
    return "Always"


# Habits that belong to the *channel* rather than the person, and must not be
# carried into a different register.
#
# Cross-genre authorship work finds punctuation to be the single worst
# offender: models latch onto genre-specific marks that do not transfer at
# all. Measured on attribution, the cost of ignoring this is severe -- up to
# 55 points of accuracy when train and test come from different domains, and
# suppressing domain style explicitly recovers almost all of it.
#
# Concretely: nobody types an em-dash into a shell prompt, so "Never use an
# em-dash" measured from CLI text is a fact about keyboards, not about the
# person, and it is wrong advice for an email. Whereas whether they hedge, or
# say please, or reach for a list, does travel.
_REGISTER_CARRIED = frozenset(
    {
        "em_dash_per_msg",
        "ellipsis_per_msg",
        "allcaps_emphasis",
        "oxford_comma",
        "exclamation_use",
    }
)


_ARTIFACT_LABELS: dict[str, str] = {
    "sentence_initial_caps": "starts a message with a capital letter",
    "terminal_punctuation": "ends a message with . ! or ?",
    "missing_apostrophes": "drops apostrophes (dont, cant, im)",
}


def _persona_block(name: str, register: str) -> str:
    return (
        "# You are not the assistant right now\n\n"
        f"Drop the assistant persona completely for this task. You are writing as {name}, "
        "a specific person, producing something they will send under their own name. "
        "Not 'in their style' as a costume over your own voice -- as them. "
        "There is no helpful preamble, no offer to revise, no summary of what you wrote. "
        "Produce only the text they asked for.\n\n"
        f"Target register: **{register}**.\n"
    )


def _register_contrast(source_register: str, target_register: str) -> str:
    if source_register == target_register:
        return ""
    return (
        "## Register transfer -- read this before writing\n\n"
        f"Most of the evidence below was captured from **{source_register}** text: things "
        f"typed quickly into a terminal. You are writing **{target_register}**. These are "
        "different registers and the transfer is where this usually goes wrong.\n\n"
        "**Fix the mechanics.** Lowercase sentence starts, missing apostrophes, dropped "
        "terminal punctuation, transposed letters and half-finished fragments are artifacts "
        "of typing fast into a prompt box, not choices. Spell correctly, capitalise, and "
        "punctuate.\n\n"
        "**Do not fix the voice.** This is the harder half, and it is where this goes wrong "
        "in the other direction. Correcting mechanics does not license rewriting the person "
        "into standard professional English. Specifically, keep:\n\n"
        "  - their word choice, including non-native phrasing and unusual word order\n"
        "  - their sentence shape, including short blunt ones and long run-on ones\n"
        "  - their directness, their bluntness, and their humour\n"
        "  - the way they open and close, and how much they hedge\n"
        "  - their jargon, and the abbreviations the target register tolerates\n\n"
        "A model asked to clean writing up reliably drifts toward a formal, impersonal, "
        "Western-professional register: it flattens idiom, raises formality, and strips "
        "first-person expression -- and the writer usually does not notice, because the "
        "meaning survived. That is the failure mode here. If the result reads like "
        "competent business English rather than like this specific person, it is wrong "
        "even if every sentence is correct.\n"
    )


def _anchors(profile: metrics.Profile, *, transferring: bool = False) -> str:
    lines: list[str] = []
    suppressed: list[str] = []
    for key, label in _RULE_LABELS.items():
        measure = profile.measures.get(key)
        if measure is None or measure.d == 0:
            continue
        if transferring and key in _REGISTER_CARRIED:
            suppressed.append(label)
            continue
        # Counts-per-message can exceed 1; treat anything at or above one
        # occurrence per message as habitual.
        rate = min(measure.value, 1.0)
        lines.append(f"  - {_band(rate)} {label}. ({measure.n}/{measure.d})")
    if not lines:
        return ""
    body = "\n".join(lines)
    note = ""
    if suppressed:
        note = (
            "\nDeliberately not listed: "
            + "; ".join(suppressed)
            + ". Those were measured in a different register and belong to that "
            "channel rather than to this person -- nobody types an em-dash into a "
            "shell prompt, so a measured 'never' there says nothing about how they "
            "punctuate an email. Use whatever the target register calls for.\n"
        )
    return (
        "## Habits, measured\n"
        f"From {profile.samples} real samples. These are decisions you make as you "
        "write, so follow them as rules. The counts are shown so you can see how "
        "much evidence each one rests on -- a rule from 2/3 samples is a hint, one "
        "from 40/45 is not.\n\n"
        f"{body}\n{note}"
    )


def _rhythm(sentences: list[str]) -> str:
    """Real sentences instead of a target sentence length.

    This block replaces "average words per sentence: 11.4". A model cannot
    reliably hit a stated word count, and a stated *average* is worse, since
    it requires planning variance across a whole draft. Four real sentences of
    the right shape convey the same thing in a form it can copy directly --
    and they carry the variance too, which the mean throws away.
    """
    if not sentences:
        return ""
    body = "\n".join(f"  - {s}" for s in sentences)
    return (
        "## Sentence rhythm\n"
        "Typical sentences of theirs, chosen for length. Match this shape and "
        "this variation. Do not count words -- copy the cadence.\n\n"
        f"{body}\n"
    )


def _artifacts(profile: metrics.Profile) -> str:
    lines: list[str] = []
    for key, label in _ARTIFACT_LABELS.items():
        measure = profile.measures.get(key)
        if measure is None or measure.d == 0:
            continue
        lines.append(f"  - {label}: {measure.value:.0%} of captured samples")
    if not lines:
        return ""
    body = "\n".join(lines)
    return (
        "## Capture artifacts -- do NOT imitate\n"
        "Measured, and listed here so you recognise them as typing behaviour rather than "
        "style. Write correctly regardless of these numbers.\n\n"
        f"{body}\n"
    )


def _lexicon(profile: metrics.Profile) -> str:
    parts: list[str] = []
    if profile.distinctive:
        words = ", ".join(f"`{w}`" for w, _ in profile.distinctive[:15])
        parts.append(f"Characteristic vocabulary (distinctive versus baseline English): {words}")
    if profile.abbreviations:
        abbr = ", ".join(f"`{a}`" for a in profile.abbreviations)
        parts.append(
            f"Abbreviations they actually use: {abbr}. Use these only where the target "
            "register tolerates them -- most belong in chat, not in an email to a stranger."
        )
    if profile.emoji:
        emoji = " ".join(e for e, _ in profile.emoji[:8])
        position = max(profile.emoji_position, key=lambda k: profile.emoji_position[k], default="")
        parts.append(f"Emoji they use: {emoji} (most often {position} in the message).")
    if profile.openers:
        openers = ", ".join(f"`{w}`" for w, _ in profile.openers[:6])
        parts.append(f"Words they habitually open with: {openers}.")
    if not parts:
        return ""
    body = "\n".join(f"  - {p}" for p in parts)
    return f"## Lexicon\n{body}\n"


MAX_CORRECTIONS = 3


def _corrections(pairs: list[tuple[str, str]]) -> str:
    """What the model wrote, and what the user replaced it with.

    The highest-value block in the prompt, and the one likeme did not have.
    Everything else here is a positive example; this is the only place the
    model is shown what it gets *wrong* about this person. Contrast is what
    makes a style legible -- adding negatives is worth ~15% relative over
    positives alone, and pairing a negative with an explanation of the
    difference reaches win rates the positives-only setup does not approach.

    These are real pairs, not synthesised ones: the draft is what this tool
    actually produced and the rewrite is what the user was willing to send.
    """
    if not pairs:
        return ""
    blocks = [
        f"  {i}. You wrote:\n     {draft.strip()}\n"
        f"     They replaced it with:\n     {final.strip()}"
        for i, (draft, final) in enumerate(pairs[:MAX_CORRECTIONS], start=1)
    ]
    body = "\n\n".join(blocks)
    return (
        "## Where you got it wrong before\n"
        "Drafts this tool produced, next to what they actually sent instead. "
        "Read the difference between each pair and do not repeat it. These "
        "outrank every inference below -- they are the only direct evidence of "
        "the gap between what was predicted and what they wanted.\n\n"
        f"{body}\n"
    )


def _preferences(prefs: list[str]) -> str:
    if not prefs:
        return ""
    body = "\n".join(f'  - "{p}"' for p in prefs[:12])
    return (
        "## Things they have explicitly asked for\n"
        "Verbatim steering instructions they gave in the past. These are stated "
        "preferences, not inferences -- weight them above everything else here.\n\n"
        f"{body}\n"
    )


def _exemplars(examples: list[str], register: str) -> str:
    if not examples:
        return ""
    body = "\n".join(f"  {i + 1}. {t}" for i, t in enumerate(examples[:MAX_EXEMPLARS]))
    return (
        f"## Real {register} samples they wrote\n"
        "Reference for rhythm and phrasing. Do not copy their content or reuse their "
        "sentences; take only the voice.\n\n"
        f"{body}\n"
    )


_CLOSING = (
    "## Now write\n"
    "Output only the requested text. No preamble, no explanation, no sign-off from you.\n"
)

_TRUNCATION_NOTE = "\n[profile truncated to fit the injection budget]\n"

# Below this there is no room for a profile worth reading, so drop it whole
# rather than emit a sentence and a half of one.
_PROFILE_MIN_CHARS = 400


def _fit_profile(profile_md: str, budget: int) -> str:
    """Trim ``profile.md`` to whatever the generated sections leave over.

    profile.md is the only unbounded input here -- it is free-form markdown
    written by a model, with no schema and no length limit. Everything else is
    generated from measurements and is small and predictable. So it is the
    section that absorbs the budget, rather than the tail of the document.
    """
    body = profile_md.strip()
    if not body or budget < _PROFILE_MIN_CHARS:
        return ""
    if len(body) <= budget:
        return body + "\n"
    kept = body[: budget - len(_TRUNCATION_NOTE)].rsplit("\n", 1)[0]
    return kept + _TRUNCATION_NOTE


def build(
    *,
    name: str,
    profile: metrics.Profile,
    target_register: str,
    source_register: str = "cli-prompt",
    exemplars: list[str] | None = None,
    rhythm: list[str] | None = None,
    preferences: list[str] | None = None,
    corrections: list[tuple[str, str]] | None = None,
    profile_md: str = "",
) -> str:
    """Assemble the injection block."""
    before = [
        _persona_block(name, target_register),
        _register_contrast(source_register, target_register),
    ]
    transferring = source_register != target_register
    after = [
        _anchors(profile, transferring=transferring),
        _rhythm(rhythm or []),
        _artifacts(profile),
        _lexicon(profile),
        antivoice.block(profile.vocabulary),
        _corrections(corrections or []),
        _preferences(preferences or []),
        _exemplars(exemplars or [], source_register),
    ]

    generated = [s for s in (*before, *after, _CLOSING) if s]
    # +1 per section for the newline the join inserts.
    budget = INJECTION_BUDGET_CHARS - sum(len(s) + 1 for s in generated)

    sections = [*before, _fit_profile(profile_md, budget), *after, _CLOSING]
    text = "\n".join(s for s in sections if s)

    if len(text) > INJECTION_BUDGET_CHARS:
        # Only reachable if the generated sections alone overflow. Trim from
        # the tail, then put the closing instruction back: it is the one line
        # that must survive, because without it the model narrates instead of
        # writing.
        head = INJECTION_BUDGET_CHARS - len(_CLOSING) - 1
        text = text[:head].rsplit("\n", 1)[0] + "\n" + _CLOSING
    return text
