"""The anti-voice list: constructions that mark text as machine-written.

Two things this is NOT, and the distinction matters:

1. It is not a detector. Used as a classifier this lexicon is junk -- it
   false-positives on anyone who writes carefully, and human prose is now
   itself LLM-influenced. Perplexity/burstiness detection was abandoned by its
   own inventors in 2023 and scores badly on edited text.
2. It is not an attempt to beat AI detectors. Even style-matched LLM output is
   classified human less than 55% of the time, often under 20%. That is not a
   winnable game and we do not play it.

Inverted, though, it is excellent: as a *generation* blocklist it is one of the
highest-value-per-token things you can put in a prompt, and almost nobody
ships one. Sources: Wikipedia:Signs of AI writing, which is maintained and
concrete.
"""

from __future__ import annotations

from collections.abc import Collection

# Low-entropy filler. These words are not forbidden English; they are words a
# model reaches for far more often than a person does.
BANNED_WORDS: tuple[str, ...] = (
    "delve",
    "tapestry",
    "testament",
    "pivotal",
    "underscore",
    "underscores",
    "intricate",
    "multifaceted",
    "garner",
    "showcase",
    "crucial",
    "enduring",
    "foster",
    "leverage",
    "robust",
    "seamless",
    "realm",
    "landscape",
    "navigate",
    "myriad",
    "plethora",
    "meticulous",
    "vibrant",
    "bustling",
    "unwavering",
    "beacon",
    "nuanced",
    "holistic",
    "paradigm",
    "synergy",
)

BANNED_PHRASES: tuple[str, ...] = (
    "it is important to note",
    "it's worth noting",
    "it is worth considering",
    "in today's fast-paced",
    "in the ever-evolving",
    "in conclusion",
    "let's dive in",
    "dive deep",
    "at the end of the day",
    "when it comes to",
    "serves as a",
    "plays a vital role",
    "a game changer",
    "i hope this message finds you well",
    "i wanted to reach out",
    "as an ai",
)

# Structural tells. These matter more than the word list, because a model will
# happily avoid "delve" and still write in these shapes.
BANNED_CONSTRUCTIONS: tuple[str, ...] = (
    'Negative parallelism: "not just X, but Y", "It\'s not X, it\'s Y", "No X, no Y, just Z".',
    "Rule of three: triadic lists where two items would do.",
    'Trailing participial summary: "..., highlighting/underscoring/reflecting the importance of X."',
    'Hollow openers: "Additionally,", "Moreover,", "Furthermore,", "That said,".',
    "Restating the question before answering it.",
    "A closing paragraph that summarises what was just said.",
    "Symmetrical paragraphs of near-identical length.",
    "Bold-faced lead-ins on every bullet.",
    "Em-dashes used as a default connector, and curly quotes in plain-text channels.",
)

RHYTHM_RULE = (
    "Vary sentence length deliberately. Machine prose settles into an even "
    "cadence of 15-25 word sentences; human prose does not. Put a three-word "
    "sentence next to a thirty-word one when the meaning allows it."
)


def block(own_vocabulary: Collection[str] = ()) -> str:
    """Render the anti-voice section for injection.

    ``own_vocabulary`` is subtracted from the word list. The claim this section
    makes is "these are not in the user's writing" -- so a word the user
    demonstrably does write has to come off the list, or the same prompt
    surfaces it as characteristic vocabulary in one section and forbids it in
    the next. The phrase and construction lists are not filtered: they describe
    shapes rather than tokens, and matching one by coincidence is not evidence
    that someone writes that way.
    """
    own = {w.lower() for w in own_vocabulary}
    kept = [w for w in BANNED_WORDS if w not in own]
    phrases = "\n".join(f"  - {p}" for p in BANNED_PHRASES)
    constructions = "\n".join(f"  - {c}" for c in BANNED_CONSTRUCTIONS)
    word_line = f"Banned words: {', '.join(kept)}\n\n" if kept else ""
    return (
        "## Anti-voice: never produce these\n"
        "These are the fingerprints of generic assistant prose. They are not "
        "in the user's writing and must not appear in yours.\n\n"
        f"{word_line}"
        f"Banned phrases:\n{phrases}\n\n"
        f"Banned constructions:\n{constructions}\n\n"
        f"Rhythm: {RHYTHM_RULE}\n"
    )
