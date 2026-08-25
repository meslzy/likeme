"""Deterministic style measurements.

Tiered by how fast the variance actually shrinks at n~200 short samples.

Tier A features are per-message Bernoulli or ratio-over-opportunity, so a
binomial CI at n=200 is roughly +/-3-7% -- tight enough to state as a rule in
the profile. Tier B needs pooling across the whole corpus.

Deliberately absent:

* Type-token ratio, which is mechanically confounded with text length, so
  across variable-length samples it measures length rather than vocabulary.
* Sentence-length variance / burstiness, which is a document-level property.
  These samples are one sentence each, so it would be noise.
* Readability scores and anything needing a dependency parse: imperative
  fragments have no overt subject and parsers produce garbage on them.

Every measurement carries an ``artifact`` flag. Artifacts are typing
behaviour, not voice, and must never be reproduced outside the cli-prompt
register -- that distinction is the single most important thing in this file.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_LIST_ITEM = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")

# Contractions measured as a ratio over *opportunities*, not per 1000 words.
# Rate-per-words is confounded with length; this is not.
_CONTRACTED = re.compile(
    r"(?i)\b\w+'(?:s|t|re|ve|ll|d|m)\b|\b(?:dont|cant|wont|isnt|didnt|doesnt|"
    r"couldnt|wouldnt|shouldnt|aint|im|ive|ill|id|youre|youve|theyre|thats|its)\b"
)
_EXPANDED = re.compile(
    r"(?i)\b(?:do not|cannot|can not|will not|is not|did not|does not|could not|"
    r"would not|should not|I am|I have|I will|you are|you have|they are|that is|it is)\b"
)
# Apostrophe *omission* specifically -- a high-signal idiosyncratic marker.
_MISSING_APOSTROPHE = re.compile(
    r"(?i)\b(?:dont|cant|wont|isnt|didnt|doesnt|couldnt|wouldnt|shouldnt|"
    r"im|ive|ill|youre|youve|theyre|thats|whats|lets)\b"
)

_ABBREVIATIONS = (
    "plz",
    "pls",
    "thx",
    "ty",
    "u",
    "ur",
    "rn",
    "tbh",
    "imo",
    "imho",
    "afaik",
    "btw",
    "fyi",
    "asap",
    "idk",
    "ikr",
    "lmk",
    "ppl",
    "pic",
    "info",
    "config",
    "repo",
    "dir",
    "env",
    "prod",
    "dev",
    "docs",
    "req",
    "resp",
    "db",
)
_HEDGES = (
    "maybe",
    "might",
    "probably",
    "perhaps",
    "i think",
    "i guess",
    "sort of",
    "kind of",
    "possibly",
    "seems",
    "somewhat",
    "fairly",
    "pretty much",
)
_BOOSTERS = (
    "really",
    "very",
    "super",
    "definitely",
    "absolutely",
    "totally",
    "way",
    "so",
    "extremely",
    "massively",
    "hugely",
)
_POLITE = re.compile(r"(?i)\b(?:please|plz|pls|could you|would you|if you could|when you get)\b")
_ASK = re.compile(r"(?i)\b(?:can you|could you|would you|will you|do you mind)\b")
_PROFANITY = re.compile(r"(?i)\b(?:damn|hell|crap|shit|fuck\w*|wtf|bloody)\b")

# First person. A cheap canary for the specific way assistant polish goes
# wrong: even "minimal edit" and "grammar only" passes drift toward formal,
# impersonal language and measurably strip first-person expression, while the
# meaning survives intact so nobody notices it happened.
#
# Not surfaced as a rule -- "use 'I' 6% of the time" is exactly the kind of
# distributional target models cannot follow. It is here to be compared
# against, in `drift`.
_FIRST_PERSON = re.compile(r"(?i)\b(?:i|me|my|mine|myself|im|ive|ill|id)\b")

# A candidate is any 3+ item coordinated list, *with or without* the serial
# comma -- the denominator has to admit negative cases or the ratio is a
# tautology. The trailing `,?` is what lets one pattern match both forms:
# "a, b, and c" and "a, b and c".
#
# List items are phrases, not words ("the parser, the linter, and the
# formatter"), so an item is one or more words. The lookahead stops an item
# from swallowing the conjunction that terminates the list.
_OXFORD_ITEM = r"[\w'-]+(?:\s+(?!and\b|or\b)[\w'-]+)*"
_OXFORD_CANDIDATE = re.compile(
    rf"\b{_OXFORD_ITEM}(?:,\s+{_OXFORD_ITEM})+,?\s+(?:and|or)\s+{_OXFORD_ITEM}"
)
_OXFORD_PRESENT = re.compile(rf",\s+(?:and|or)\s+{_OXFORD_ITEM}$")

_ELLIPSIS = re.compile(r"\.{2,}|…")
_DOUBLE_DASH = re.compile(r"(?<!-)--(?!-)")
_EM_DASH = re.compile("—")

_MIN_SUPPORT = 5
_TOP_N = 25
# Informative Dirichlet prior for the log-odds ratio. Monroe et al.,
# "Fightin' Words" -- the method that works on small samples, where raw
# frequency and tf-idf just return stopwords.
_PRIOR_STRENGTH = 0.35

# A rough English baseline. Only the relative ordering matters, and the prior
# makes the result robust to the baseline being approximate.
_BASELINE = Counter(
    {
        "the": 7000,
        "be": 4000,
        "to": 3800,
        "of": 3600,
        "and": 3500,
        "a": 3200,
        "in": 2400,
        "that": 1600,
        "have": 1400,
        "i": 1400,
        "it": 1300,
        "for": 1200,
        "not": 1150,
        "on": 1100,
        "with": 1050,
        "he": 1000,
        "as": 950,
        "you": 940,
        "do": 900,
        "at": 870,
        "this": 850,
        "but": 830,
        "his": 800,
        "by": 780,
        "from": 760,
        "they": 740,
        "we": 720,
        "say": 700,
        "her": 680,
        "she": 660,
        "or": 640,
        "an": 620,
        "will": 600,
        "my": 580,
        "one": 560,
        "all": 540,
        "would": 520,
        "there": 500,
        "their": 480,
        "what": 460,
        "so": 440,
        "up": 420,
        "out": 400,
        "if": 390,
        "about": 380,
        "who": 370,
        "get": 360,
        "which": 350,
        "go": 340,
        "me": 330,
        "when": 320,
        "make": 310,
        "can": 300,
        "like": 290,
        "time": 280,
        "no": 270,
        "just": 260,
        "him": 250,
        "know": 240,
        "take": 230,
        "into": 220,
        "your": 215,
        "some": 210,
        "could": 205,
        "them": 200,
        "see": 195,
        "other": 190,
        "than": 185,
        "then": 180,
        "now": 175,
        "look": 170,
        "only": 165,
        "come": 160,
        "its": 155,
        "over": 150,
        "think": 145,
        "also": 140,
        "back": 135,
        "after": 130,
        "use": 125,
        "two": 120,
        "how": 115,
        "our": 110,
        "work": 105,
        "first": 100,
        "well": 95,
        "way": 90,
        "even": 85,
        "new": 80,
        "want": 75,
        "because": 70,
        "any": 65,
        "these": 60,
        "give": 55,
        "day": 50,
        "most": 45,
        "us": 40,
        "is": 3000,
        "are": 1500,
        "was": 1500,
        "need": 120,
        "add": 90,
        "fix": 80,
        "file": 80,
        "code": 70,
        "please": 60,
    }
)


@dataclass
class Measure:
    """One measurement, with the denominator that produced it."""

    value: float
    n: int
    d: int
    artifact: bool = False

    def as_dict(self) -> dict[str, object]:
        return {"value": round(self.value, 4), "n": self.n, "d": self.d, "artifact": self.artifact}


@dataclass
class Profile:
    register: str
    samples: int
    measures: dict[str, Measure] = field(default_factory=dict)
    emoji: list[tuple[str, int]] = field(default_factory=list)
    emoji_position: dict[str, int] = field(default_factory=dict)
    abbreviations: list[str] = field(default_factory=list)
    distinctive: list[tuple[str, float]] = field(default_factory=list)
    openers: list[tuple[str, int]] = field(default_factory=list)
    # Every word the user demonstrably uses, for cross-checking against lists
    # that claim to know what they would never write. Deliberately absent from
    # as_dict: it is large, it is not a measurement, and metrics.json is a
    # report rather than a store.
    vocabulary: frozenset[str] = field(default_factory=frozenset)

    def as_dict(self) -> dict[str, object]:
        return {
            "register": self.register,
            "samples": self.samples,
            "measures": {k: v.as_dict() for k, v in self.measures.items()},
            "emoji": self.emoji,
            "emoji_position": self.emoji_position,
            "abbreviations": self.abbreviations,
            "distinctive": [[w, round(s, 3)] for w, s in self.distinctive],
            "openers": self.openers,
        }


def _rate(n: int, d: int, *, artifact: bool = False) -> Measure:
    return Measure(value=(n / d if d else 0.0), n=n, d=d, artifact=artifact)


def is_emoji(char: str) -> bool:
    if char in "‍️":
        return False
    return unicodedata.category(char) == "So" or ord(char) >= 0x1F000


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(text.strip()) if s]


_TRAILING_LIST_MARKER = re.compile(r"\s*(?:[-*+]|\d+[.)])\s*$")


def _tidy(sentence: str) -> str:
    """One line, no dangling list marker. Empty means "not usable".

    The sentence splitter breaks on terminal punctuation, and a numbered list
    written without one runs two items together: "...its fking default\\n4."
    keeps the next item's marker. Shown as an exemplar that reads as a
    formatting error rather than as their rhythm.
    """
    flat = " ".join(sentence.split())
    flat = _TRAILING_LIST_MARKER.sub("", flat)
    # Leading marker too, so the exemplar is the sentence and not the bullet.
    flat = _LIST_ITEM.sub("", flat, count=1).strip()
    return flat if len(words(flat)) >= 3 else ""


def representative_sentences(texts: Iterable[str], k: int = 4) -> list[str]:
    """Real sentences sitting closest to the corpus median length.

    These exist to replace a number in the prompt rather than to accompany it.
    Models follow an explicit length target poorly -- tokenizers count tokens,
    not words, so there is no reliable introspective access to a word count,
    and a *distributional* target like "average 11 words" is harder still
    because it requires planning variance across a whole draft.

    Showing four real sentences of the right shape carries the same
    information in a form the model can act on directly.
    """
    pool: list[str] = [
        cleaned for text in texts for sentence in sentences(text) if (cleaned := _tidy(sentence))
    ]
    if not pool:
        return []
    lengths = sorted(len(words(s)) for s in pool)
    median = lengths[len(lengths) // 2]
    pool.sort(key=lambda s: (abs(len(words(s)) - median), len(s)))
    return pool[:k]


def words(text: str) -> list[str]:
    return _WORD.findall(text)


# Function words are excluded from the *surfaced* lexicon even when they score
# well. They are genuine authorship signal -- that is what Burrows's Delta runs
# on -- but they are un-instructable: there is no useful way to tell a model
# "use `the` 0.3% more often". They stay in the corpus counts for Delta-style
# verification; they just never reach the prompt.
_FUNCTION_WORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have
    he her him his i if in is it its me my no not of on or our out she should so
    than that the their them then there these they this to up us was we were what
    when which who will with would you your il ll ve re don t s
    """.split()  # noqa: SIM905 - a wrapped block is far more readable than a 70-item literal
)


def _log_odds(corpus: Counter[str], baseline: Counter[str]) -> list[tuple[str, float]]:
    """Log-odds ratio with an informative Dirichlet prior (Monroe et al.)."""
    n_corpus = sum(corpus.values())
    n_base = sum(baseline.values()) or 1
    alpha_0 = sum(baseline.values()) * _PRIOR_STRENGTH
    scored: list[tuple[str, float]] = []
    for word, count in corpus.items():
        if count < 2 or word in _FUNCTION_WORDS:
            continue
        alpha = baseline.get(word, 0.5) * _PRIOR_STRENGTH
        num = (count + alpha) / (n_corpus + alpha_0 - count - alpha)
        den = (baseline.get(word, 0.5) + alpha) / (
            n_base + alpha_0 - baseline.get(word, 0.5) - alpha
        )
        delta = math.log(num) - math.log(den)
        variance = 1.0 / (count + alpha) + 1.0 / (baseline.get(word, 0.5) + alpha)
        scored.append((word, delta / math.sqrt(variance)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:_TOP_N]


def _count_oxford(texts: Sequence[str]) -> tuple[int, int]:
    used = candidates = 0
    for text in texts:
        for match in _OXFORD_CANDIDATE.finditer(text):
            candidates += 1
            if _OXFORD_PRESENT.search(match.group(0)):
                used += 1
    return used, candidates


def _emoji_stats(texts: Sequence[str]) -> tuple[list[tuple[str, int]], dict[str, int]]:
    counter: Counter[str] = Counter()
    position = {"initial": 0, "medial": 0, "terminal": 0}
    for text in texts:
        found = [(i, c) for i, c in enumerate(text) if is_emoji(c)]
        counter.update(c for _, c in found)
        stripped = text.rstrip()
        for index, _ in found:
            if index <= 1:
                position["initial"] += 1
            elif index >= len(stripped) - 2:
                position["terminal"] += 1
            else:
                position["medial"] += 1
    return counter.most_common(12), position


def analyse(texts: Iterable[str], register: str) -> Profile:
    """Compute the Tier A/B feature set for one register."""
    items = [t for t in texts if t and t.strip()]
    profile = Profile(register=register, samples=len(items))
    if not items:
        return profile

    total = len(items)
    all_words: Counter[str] = Counter()
    sentence_lengths: list[int] = []
    word_lengths: list[int] = []

    caps_start = ends_punct = has_emoji = exclaim = question = 0
    allcaps_tokens = 0
    hedge_hits = booster_hits = polite_hits = ask_hits = profanity_hits = 0
    first_person = 0
    list_using = 0
    ellipsis = double_dash = em_dash = 0
    contracted = expanded = missing_apostrophe = 0
    abbreviations_seen: set[str] = set()
    openers: Counter[str] = Counter()

    for text in items:
        stripped = text.strip()
        lowered = stripped.lower()

        if stripped[:1].isupper():
            caps_start += 1
        if stripped[-1:] in ".!?":
            ends_punct += 1
        if "!" in stripped:
            exclaim += 1
        if "?" in stripped:
            question += 1
        if any(is_emoji(c) for c in stripped):
            has_emoji += 1
        if _LIST_ITEM.search(stripped):
            list_using += 1

        toks = words(stripped)
        all_words.update(w.lower() for w in toks)
        word_lengths.extend(len(w) for w in toks)
        allcaps_tokens += sum(1 for w in toks if len(w) > 1 and w.isupper())
        if toks:
            openers[toks[0].lower()] += 1

        for sentence in sentences(stripped):
            count = len(words(sentence))
            if count:
                sentence_lengths.append(count)

        contracted += len(_CONTRACTED.findall(stripped))
        expanded += len(_EXPANDED.findall(stripped))
        # Per *message*, not per occurrence: the denominator below is the
        # message count and render states it as "% of captured samples". A
        # per-occurrence numerator over a per-message denominator can exceed
        # 1.0, and did -- three dropped apostrophes in one message read as 300%.
        missing_apostrophe += 1 if _MISSING_APOSTROPHE.search(stripped) else 0
        ellipsis += len(_ELLIPSIS.findall(stripped))
        double_dash += len(_DOUBLE_DASH.findall(stripped))
        em_dash += len(_EM_DASH.findall(stripped))

        hedge_hits += sum(1 for h in _HEDGES if h in lowered)
        booster_hits += sum(1 for b in _BOOSTERS if f" {b} " in f" {lowered} ")
        polite_hits += 1 if _POLITE.search(stripped) else 0
        ask_hits += 1 if _ASK.search(stripped) else 0
        profanity_hits += 1 if _PROFANITY.search(stripped) else 0
        first_person += len(_FIRST_PERSON.findall(stripped))
        abbreviations_seen.update(a for a in _ABBREVIATIONS if f" {a} " in f" {lowered} ")

    oxford_used, oxford_candidates = _count_oxford(items)
    total_words = sum(all_words.values()) or 1

    m = profile.measures
    # Artifacts: typing behaviour. Recorded so the profile can say "do not
    # reproduce these", never so it can imitate them.
    m["sentence_initial_caps"] = _rate(caps_start, total, artifact=True)
    m["terminal_punctuation"] = _rate(ends_punct, total, artifact=True)
    m["missing_apostrophes"] = _rate(missing_apostrophe, total, artifact=True)

    # Voice: transfers across registers.
    m["contraction_rate"] = _rate(contracted, contracted + expanded)
    m["exclamation_use"] = _rate(exclaim, total)
    m["question_use"] = _rate(question, total)
    m["emoji_use"] = _rate(has_emoji, total)
    m["allcaps_emphasis"] = _rate(allcaps_tokens, total_words)
    m["oxford_comma"] = _rate(oxford_used, oxford_candidates)
    m["ellipsis_per_msg"] = _rate(ellipsis, total)
    m["double_dash_per_msg"] = _rate(double_dash, total)
    m["em_dash_per_msg"] = _rate(em_dash, total)
    m["list_vs_prose"] = _rate(list_using, total)
    m["politeness_marker"] = _rate(polite_hits, total)
    m["indirect_ask"] = _rate(ask_hits, total)
    m["profanity"] = _rate(profanity_hits, total)
    m["first_person"] = _rate(first_person, total_words)

    # Tier B: pooled, and only stated when support is real.
    if hedge_hits >= _MIN_SUPPORT:
        m["hedging_per_msg"] = _rate(hedge_hits, total)
    if booster_hits >= _MIN_SUPPORT:
        m["intensifiers_per_msg"] = _rate(booster_hits, total)
    if sentence_lengths:
        m["mean_words_per_sentence"] = Measure(
            value=sum(sentence_lengths) / len(sentence_lengths),
            n=sum(sentence_lengths),
            d=len(sentence_lengths),
        )
    if word_lengths:
        m["mean_chars_per_word"] = Measure(
            value=sum(word_lengths) / len(word_lengths),
            n=sum(word_lengths),
            d=len(word_lengths),
        )

    profile.emoji, profile.emoji_position = _emoji_stats(items)
    profile.abbreviations = sorted(abbreviations_seen)
    profile.distinctive = _log_odds(all_words, _BASELINE)
    profile.openers = openers.most_common(10)
    # Twice, not once: a single occurrence is as likely to be a typo or a
    # quotation as it is to be vocabulary.
    profile.vocabulary = frozenset(w for w, c in all_words.items() if c >= 2)
    return profile
