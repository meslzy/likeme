from __future__ import annotations

from likeme import antivoice, metrics, render

CLI_SAMPLES = [
    "plz fix the login bug its been broken since friday",
    "basily i want the button smaller and moved to the right",
    "can you write a reply to sara about tuesdays meeting",
    "i dont think we need the extra config lets just ship it",
    "update the readme with the new install steps",
    "why is the test suite so slow on windows",
]


def _profile():
    return metrics.analyse(CLI_SAMPLES, "cli-prompt")


def test_artifacts_are_measured_and_flagged():
    profile = _profile()
    lowercase = profile.measures["sentence_initial_caps"]
    assert lowercase.value == 0.0, "these samples are all lowercase"
    assert lowercase.artifact, "capitalisation is typing behaviour, not voice"
    assert profile.measures["missing_apostrophes"].artifact


def test_voice_measures_are_not_flagged_as_artifacts():
    profile = _profile()
    for key in ("contraction_rate", "emoji_use", "oxford_comma", "list_vs_prose"):
        assert not profile.measures[key].artifact, key


def test_distinctive_vocabulary_surfaces_idiosyncratic_words():
    """Raw frequency and tf-idf return stopwords here; log-odds should not.

    Needs a realistic corpus: a word seen once is not evidence, so the
    signature words have to actually recur before the method can find them.
    """
    corpus = [
        "plz fix the login bug its been broken since friday",
        "plz look at the staging deploy it keeps failing",
        "basily i want the button smaller and moved right",
        "basily we should drop that feature flag now",
        "plz update the readme with the install steps",
        "basily the retry logic needs a backoff",
        "can you check the logs on the worker plz",
        "basily this is what i meant about the schema",
        "i dont think we need the extra config",
        "the tests are slow on windows can we cache",
        "update the changelog before the release",
        "why does the router drop events under load",
    ]
    profile = metrics.analyse(corpus, "cli-prompt")
    top = [w for w, _ in profile.distinctive[:8]]
    assert "plz" in top, top
    assert "basily" in top, top
    assert not {"the", "we", "i", "can"} & set(top), f"function words in lexicon: {top}"


def test_contraction_rate_uses_opportunities_as_denominator():
    """Not per-1000-words, which is confounded with length."""
    profile = metrics.analyse(["i dont think we cant do it", "i do not think we cannot"], "x")
    measure = profile.measures["contraction_rate"]
    assert measure.d == 4, "denominator should count contraction opportunities"
    assert 0.0 < measure.value < 1.0


def test_injection_forces_a_persona_switch_not_a_style_hint():
    text = render.build(name="Mohammed", profile=_profile(), target_register="email")
    lowered = text.lower()
    assert "you are not the assistant" in lowered
    assert "under their own name" in lowered


def test_injection_warns_about_register_transfer():
    text = render.build(name="M", profile=_profile(), target_register="email")
    lowered = text.lower()
    assert "register" in lowered
    assert "artifacts of typing fast" in lowered
    assert "spell correctly, capitalise, and punctuate" in lowered


def test_register_transfer_separates_fixing_mechanics_from_rewriting_the_voice():
    """Correcting typos must not license rewriting the person.

    A model told to clean writing up drifts toward formal, impersonal,
    Western-professional English: it flattens idiom, raises formality and
    strips first-person expression, and the writer does not notice because
    the meaning survived. Telling it only to "spell correctly" invites that.
    """
    text = render.build(name="M", profile=_profile(), target_register="email")
    lowered = text.lower()
    assert "do not fix the voice" in lowered
    assert "non-native phrasing" in lowered
    assert "competent business english" in lowered


def test_injection_carries_the_anti_voice_list():
    text = render.build(name="M", profile=_profile(), target_register="email")
    assert "delve" in text
    assert "tapestry" in text
    assert "It's not X, it's Y" in text
    assert "Vary sentence length" in text


def test_habits_are_stated_as_rules_not_percentages():
    """This test used to assert the opposite, and the opposite was wrong.

    The original design principle was "models follow numbers far better than
    adjectives". The first half holds -- vague adjectives are useless -- but
    the conclusion does not: a model complies well with a decision it makes
    once per sentence and badly with a distributional target over a whole
    draft. Asked for 16 words, 5 of 26 tested models produced more than twice
    that. So the percentages became imperatives.
    """
    text = render.build(name="M", profile=_profile(), target_register="email")
    assert "Habits, measured" in text
    assert any(band in text for band in ("Never", "Rarely", "Sometimes", "Usually", "Always"))
    # The evidence behind each rule is still shown, as a count.
    assert "/6)" in text or "/5)" in text


def test_sentence_length_is_shown_not_stated():
    """A target average is the least followable instruction in the whole prompt."""
    rhythm = metrics.representative_sentences(CLI_SAMPLES)
    text = render.build(name="M", profile=_profile(), target_register="email", rhythm=rhythm)
    assert "Sentence rhythm" in text
    assert "average words per sentence" not in text
    assert any(s in text for s in rhythm)


def test_exemplars_are_capped():
    """Five is inherited, not verified -- see the module docstring."""
    many = [f"sample number {i} about the deployment" for i in range(50)]
    text = render.build(name="M", profile=_profile(), target_register="email", exemplars=many)
    present = sum(1 for s in many if s in text)
    assert present <= render.MAX_EXEMPLARS


def test_stated_preferences_outrank_inference():
    text = render.build(
        name="M",
        profile=_profile(),
        target_register="email",
        preferences=["make it shorter", "no bullet points"],
    )
    assert "make it shorter" in text
    assert "stated preferences" in text.lower()


def test_injection_stays_within_budget():
    huge = [f"a fairly long sample number {i} that goes on for a while" for i in range(500)]
    text = render.build(
        name="M",
        profile=_profile(),
        target_register="email",
        exemplars=huge,
        preferences=huge,
        profile_md="x" * 20000,
    )
    assert len(text) <= render.INJECTION_BUDGET_CHARS


def test_no_register_contrast_when_source_equals_target():
    text = render.build(
        name="M",
        profile=metrics.analyse(CLI_SAMPLES, "email"),
        target_register="email",
        source_register="email",
    )
    assert "Register transfer" not in text


def test_anti_voice_block_is_not_a_detector():
    """It is a generation blocklist. Guard the docstring intent explicitly."""
    assert "delve" in antivoice.BANNED_WORDS
    assert any("not X" in c for c in antivoice.BANNED_CONSTRUCTIONS)


def test_oversized_profile_md_never_costs_the_closing_instruction():
    """profile.md is the only unbounded input, so it absorbs the budget.

    Truncating the tail instead used to delete the anti-voice list, the
    exemplars and the final instruction -- leaving a prompt that described a
    voice and never asked for anything to be written in it.
    """
    text = render.build(
        name="M",
        profile=_profile(),
        target_register="email",
        exemplars=CLI_SAMPLES,
        profile_md="x" * 20000,
    )
    assert len(text) <= render.INJECTION_BUDGET_CHARS
    assert "## Now write" in text
    assert "Anti-voice" in text
    assert "samples they wrote" in text


def test_small_profile_md_survives_intact():
    text = render.build(
        name="M",
        profile=_profile(),
        target_register="email",
        profile_md="## Voice\nOpens with the ask, no greeting.",
    )
    assert "Opens with the ask, no greeting." in text
    assert "truncated" not in text


def test_banned_words_the_user_actually_writes_are_dropped():
    """The section claims these are absent from their writing. It has to be true."""
    profile = metrics.analyse(
        ["we should leverage the cache", "lets leverage it again", "leverage the index too"],
        "cli-prompt",
    )
    assert "leverage" in profile.vocabulary
    text = render.build(name="M", profile=profile, target_register="email")
    banned_line = next(ln for ln in text.splitlines() if ln.startswith("Banned words:"))
    assert "leverage" not in banned_line
    assert "delve" in banned_line, "the rest of the list is untouched"


def test_antivoice_still_bans_words_the_user_never_writes():
    text = render.build(name="M", profile=_profile(), target_register="email")
    banned_line = next(ln for ln in text.splitlines() if ln.startswith("Banned words:"))
    for word in ("delve", "leverage", "robust"):
        assert word in banned_line


def test_register_carried_habits_are_suppressed_on_transfer():
    """Punctuation habits measured in a terminal are facts about keyboards.

    Cross-genre authorship work finds genre-specific punctuation to be the
    worst non-transferring feature there is; ignoring the domain shift costs
    up to 55 points of attribution accuracy, and suppressing it explicitly
    recovers nearly all of that. Carrying "never uses an em-dash" from CLI
    prompts into an email is exactly the failure.
    """
    profile = _profile()
    transferred = render.build(
        name="M", profile=profile, target_register="email", source_register="cli-prompt"
    )
    assert "use an em-dash" not in transferred.split("Deliberately not listed")[0]
    assert "Deliberately not listed" in transferred
    assert "belong to that" in transferred


def test_register_carried_habits_are_kept_when_not_transferring():
    same = render.build(
        name="M",
        profile=metrics.analyse(CLI_SAMPLES, "email"),
        target_register="email",
        source_register="email",
    )
    assert "use an em-dash" in same
    assert "Deliberately not listed" not in same


def test_habits_that_travel_survive_the_transfer():
    """Suppression must be narrow, or it removes the voice along with the noise."""
    transferred = render.build(
        name="M", profile=_profile(), target_register="email", source_register="cli-prompt"
    )
    # Only habits with enough support are stated at all -- hedging and
    # intensifiers are gated on a minimum count, so a six-sample profile does
    # not carry them. These three always survive.
    for label in ("say please", "reach for a bullet list", "ask a question"):
        assert label in transferred


def test_corrections_outrank_and_appear_before_preferences():
    text = render.build(
        name="M",
        profile=_profile(),
        target_register="email",
        corrections=[("I have merged the pull request for you.", "merged it, shout if odd")],
        preferences=["make it shorter"],
    )
    assert "Where you got it wrong before" in text
    assert "merged it, shout if odd" in text
    assert text.index("Where you got it wrong") < text.index("make it shorter")
