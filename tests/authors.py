"""Contrasting author corpora shared by the style tests.

Four voices, ~100 words each -- roughly the scale likeme really operates
at, not the thousands of words classical stylometry assumes. Kept in one
place so the fingerprint tests and the scoring tests are arguing about the
same evidence.
"""

from __future__ import annotations

# The real user: terse, lowercase, L2 English, heavy typos.
TERSE_L2 = [
    "but it sgokd be a commit message it says sruff unlrelated ?",
    "tbh i read ur replay and i dotn know where is the commit message likeme suggest",
    "my first is from hetzner but im trying to get on saudi but its fking expsianvie.",
    "i built everythin my self and tbh i domt know im stil tihniing.",
    "i send .patch and im trying to impl 2 model freemium and charge",
    "tbh the hardest is to get good server and amd its fking default",
    "the office env and the pelepoke who work on it, like its muulitple team",
    "its just lack of ideas and motifivation.",
    "can now write a commet message like show me exmaple",
    "yes i totlty disagree and let not get back tpo this plz.",
]

# Generic assistant prose -- the voice likeme exists to avoid.
ASSISTANT = [
    "I've merged the pull request and cut a new release for you.",
    "The parser was double-encoding the body on each retry attempt.",
    "Let me know if you would like me to adjust the configuration further.",
    "This change simplifies the error handling and removes the extra flag.",
    "I have updated the documentation to reflect the new installation steps.",
    "The test suite now runs considerably faster on Windows machines.",
    "Please review the changes and let me know if anything looks incorrect.",
    "I refactored the retry loop so the encoding happens only once.",
    "The timeout on the health check has been tightened accordingly.",
    "It would be worth considering whether the cache should be invalidated.",
]

# Formal, hedged, long-sentence business prose.
FORMAL = [
    "Following our discussion on Tuesday, I wanted to set out the position in more detail.",
    "It may be worth revisiting the assumptions underlying the forecast before we commit.",
    "I would be grateful if you could confirm whether the revised terms remain acceptable.",
    "There are, I think, two separate questions here, and they are being conflated somewhat.",
    "My preference would be to defer the decision until the audit has concluded.",
    "Whilst I appreciate the urgency, the risk of proceeding without sign-off seems large.",
    "Please find attached the summary I mentioned, together with the supporting figures.",
    "I have taken the liberty of circulating this to the wider group for comment.",
    "On reflection, the second option appears to carry rather fewer downsides.",
    "I shall be travelling next week but will pick this up on my return.",
]

# Punchy native-English developer chat.
DEV_CHAT = [
    "yeah that works, ship it",
    "nah the cache is fine, problem's the retry loop",
    "gimme 5, looking at it now",
    "lol that's been broken for months",
    "ok pushed. should be green in a sec",
    "wait why is this even calling the api twice",
    "fixed. dumb typo in the config",
    "can you take a look? i'm stuck on the auth bit",
    "honestly just rip it out, nobody uses it",
    "done. moving on to the parser thing",
]

AUTHORS = {
    "terse_l2": TERSE_L2,
    "assistant": ASSISTANT,
    "formal": FORMAL,
    "dev_chat": DEV_CHAT,
}
