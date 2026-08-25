"""The claims this plugin makes about bounded storage, tested rather than asserted."""

from __future__ import annotations

import contextlib
import random
import sqlite3
import time

from likeme import simhash, store


def _insert(con, text, register="cli-prompt", now=None):
    return store.insert_sample(
        con,
        text=text,
        register=register,
        source="test",
        now=now if now is not None else time.time(),
    )


def test_exact_duplicates_are_rejected(db):
    with store.connect(db, write=True) as con:
        assert _insert(con, "plz fix the login bug on the staging box")
        assert not _insert(con, "plz fix the login bug on the staging box")
        assert store.reject_counts(con)["exact-duplicate"] == 1


def test_near_duplicates_are_rejected(db):
    """Re-running a slight variant must not make it a defining trait."""
    with store.connect(db, write=True) as con:
        assert _insert(con, "please fix the failing tests in the payments module now")
        assert not _insert(con, "please fix the failing tests in the payments module today")
        assert store.reject_counts(con).get("near-duplicate") == 1


def test_near_duplicate_threshold_does_not_eat_distinct_prompts(db):
    """The threshold is tuned for short text; guard against it over-reaching."""
    distinct = [
        "plz fix the login bug its been broken since friday",
        "basily i want the button smaller and moved to the right",
        "can you write a reply to sara about tuesdays meeting",
        "i dont think we need the extra config lets just ship it",
        "update the readme with the new install steps please",
        "why is the test suite so slow on windows can we cache it",
        "add retry logic to the webhook handler with backoff",
        "the deploy failed again check the staging logs",
    ]
    with store.connect(db, write=True) as con:
        for text in distinct:
            assert _insert(con, text), f"wrongly rejected as duplicate: {text}"
        assert sum(store.counts_by_register(con).values()) == len(distinct)


def test_distinct_samples_are_not_treated_as_duplicates(db):
    with store.connect(db, write=True) as con:
        assert _insert(con, "plz fix the login bug its been broken since friday")
        assert _insert(con, "basily i want the button smaller and moved to the right")
        assert _insert(con, "can you write a reply to sara about tuesdays meeting")
    with store.connect(db) as con:
        assert sum(store.counts_by_register(con).values()) == 3


def test_text_budget_is_enforced_in_bytes(db):
    """The whole point: this must never grow into a 5 GB file."""
    rng = random.Random(1234)
    words = [f"w{i}" for i in range(4000)]
    with store.connect(db, write=True) as con:
        for i in range(4000):
            body = " ".join(rng.sample(words, 12))
            _insert(con, f"{body} number {i}")
            if store.should_compact(con):
                store.compact(con)
        store.compact(con)
        used = store.total_bytes(con)

    assert used <= store.TEXT_BUDGET_BYTES, f"{used} bytes exceeds budget"
    assert db.stat().st_size < 4 * 1024 * 1024


def test_retention_keeps_old_samples_not_just_recent_ones(db):
    """A ring buffer would lose every early sample. A reservoir must not."""
    day = 86400
    start = time.time() - 400 * day
    with store.connect(db, write=True) as con:
        for i in range(1500):
            _insert(
                con,
                f"sample number {i} about the deployment pipeline and config",
                now=start + i * day / 4,
            )
            if store.should_compact(con):
                store.compact(con)
        store.compact(con)
        rows = store.samples(con)

    assert rows, "corpus emptied itself"
    oldest_kept = min(r.ts for r in rows)
    newest_kept = max(r.ts for r in rows)
    span_days = (newest_kept - oldest_kept) / day
    assert span_days > 30, f"only kept a {span_days:.0f}-day window; that is a ring buffer"


def _varied(rng, n, prefix):
    """Distinct enough not to trip near-duplicate rejection."""
    verbs = ["fix", "rework", "drop", "cache", "retry", "inline", "split", "guard", "log", "defer"]
    nouns = ["parser", "queue", "socket", "cursor", "digest", "worker", "router", "schema"]
    where = ["staging", "prod", "the sandbox", "CI", "the edge nodes", "the replica"]
    why = ["keeps timing out", "leaks handles", "double fires", "blocks the loop", "drops events"]
    return [
        f"{prefix} {i} {rng.choice(verbs)} the {rng.choice(nouns)} "
        f"on {rng.choice(where)} because {rng.choice(nouns)} {rng.choice(why)}"
        for i in range(n)
    ]


def _varied_emails(rng, n):
    """Prose in a different register, varied enough to survive dedup."""
    who = ["Sara", "Tom", "Priya", "Alex", "Dana", "Omar", "Lena", "Ben"]
    day = ["Thursday", "Monday", "next week", "the 14th", "Friday morning"]
    ask = [
        "I can make {d} work if that still suits you",
        "could we push this to {d} instead",
        "{d} is fine on my end, though I may be a few minutes late",
        "I would rather not commit to {d} until the review lands",
    ]
    tail = [
        "Let me know either way and I will get it in the calendar.",
        "No rush on this, whenever you get a moment.",
        "Happy to hand this over if you would rather run it yourself.",
        "I have attached the notes from last time for context.",
    ]
    return [
        f"Hi {rng.choice(who)}, thanks for the note. "
        f"{rng.choice(ask).format(d=rng.choice(day))}. {rng.choice(tail)} Best, M. [{i}]"
        for i in range(n)
    ]


def test_per_register_floor_survives_a_flood(db):
    """23 code-review samples must not be drowned by thousands of CLI prompts."""
    rng = random.Random(99)
    with store.connect(db, write=True) as con:
        for text in _varied(rng, 30, "review note"):
            _insert(con, text, register="code-review")
        for text in _varied(rng, 3000, "prompt"):
            _insert(con, text)
            if store.should_compact(con):
                store.compact(con)
        store.compact(con)
        counts = store.counts_by_register(con)

    assert counts.get("code-review", 0) >= 20, counts


def test_minority_register_is_not_deleted_as_an_outlier(db):
    """Regression: outlier scoring must be per-register, never corpus-wide.

    Emails are *meant* to look nothing like terminal prompts. Scoring them
    against a prompt-dominated corpus flagged every one of them as anomalous
    and deleted exactly the in-register data the profile depends on.
    """
    rng = random.Random(5)
    with store.connect(db, write=True) as con:
        for text in _varied_emails(rng, 80):
            _insert(con, text, register="email")
        for text in _varied(rng, 600, "prompt"):
            _insert(con, text)
            if store.should_compact(con):
                store.compact(con)
        store.compact(con)
        counts = store.counts_by_register(con)

    assert counts.get("email", 0) >= 20, f"email register was wiped: {counts}"


def test_eviction_score_prefers_recent(db):
    """Older samples should on average score higher, i.e. be evicted first."""
    rng = random.Random(7)
    now = time.time()
    old = [store.eviction_score(now - 365 * 86400, rng) for _ in range(400)]
    new = [store.eviction_score(now, rng) for _ in range(400)]
    assert sum(old) / len(old) > sum(new) / len(new)


def test_eviction_score_is_finite_across_decades(db):
    """The log-space form exists to stop u**(1/w) underflowing to zero."""
    now = time.time()
    for age_days in (0, 90, 365, 3650):
        for _ in range(50):
            value = store.eviction_score(now - age_days * 86400)
            assert value == value  # not NaN
            assert abs(value) < 1e6


def test_preferences_are_stored_separately_and_deduped(db):
    with store.connect(db, write=True) as con:
        assert store.add_preference(con, "make it shorter", time.time())
        assert not store.add_preference(con, "make it shorter", time.time())
        assert store.preferences(con) == ["make it shorter"]
        assert sum(store.counts_by_register(con).values()) == 0


def test_forget_removes_matching_samples(db):
    with store.connect(db, write=True) as con:
        _insert(con, "the acme migration needs a rollback plan before friday")
        _insert(con, "unrelated prompt about the css grid layout on mobile")
    with store.connect(db, write=True) as con:
        assert store.forget(con, "acme") == 1
    with store.connect(db) as con:
        assert sum(store.counts_by_register(con).values()) == 1


def test_rejected_text_is_never_stored(db):
    with store.connect(db, write=True) as con:
        store.record_reject(con, "secret:openai", time.time())
    raw = db.read_bytes()
    assert b"secret:openai" in raw  # the reason is stored
    with store.connect(db) as con:
        cols = [r[1] for r in con.execute("PRAGMA table_info(rejects)")]
    assert "text" not in cols, "rejects table must not have a text column"


def test_wal_mode_is_active(db):
    with store.connect(db) as con:
        mode = con.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() in {"wal", "truncate"}


def test_integrity_after_many_writes(db):
    with store.connect(db, write=True) as con:
        for i in range(200):
            _insert(con, f"prompt {i} about refactoring the notification service worker")
    with store.connect(db) as con:
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_simhash_signed_roundtrip():
    """SQLite INTEGER is signed 64-bit; the fold must be lossless."""
    for text in ("hello world this is a test", "another totally different string here"):
        value = simhash.simhash(text)
        assert simhash.from_signed(simhash.to_signed(value)) == value


class _BoomError(RuntimeError):
    pass


def test_connect_rolls_back_on_failure(db):
    def explode(con):
        _insert(con, "this insert should be rolled back by the raise below")
        raise _BoomError

    with contextlib.suppress(_BoomError), store.connect(db, write=True) as con:
        explode(con)
    with store.connect(db) as con:
        assert sum(store.counts_by_register(con).values()) == 0


def test_schema_is_created_on_a_read_only_open(db):
    with store.connect(db) as con:
        assert isinstance(con, sqlite3.Connection)
        assert store.total_bytes(con) == 0


def test_a_pre_existing_corpus_gains_new_tables_without_losing_rows(db):
    """Schema migration, which is what bites during long-term use.

    The store is opened against a database written by an older version on
    every upgrade. New tables have to appear and old rows have to survive,
    or a corpus built over months is silently reset by a version bump.
    """
    import sqlite3

    # A database as an older version left it: no `generations` table.
    db.parent.mkdir(parents=True, exist_ok=True)
    old = sqlite3.connect(db)
    old.executescript("""
        CREATE TABLE samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
            register TEXT NOT NULL, source TEXT NOT NULL, text TEXT NOT NULL,
            norm_hash TEXT NOT NULL UNIQUE, simhash INTEGER NOT NULL,
            tier TEXT NOT NULL, score REAL NOT NULL);
        CREATE TABLE prefs (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
            text TEXT NOT NULL UNIQUE);
    """)
    old.execute(
        "INSERT INTO samples (ts, register, source, text, norm_hash, simhash, tier, score)"
        " VALUES (1.0, 'email', 'manual', 'writing from before the upgrade', 'h1', 7,"
        " 'recent', 0.5)"
    )
    old.execute("INSERT INTO prefs (ts, text) VALUES (1.0, 'keep it short')")
    old.commit()
    old.close()

    with store.connect(db, write=True) as con:
        kept = store.samples(con)
        assert [s.text for s in kept] == ["writing from before the upgrade"]
        assert store.preferences(con) == ["keep it short"]
        # The new table exists and is usable rather than merely present.
        store.record_generation(con, draft="a draft", register="email", now=2.0)
        assert store.attach_correction(con, "their rewrite", register="email")
        pairs = store.generations(con, corrected_only=True)
        assert [(g.draft, g.final) for g in pairs] == [("a draft", "their rewrite")]
