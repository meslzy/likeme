"""Bounded, concurrency-safe corpus.

SQLite rather than a JSON blob or JSONL because several Claude Code sessions
run the capture hook at once:

* A JSON blob has an unfixable lost-update race even with atomic replace.
* JSONL append is atomic on POSIX via O_APPEND, but not on Windows: CPython's
  ``open(p, "a")`` goes through the MS CRT, which does not guarantee Win32
  FILE_APPEND_DATA semantics and silently interleaves on multi-KB writes.

Retention caps *bytes*, not rows -- rows do not bound a file's size.
"""

from __future__ import annotations

import contextlib
import math
import random
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from likeme import outliers, simhash

SCHEMA_VERSION = 1

# Total budget for sample text. ~2-4k short samples; keeps the DB near 1 MB.
TEXT_BUDGET_BYTES = 256 * 1024

RECENT_CAPACITY = 150
RESERVOIR_CAPACITY = 250

# Guaranteed floor per register, so 23 code-review samples are not drowned by
# 10,000 CLI prompts.
REGISTER_FLOOR = 40

COMPACT_EVERY = 25

# 90-day half-life: a sample from 90 days ago is half as likely to survive as
# one from today.
HALF_LIFE_SECONDS = 90 * 86400
LAMBDA = math.log(2) / HALF_LIFE_SECONDS
# Fixed landmark (Cormode forward decay) so stored scores never need
# recomputing as time passes.
LANDMARK = 1_700_000_000

TIER_RECENT = "recent"
TIER_RESERVOIR = "reservoir"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL    NOT NULL,
    register  TEXT    NOT NULL,
    source    TEXT    NOT NULL,
    text      TEXT    NOT NULL,
    norm_hash TEXT    NOT NULL UNIQUE,
    simhash   INTEGER NOT NULL,
    tier      TEXT    NOT NULL,
    score     REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS samples_tier_score ON samples(tier, score);
CREATE INDEX IF NOT EXISTS samples_register  ON samples(register);
CREATE INDEX IF NOT EXISTS samples_ts        ON samples(ts);

CREATE TABLE IF NOT EXISTS prefs (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ts   REAL NOT NULL,
    text TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS rejects (
    reason TEXT PRIMARY KEY,
    n      INTEGER NOT NULL DEFAULT 0,
    last_ts REAL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- What the model produced, and what the user was actually willing to send.
--
-- Both halves, which is the point. The skill used to say the rejected draft
-- "is not worth keeping, only the version they were willing to send" -- but a
-- (draft, rewrite) pair is a contrastive pair with the content held constant
-- and only the style varying, which is the most informative object this tool
-- can obtain. Methods built on exactly this shape beat few-shot prompting by
-- ~19 points from fewer than ten examples, by treating the user's version as
-- preferred over the model's own output.
--
-- `final` is NULL when a draft was recorded but never corrected: still useful,
-- because an uncorrected draft is weak evidence the voice was close, and
-- because it gives `eval` a supply of known not-the-user text for the floor.
CREATE TABLE IF NOT EXISTS generations (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL    NOT NULL,
    register TEXT    NOT NULL,
    task     TEXT    NOT NULL DEFAULT '',
    draft    TEXT    NOT NULL,
    final    TEXT,
    score    REAL
);
CREATE INDEX IF NOT EXISTS generations_ts ON generations(ts);
"""


@dataclass(frozen=True)
class Sample:
    id: int
    ts: float
    register: str
    source: str
    text: str


def eviction_score(now: float, rng: random.Random | None = None) -> float:
    """A-Res weighted reservoir key with forward decay, in log space.

    The natural A-Res key is ``u ** (1 / w)``, which underflows to zero for any
    realistic weight. Taking logs twice gives an order-equivalent score whose
    terms stay ordinary floats forever:

        ln k = ln(u) / w  ->  score = ln(-ln u) - lambda * (t - LANDMARK)

    Largest score corresponds to smallest key, so eviction takes the maximum.
    """
    source = rng or random
    # random() can return 0.0; nudge away from the log singularity.
    u = max(source.random(), 1e-18)
    return math.log(-math.log(u)) - LAMBDA * (now - LANDMARK)


@contextmanager
def connect(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    """Open the corpus with the pragmas that actually matter.

    ``BEGIN IMMEDIATE`` matters more than WAL. A deferred transaction that
    reads and then upgrades to a write gets SQLITE_BUSY immediately, bypassing
    busy_timeout entirely -- the busy handler is not invoked for lock upgrades
    because backing off could deadlock. That is the usual cause of "database is
    locked despite a timeout".
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    try:
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            # WAL's -shm wal-index is memory-mapped, so it is unsupported on
            # network filesystems. Fall back rather than fail.
            con.execute("PRAGMA journal_mode=TRUNCATE")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=3000")
        con.execute("PRAGMA wal_autocheckpoint=200")
        con.executescript(_SCHEMA)
        if write:
            con.execute("BEGIN IMMEDIATE")
        yield con
        if write:
            con.execute("COMMIT")
    except BaseException:
        if write:
            with contextlib.suppress(sqlite3.Error):
                con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def _meta_get(con: sqlite3.Connection, key: str, default: str = "0") -> str:
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def _meta_set(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def record_reject(con: sqlite3.Connection, reason: str, now: float) -> None:
    con.execute(
        "INSERT INTO rejects(reason, n, last_ts) VALUES(?, 1, ?) "
        "ON CONFLICT(reason) DO UPDATE SET n = n + 1, last_ts = excluded.last_ts",
        (reason, now),
    )


def add_preference(con: sqlite3.Connection, text: str, now: float) -> bool:
    cur = con.execute(
        "INSERT OR IGNORE INTO prefs(ts, text) VALUES(?, ?)",
        (now, text),
    )
    # Keep the most recent 200; these are small and high-value.
    con.execute(
        "DELETE FROM prefs WHERE id NOT IN (SELECT id FROM prefs ORDER BY ts DESC LIMIT 200)"
    )
    return cur.rowcount > 0


def is_near_duplicate(con: sqlite3.Connection, fingerprint: int) -> bool:
    """Compare against every kept fingerprint. A few hundred XORs is free."""
    for row in con.execute("SELECT simhash FROM samples"):
        stored = simhash.from_signed(row["simhash"])
        if simhash.hamming(stored, fingerprint) <= simhash.NEAR_DUPLICATE_DISTANCE:
            return True
    return False


def insert_sample(
    con: sqlite3.Connection,
    *,
    text: str,
    register: str,
    source: str,
    now: float,
    rng: random.Random | None = None,
) -> bool:
    """Insert one screened sample. Returns False if it was a duplicate."""
    # Exact check first. It is an indexed lookup rather than a scan of every
    # stored fingerprint, and it reports the accurate reason -- identical text
    # has an identical SimHash, so the near-duplicate branch would otherwise
    # swallow every exact repeat and mislabel it.
    digest = simhash.norm_hash(text)
    if con.execute("SELECT 1 FROM samples WHERE norm_hash = ?", (digest,)).fetchone():
        record_reject(con, "exact-duplicate", now)
        return False

    fingerprint = simhash.simhash(text)
    if is_near_duplicate(con, fingerprint):
        record_reject(con, "near-duplicate", now)
        return False

    cur = con.execute(
        "INSERT OR IGNORE INTO samples"
        "(ts, register, source, text, norm_hash, simhash, tier, score) "
        "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
        (
            now,
            register,
            source,
            text,
            digest,
            simhash.to_signed(fingerprint),
            TIER_RECENT,
            eviction_score(now, rng),
        ),
    )
    if cur.rowcount == 0:
        # Lost a race with a concurrent session inserting the same text.
        record_reject(con, "exact-duplicate", now)
        return False

    n = int(_meta_get(con, "inserts_since_compact")) + 1
    _meta_set(con, "inserts_since_compact", str(n))
    _meta_set(con, "schema_version", str(SCHEMA_VERSION))
    return True


def should_compact(con: sqlite3.Connection) -> bool:
    return int(_meta_get(con, "inserts_since_compact")) >= COMPACT_EVERY


def compact(con: sqlite3.Connection, now: float | None = None) -> dict[str, int]:
    """Enforce the tier capacities and the global byte budget.

    Samples age out of ``recent`` into ``reservoir``, where survival is decided
    by the decayed A-Res score rather than by arrival order. That is what stops
    one busy week of "fix the test" from erasing a year of writing.
    """
    now = time.time() if now is None else now
    stats = {"demoted": 0, "evicted_reservoir": 0, "evicted_budget": 0, "evicted_outlier": 0}

    stats["evicted_outlier"] = _evict_outliers(con, now)

    # Anything beyond the newest RECENT_CAPACITY rows falls back to the
    # reservoir and competes on score.
    demoted = con.execute(
        "UPDATE samples SET tier = ? WHERE tier = ? AND id NOT IN "
        "(SELECT id FROM samples WHERE tier = ? ORDER BY ts DESC LIMIT ?)",
        (TIER_RESERVOIR, TIER_RECENT, TIER_RECENT, RECENT_CAPACITY),
    )
    stats["demoted"] = demoted.rowcount

    protected = _protected_ids(con)
    stats["evicted_reservoir"] = _evict_reservoir(con, protected)
    stats["evicted_budget"] = _evict_to_budget(con, protected)

    _meta_set(con, "inserts_since_compact", "0")
    _meta_set(con, "last_compact", str(now))
    return stats


def _evict_outliers(con: sqlite3.Connection, now: float) -> int:
    """Drop samples that do not look like the rest of the user's writing.

    Runs at compaction rather than on admission, because it needs corpus-wide
    statistics that a single incoming sample cannot provide.

    Scored **within each register, never across the whole corpus**. Registers
    differ from each other by design -- an email is meant to look nothing like
    a terminal prompt -- so a global comparison would flag every sample of the
    minority register as an outlier and delete precisely the in-register data
    that makes the profile worth having. Comparing emails to emails is the
    only version of this that means anything.
    """
    removed = 0
    registers = [r["register"] for r in con.execute("SELECT DISTINCT register FROM samples")]
    for register in registers:
        rows = con.execute(
            "SELECT id, text FROM samples WHERE register = ? ORDER BY id", (register,)
        ).fetchall()
        if len(rows) < outliers.MIN_CORPUS:
            continue
        found = outliers.score_all([r["text"] for r in rows])
        if not found:
            continue
        doomed = [int(rows[o.index]["id"]) for o in found]
        for _ in doomed:
            record_reject(con, "outlier", now)
        removed += _delete(con, doomed)
    return removed


def _protected_ids(con: sqlite3.Connection) -> set[int]:
    """Per-register floor: the newest REGISTER_FLOOR rows of each register."""
    protected: set[int] = set()
    for row in con.execute("SELECT DISTINCT register FROM samples"):
        ids = con.execute(
            "SELECT id FROM samples WHERE register = ? ORDER BY ts DESC LIMIT ?",
            (row["register"], REGISTER_FLOOR),
        )
        protected.update(int(r["id"]) for r in ids)
    return protected


def _delete(con: sqlite3.Connection, ids: Sequence[int]) -> int:
    if not ids:
        return 0
    placeholders = ",".join("?" * len(ids))
    con.execute(f"DELETE FROM samples WHERE id IN ({placeholders})", tuple(ids))  # noqa: S608
    return len(ids)


def _evict_reservoir(con: sqlite3.Connection, protected: set[int]) -> int:
    rows = con.execute(
        "SELECT id FROM samples WHERE tier = ? ORDER BY score DESC",
        (TIER_RESERVOIR,),
    ).fetchall()
    surplus = len(rows) - RESERVOIR_CAPACITY
    if surplus <= 0:
        return 0
    # Highest score == smallest reservoir key == first to go.
    doomed = [int(r["id"]) for r in rows if int(r["id"]) not in protected][:surplus]
    return _delete(con, doomed)


def _evict_to_budget(con: sqlite3.Connection, protected: set[int]) -> int:
    total = total_bytes(con)
    if total <= TEXT_BUDGET_BYTES:
        return 0
    rows = con.execute(
        "SELECT id, length(text) AS n FROM samples WHERE tier = ? ORDER BY score DESC",
        (TIER_RESERVOIR,),
    ).fetchall()
    doomed: list[int] = []
    for row in rows:
        if total <= TEXT_BUDGET_BYTES:
            break
        if int(row["id"]) in protected:
            continue
        doomed.append(int(row["id"]))
        total -= int(row["n"])
    return _delete(con, doomed)


def total_bytes(con: sqlite3.Connection) -> int:
    row = con.execute("SELECT COALESCE(SUM(length(text)), 0) AS n FROM samples").fetchone()
    return int(row["n"])


def counts_by_register(con: sqlite3.Connection) -> dict[str, int]:
    return {
        r["register"]: int(r["n"])
        for r in con.execute(
            "SELECT register, COUNT(*) AS n FROM samples GROUP BY register ORDER BY n DESC"
        )
    }


def reject_counts(con: sqlite3.Connection) -> dict[str, int]:
    return {
        r["reason"]: int(r["n"])
        for r in con.execute("SELECT reason, n FROM rejects ORDER BY n DESC")
    }


def preferences(con: sqlite3.Connection, limit: int = 50) -> list[str]:
    return [
        r["text"] for r in con.execute("SELECT text FROM prefs ORDER BY ts DESC LIMIT ?", (limit,))
    ]


# --------------------------------------------------------------------------
# generations: what the model wrote, and what the user replaced it with


@dataclass(frozen=True)
class Generation:
    id: int
    ts: float
    register: str
    task: str
    draft: str
    final: str | None

    @property
    def corrected(self) -> bool:
        """Did the user rewrite it? The pair is only contrastive if so."""
        return bool(self.final and self.final.strip() and self.final.strip() != self.draft.strip())


def record_generation(
    con: sqlite3.Connection,
    *,
    draft: str,
    register: str,
    now: float,
    task: str = "",
    final: str | None = None,
) -> int:
    cur = con.execute(
        "INSERT INTO generations (ts, register, task, draft, final) VALUES (?, ?, ?, ?, ?)",
        (now, register, task, draft, final),
    )
    return int(cur.lastrowid or 0)


def attach_correction(con: sqlite3.Connection, final: str, *, register: str | None = None) -> int:
    """Attach a rewrite to the most recent uncorrected draft.

    Matching on recency rather than asking the user to identify the draft:
    the correction arrives moments after the draft, and demanding an id would
    put friction on the single highest-value action in the whole tool.
    """
    sql = "SELECT id FROM generations WHERE final IS NULL"
    params: list[object] = []
    if register:
        sql += " AND register = ?"
        params.append(register)
    sql += " ORDER BY ts DESC LIMIT 1"
    row = con.execute(sql, params).fetchone()
    if row is None:
        return 0
    con.execute("UPDATE generations SET final = ? WHERE id = ?", (final, row["id"]))
    return int(row["id"])


def generations(
    con: sqlite3.Connection,
    *,
    register: str | None = None,
    corrected_only: bool = False,
    limit: int = 50,
) -> list[Generation]:
    sql = "SELECT id, ts, register, task, draft, final FROM generations"
    clauses: list[str] = []
    params: list[object] = []
    if register:
        clauses.append("register = ?")
        params.append(register)
    if corrected_only:
        clauses.append("final IS NOT NULL")
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY ts DESC LIMIT ?"
    params.append(limit)
    rows = [
        Generation(
            id=int(r["id"]),
            ts=float(r["ts"]),
            register=r["register"],
            task=r["task"],
            draft=r["draft"],
            final=r["final"],
        )
        for r in con.execute(sql, params)
    ]
    return [g for g in rows if g.corrected] if corrected_only else rows


def samples(
    con: sqlite3.Connection,
    *,
    register: str | None = None,
    limit: int | None = None,
) -> list[Sample]:
    sql = "SELECT id, ts, register, source, text FROM samples"
    params: list[object] = []
    if register:
        sql += " WHERE register = ?"
        params.append(register)
    sql += " ORDER BY ts DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(limit)
    return [
        Sample(
            id=int(r["id"]),
            ts=float(r["ts"]),
            register=r["register"],
            source=r["source"],
            text=r["text"],
        )
        for r in con.execute(sql, tuple(params))
    ]


def length_percentile(con: sqlite3.Connection, pct: float = 0.95) -> int | None:
    """The user's own p95 sample length, for calibrated paste detection."""
    rows = con.execute("SELECT length(text) AS n FROM samples ORDER BY n").fetchall()
    if len(rows) < 30:
        return None
    index = min(len(rows) - 1, int(len(rows) * pct))
    return int(rows[index]["n"])


def forget(con: sqlite3.Connection, needle: str) -> int:
    cur = con.execute("DELETE FROM samples WHERE text LIKE ?", (f"%{needle}%",))
    return cur.rowcount
