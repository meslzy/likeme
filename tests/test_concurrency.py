"""Concurrent writers.

This is the scenario that ruled out a JSON blob: several Claude Code sessions
open at once, each running the capture hook on every prompt. A read-modify-
write of a whole file loses updates and can truncate the corpus to nothing.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

WORKER = textwrap.dedent(
    """
    import sys, time, random
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from likeme import store

    db = Path(sys.argv[2])
    tag = sys.argv[3]
    n = int(sys.argv[4])
    # Disjoint vocabulary per worker, so near-duplicate rejection cannot fire
    # across workers and confound the thing this test is measuring.
    w = int(tag[1:])
    words = [f"{tag}tok{w * 100 + j}" for j in range(40)]
    rng = random.Random(w)
    ok = 0
    for i in range(n):
        picks = rng.sample(words, 6)
        text = f"{tag} sample {i} regarding " + " ".join(picks)
        try:
            with store.connect(db, write=True) as con:
                if store.insert_sample(con, text=text, register="cli-prompt",
                                       source="test", now=time.time()):
                    ok += 1
        except Exception as exc:
            print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            raise
    print(ok)
    """
)


def _rows(db):
    sys.path.insert(0, str(ROOT / "scripts"))
    from likeme import store

    with store.connect(db) as con:
        return con.execute("SELECT source, text FROM samples").fetchall()


@pytest.mark.parametrize("workers", [8])
def test_concurrent_writers_lose_nothing(tmp_path, workers):
    db = tmp_path / "corpus.db"
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    per_worker = 25

    procs = [
        subprocess.Popen(  # noqa: S603
            [sys.executable, str(script), str(ROOT / "scripts"), str(db), f"w{i}", str(per_worker)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(workers)
    ]

    inserted = 0
    failures = []
    for proc in procs:
        out, err = proc.communicate(timeout=180)
        if proc.returncode != 0:
            failures.append(err.strip())
        else:
            inserted += int(out.strip() or 0)

    assert not failures, "workers failed:\n" + "\n".join(failures)

    sys.path.insert(0, str(ROOT / "scripts"))
    from likeme import store

    with store.connect(db) as con:
        stored = sum(store.counts_by_register(con).values())
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]

    assert integrity == "ok"
    # Every insert a worker reported as successful must actually be present.
    # A lost update -- the JSON-blob failure mode -- shows up right here.
    assert stored == inserted, f"{inserted} reported inserted, {stored} present"
    # Guard against the test passing vacuously if the workers silently did
    # nothing. Workers use disjoint vocabularies, so dedup cannot fire across
    # them and every single insert must survive.
    expected = workers * per_worker
    assert stored == expected, f"only {stored} of {expected} survived"
    tags = {r["source"] for r in _rows(db)}
    assert tags == {"test"}
