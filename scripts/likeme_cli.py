# /// script
# requires-python = ">=3.11"
# dependencies = ["quotequail>=0.2"]
# ///
"""Cold-path CLI. Driven by the likeme skills, not by the user directly.

Subcommands:
  context   Print the injection block for a target register (used by /likeme:write)
  corpus    Dump a stratified corpus sample as JSON (used by /likeme:train)
  save      Write a distilled profile.md (used by /likeme:train)
  import    Ingest a file or directory of real writing
  harvest   Ingest git commit messages authored by the user
  status    Corpus statistics
  forget    Delete matching samples
  remember  Add a sample explicitly
  eval      Score a draft against the corpus, with calibrated baselines
  drift     Check whether recent writing still looks like older writing

Cold path, so dependencies are allowed here -- but only ones that degrade
gracefully, so the package still imports without a resolved venv. capture.py
stays stdlib-only regardless; that is the constraint that actually matters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from likeme import evaluate, filters, gitlog, mail, metrics, paths, render, retrieve, store

# "commit" is the subject line; "commit-body" is the prose underneath it.
# They are separate because they are different registers -- see gitlog.
REGISTERS = (
    "cli-prompt",
    "email",
    "chat",
    "code-review",
    "commit",
    "commit-body",
    "doc",
)

# Where the prose half of a message goes when the subject half goes
# elsewhere. Anything not listed keeps both halves in one register.
_BODY_REGISTER = {"commit": "commit-body"}
DEFAULT_NAME = "the user"
_HARVEST_LIMIT = 2000


# --------------------------------------------------------------------------
# ingestion


def _ingest(
    texts: list[str],
    register: str,
    source: str,
    *,
    detect_steering: bool = False,
    mode: str = filters.MODE_PROSE,
) -> dict[str, int]:
    """Screen and store many candidates.

    ``detect_steering`` stays False for harvested and imported prose, where a
    commit message like "drop the feature flag" is writing, not an instruction
    about writing. It is True only for text the user hands over deliberately.

    ``mode`` defaults to prose: everything reaching this function came from a
    file or from git, never from the capture hook.
    """
    now = time.time()
    tally = {"stored": 0, "rejected": 0, "duplicate": 0, "steering": 0}
    with store.connect(paths.db_path(), write=True) as con:
        for text in texts:
            verdict = filters.screen(
                text,
                max_chars=filters.MAX_CHARS,
                detect_steering=detect_steering,
                mode=mode,
            )
            if not verdict.keep:
                store.record_reject(con, verdict.reason, now)
                tally["rejected"] += 1
                continue
            if verdict.is_steering:
                store.add_preference(con, verdict.text, now)
                tally["steering"] += 1
                continue
            if store.insert_sample(
                con, text=verdict.text, register=register, source=source, now=now
            ):
                tally["stored"] += 1
            else:
                tally["duplicate"] += 1
        store.compact(con, now)
    return tally


def _dry_run(texts: list[str], mode: str, sample: int = 3) -> dict[str, object]:
    """Screen without storing, and show what each rule is throwing away.

    Rejected text is never persisted -- that is a deliberate property of the
    store, and it stays. But it left the filter untunable: `rejected: 340`
    with no way to see whether a threshold was wrong for this source. This
    prints excerpts from the run in front of you and keeps nothing.
    """
    counts: dict[str, int] = {}
    examples: dict[str, list[str]] = {}
    for text in texts:
        verdict = filters.screen(
            text, max_chars=filters.MAX_CHARS, detect_steering=False, mode=mode
        )
        reason = "ok" if verdict.keep else verdict.reason
        counts[reason] = counts.get(reason, 0) + 1
        shown = examples.setdefault(reason, [])
        if len(shown) < sample:
            # Excerpt only, and never for a secret hit: the whole point of
            # that rule is that the text does not get repeated anywhere.
            if reason.startswith("secret:"):
                shown.append("<redacted>")
            else:
                flat = " ".join(text.split())
                shown.append(flat[:120] + ("..." if len(flat) > 120 else ""))
    return {
        "candidates": len(texts),
        "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "examples": examples,
    }


def _split_paragraphs(text: str) -> list[str]:
    chunks = [c.strip() for c in text.replace("\r\n", "\n").split("\n\n")]
    return [c for c in chunks if len(c) >= filters.MIN_CHARS]


def cmd_import(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser()
    if not target.exists():
        print(f"no such path: {target}", file=sys.stderr)
        return 1

    files = (
        [target]
        if target.is_file()
        else [
            p
            for p in sorted(target.rglob("*"))
            if p.is_file() and p.suffix.lower() in {".txt", ".md", ".eml", ".markdown", ""}
        ]
    )
    texts: list[str] = []
    unwrapped = 0
    for path in files[:2000]:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # Mail carries headers and somebody else's quoted words. Both would be
        # measured as the user's prose, so strip them rather than rejecting the
        # file for having them.
        if path.suffix.lower() == ".eml" or mail.looks_like_mail(raw):
            raw = mail.extract_own_text(raw)
            unwrapped += 1
        texts.extend(_split_paragraphs(raw))

    if args.dry_run:
        report = _dry_run(texts, filters.MODE_PROSE)
        print(json.dumps({"files": len(files), "unwrapped": unwrapped, **report}, indent=2))
        return 0

    tally = _ingest(texts, args.register, f"import:{target.name}", mode=filters.MODE_PROSE)
    tally["unwrapped"] = unwrapped
    print(json.dumps({"files": len(files), "candidates": len(texts), **tally}, indent=2))
    return 0


def _harvest_warning(kept: int, ai_dropped: int) -> str | None:
    """Say plainly when git history is not a good source for this user.

    Most commit messages written since 2023 are drafted by a coding agent.
    Those that are tagged get dropped; those that are not are invisible here.
    So a high tagged ratio is evidence that the untagged remainder is also
    suspect, and the honest move is to say so rather than report a big number
    of stored samples and let the user assume they are all theirs.
    """
    total = kept + ai_dropped
    if not total:
        return None
    if ai_dropped and ai_dropped / total >= 0.3:
        return (
            f"{ai_dropped} of {total} commits were written by a coding agent and were "
            "dropped. Untagged agent-written messages cannot be detected, so treat the "
            "rest as suspect too. Prefer --until <date before you adopted an agent>, or "
            "seed from writing an agent never touched: sent mail, chat, /likeme:remember."
        )
    return None


def cmd_harvest(args: argparse.Namespace) -> int:
    """Harvest git commit messages: real prose, in-register, written by you.

    This is the highest-value data source available, and it is already on disk.
    Prompts alone are a poor basis for learning how someone writes an email.
    """
    repos = args.repo or ["."]

    author = args.author
    if not author:
        for repo in repos:
            author = gitlog.config_author(repo)
            if author:
                break
    if not author:
        print("no author; pass --author", file=sys.stderr)
        return 1
    if gitlog.is_bot(author):
        print(f"{author} looks like a bot account; pass --author", file=sys.stderr)
        return 1

    commits: list[gitlog.Commit] = []
    errors: list[str] = []
    ai_dropped = 0
    for repo in repos:
        result = gitlog.read_log(
            repo,
            author,
            args.limit,
            since=args.since or "",
            until=args.until or "",
            allow_ai=args.allow_ai_authored,
        )
        if result.error:
            errors.append(result.error)
        commits.extend(result.commits)
        ai_dropped += result.ai_dropped

    if errors and not commits:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    # Subject and body are different registers. A subject is a terse imperative
    # fragment; a body is prose with paragraphs. Pooled, they produce a mean
    # sentence length that describes neither.
    subjects = [c.subject for c in commits if c.subject]
    bodies: list[str] = []
    for commit in commits:
        if len(commit.body) >= filters.MIN_CHARS:
            bodies.extend(_split_paragraphs(commit.body))

    if args.dry_run:
        report = _dry_run(subjects + bodies, filters.MODE_PROSE)
        print(
            json.dumps(
                {
                    "author": author,
                    "commits": len(commits),
                    "agent_authored_dropped": ai_dropped,
                    "warning": _harvest_warning(len(commits), ai_dropped),
                    **report,
                },
                indent=2,
            )
        )
        return 0

    tally = _ingest(subjects, args.register, f"git:{author}")
    body_register = _BODY_REGISTER.get(args.register, args.register)
    if bodies:
        body_tally = _ingest(bodies, body_register, f"git:{author}")
        for key, value in body_tally.items():
            tally[key] = tally.get(key, 0) + value

    print(
        json.dumps(
            {
                "author": author,
                "repos": len(repos),
                "commits": len(commits),
                "agent_authored_dropped": ai_dropped,
                "subjects": len(subjects),
                "bodies": len(bodies),
                "body_register": body_register if bodies else None,
                "errors": errors,
                "warning": _harvest_warning(len(commits), ai_dropped),
                **tally,
            },
            indent=2,
        )
    )
    return 0


def cmd_remember(args: argparse.Namespace) -> int:
    # Deliberate hand-off, so steering detection is on: "keep it shorter and
    # less formal" is a stated preference, not a writing sample, and it is
    # worth far more stored as one.
    tally = _ingest([args.text], args.register, "manual", detect_steering=True)
    print(json.dumps(tally, indent=2))
    return 0


# --------------------------------------------------------------------------
# analysis and rendering


def _profile_for(con: object, register: str | None) -> metrics.Profile:
    rows = store.samples(con, register=register)  # type: ignore[arg-type]
    return metrics.analyse((r.text for r in rows), register or "all")


def cmd_context(args: argparse.Namespace) -> int:
    """Print the injection block. This is what /likeme:write reads."""
    with store.connect(paths.db_path()) as con:
        counts = store.counts_by_register(con)
        source_register = args.source or (
            max(counts, key=lambda k: counts[k]) if counts else "cli-prompt"
        )
        # Prefer measuring the target register when we have enough of it.
        target_rows = store.samples(con, register=args.register)
        use_target = len(target_rows) >= metrics_min_samples()
        profile = _profile_for(con, args.register if use_target else None)
        # Retrieve from a wide pool and let selection narrow it, rather than
        # taking whatever the first few rows happen to be.
        pool = target_rows if use_target else store.samples(con, limit=200)
        exemplars = retrieve.select(
            [r.text for r in pool],
            task=args.task or "",
            k=render.MAX_EXEMPLARS,
        )
        prefs = store.preferences(con)
        rhythm = metrics.representative_sentences(r.text for r in pool)
        corrections = [
            (g.draft, g.final or "")
            for g in store.generations(
                con,
                register=args.register if use_target else None,
                corrected_only=True,
                limit=render.MAX_CORRECTIONS,
            )
        ]

    profile_md = ""
    md_path = paths.profile_path()
    if md_path.exists():
        profile_md = md_path.read_text(encoding="utf-8", errors="replace")

    if profile.samples == 0:
        print(
            "likeme has no samples yet. Run `/likeme:harvest` to learn from your git "
            "history, or `/likeme:import <path>` to seed from real writing.",
            file=sys.stderr,
        )
        return 2

    print(
        render.build(
            name=args.name,
            profile=profile,
            target_register=args.register,
            source_register=source_register if not use_target else args.register,
            exemplars=exemplars,
            rhythm=rhythm,
            preferences=prefs,
            corrections=corrections,
            profile_md=profile_md,
        )
    )
    return 0


def metrics_min_samples() -> int:
    return 25


def cmd_corpus(args: argparse.Namespace) -> int:
    """Stratified corpus dump for the LLM distillation step."""
    payload: dict[str, object] = {}
    with store.connect(paths.db_path()) as con:
        counts = store.counts_by_register(con)
        per_register: dict[str, list[str]] = {}
        profiles: dict[str, object] = {}
        for register in counts:
            rows = store.samples(con, register=register, limit=args.limit)
            per_register[register] = [r.text for r in rows]
            profiles[register] = _profile_for(con, register).as_dict()
        payload = {
            "counts": counts,
            "samples": per_register,
            "metrics": profiles,
            "overall": _profile_for(con, None).as_dict(),
            "preferences": store.preferences(con),
        }
    paths.atomic_write_json(paths.metrics_path(), payload["metrics"])
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_save(args: argparse.Namespace) -> int:
    text = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    if not text.strip():
        print("refusing to write an empty profile", file=sys.stderr)
        return 1
    paths.atomic_write_text(paths.profile_path(), text.strip() + "\n")
    print(f"wrote {paths.profile_path()}")
    return 0


# Two floors, because they belong to two different methods and differ by 4x.
# Reporting one number would misdescribe whichever path the user is on.
#
# CLASSICAL is what frequency-based stylometry needs before its numbers mean
# anything (Eder 2015: ~2,000 words with a reference corpus, ~5,000 without).
# NEURAL is where authorship embeddings start working (Patel et al. 2022 put
# the low-resource operating point at ~16 samples / ~500 words).
CLASSICAL_FLOOR_WORDS = 2000
NEURAL_FLOOR_WORDS = 500


def _coverage(con: object) -> list[tuple[str, int, int]]:
    """(register, samples, words) for every register, richest first."""
    rows: list[tuple[str, int, int]] = []
    for register in store.counts_by_register(con):  # type: ignore[arg-type]
        samples = store.samples(con, register=register)  # type: ignore[arg-type]
        words = sum(len(metrics.words(r.text)) for r in samples)
        rows.append((register, len(samples), words))
    rows.sort(key=lambda r: r[2], reverse=True)
    return rows


def _floor_note(words: int) -> str:
    if words >= CLASSICAL_FLOOR_WORDS:
        return "ok"
    if words >= NEURAL_FLOOR_WORDS:
        return f"thin ({CLASSICAL_FLOOR_WORDS - words} words below the stylometric floor)"
    return f"too thin ({NEURAL_FLOOR_WORDS - words} words below even the neural floor)"


def cmd_status(_: argparse.Namespace) -> int:
    with store.connect(paths.db_path()) as con:
        counts = store.counts_by_register(con)
        total = sum(counts.values())
        used = store.total_bytes(con)
        rejects = store.reject_counts(con)
        prefs = store.preferences(con)
        p95 = store.length_percentile(con)
        coverage = _coverage(con)

    md = paths.profile_path()
    age = (
        "never trained"
        if not md.exists()
        else time.strftime("%Y-%m-%d %H:%M", time.localtime(md.stat().st_mtime))
    )
    register_lines = [
        f"  {reg:<14} {n:>4} samples  {words:>6} words   {_floor_note(words)}"
        for reg, n, words in coverage
    ] or ["  (none)"]
    reject_lines = [f"  {k:<20} {v}" for k, v in rejects.items()] or ["  (none)"]
    total_words = sum(w for _, _, w in coverage)
    lines = [
        f"data dir       {paths.data_dir()}",
        f"samples        {total}",
        f"words          {total_words}",
        f"text stored    {used / 1024:.1f} KiB / {store.TEXT_BUDGET_BYTES / 1024:.0f} KiB budget",
        f"p95 length     {p95 if p95 is not None else 'not enough samples'}",
        f"profile.md     {age}",
        f"preferences    {len(prefs)}",
        "",
        f"by register (floors: {NEURAL_FLOOR_WORDS} words neural, "
        f"{CLASSICAL_FLOOR_WORDS} stylometric):",
        *register_lines,
        "",
        "rejected (counts only, text never stored):",
        *reject_lines,
    ]
    if total_words < NEURAL_FLOOR_WORDS:
        lines += [
            "",
            "This corpus is too small to describe anyone. Run /likeme:harvest,",
            "and prefer sources a coding agent never wrote: sent mail, chat,",
            "older commits, and your own rewrites via /likeme:remember.",
        ]
    print("\n".join(lines))
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    """Store a draft this tool produced, so a later rewrite has something to pair with."""
    with store.connect(paths.db_path(), write=True) as con:
        gid = store.record_generation(
            con,
            draft=args.draft,
            register=args.register,
            task=args.task or "",
            now=time.time(),
        )
    print(json.dumps({"recorded": gid}, indent=2))
    return 0


def cmd_correct(args: argparse.Namespace) -> int:
    """Attach the user's rewrite to the draft it replaced.

    The rewrite alone is already stored as a sample. What this adds is the
    *pair*: content held constant, only the style differing. That contrast is
    what the corrections block in the prompt is built from, and it is the
    single most informative thing likeme can be given.
    """
    with store.connect(paths.db_path(), write=True) as con:
        gid = store.attach_correction(con, args.final, register=args.register)
        # The corrected version is also a writing sample in its own right.
        stored = store.insert_sample(
            con,
            text=args.final,
            register=args.register,
            source="correction",
            now=time.time(),
        )
    print(json.dumps({"paired_with": gid, "stored_as_sample": bool(stored)}, indent=2))
    if not gid:
        print(
            "no uncorrected draft on record, so the rewrite was stored as a plain "
            "sample. Have /likeme:write record its draft first to keep the pair.",
            file=sys.stderr,
        )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Score a draft, or report what the corpus can currently support."""
    draft = args.draft or ""
    if args.file:
        draft = Path(args.file).expanduser().read_text(encoding="utf-8", errors="replace")

    with store.connect(paths.db_path()) as con:
        corpus = [r.text for r in store.samples(con, register=args.register)]
        # Contrast text: any register that is not the one under test is a
        # weak floor (same person, different situation). A real cross-author
        # floor needs --against, and the report says so when it is missing.
        others: list[str] = []
        if args.against:
            others = _split_paragraphs(
                Path(args.against).expanduser().read_text(encoding="utf-8", errors="replace")
            )

    register = args.register or "all"
    report = (
        evaluate.evaluate(draft, corpus, register=register, others=others)
        if draft.strip()
        else evaluate.self_check(corpus, register=register)
    )
    print(json.dumps(report.as_dict(), indent=2))
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    """Has your recent writing moved away from your older writing?

    Split by recency and compare the halves. No external standard, no judgement
    about what good writing is -- just whether you still sound like you did.
    """
    with store.connect(paths.db_path()) as con:
        rows = store.samples(con, register=args.register)
    if len(rows) < 8:
        print(
            json.dumps(
                {"notes": [f"{len(rows)} samples is not enough history to compare"]}, indent=2
            )
        )
        return 0

    # samples() returns newest first.
    split = max(2, len(rows) // 3)
    recent = [r.text for r in rows[:split]]
    older = [r.text for r in rows[split:]]
    print(json.dumps(evaluate.drift(older, recent).as_dict(), indent=2))
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    with store.connect(paths.db_path(), write=True) as con:
        removed = store.forget(con, args.query)
    print(f"deleted {removed} sample(s) matching {args.query!r}")
    return 0


# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="likeme")
    # Skills pass ${CLAUDE_PLUGIN_DATA} explicitly: only hooks get that
    # variable in their environment, and a skill shelling out through the Bash
    # tool does not, so without this the CLI could read a different directory
    # than the one the capture hook writes to.
    parser.add_argument("--data-dir", default=None, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    ctx = sub.add_parser("context", help="print the injection block")
    ctx.add_argument("--register", default="email", choices=REGISTERS)
    # What is being written. Without it, exemplar selection has nothing to
    # be relevant *to*, which is why it used to be the five newest rows.
    ctx.add_argument("--task", default=None, help="what the user asked to have written")
    ctx.add_argument("--source", default=None)
    ctx.add_argument("--name", default=DEFAULT_NAME)
    ctx.set_defaults(func=cmd_context)

    corpus = sub.add_parser("corpus", help="dump corpus + metrics as JSON")
    corpus.add_argument("--limit", type=int, default=60)
    corpus.set_defaults(func=cmd_corpus)

    save = sub.add_parser("save", help="write profile.md")
    save.add_argument("--file", default=None)
    save.set_defaults(func=cmd_save)

    imp = sub.add_parser("import", help="ingest a file or directory")
    imp.add_argument("path")
    imp.add_argument("--register", default="email", choices=REGISTERS)
    imp.add_argument(
        "--dry-run",
        action="store_true",
        help="show what each filter rule would reject, and store nothing",
    )
    imp.set_defaults(func=cmd_import)

    harvest = sub.add_parser("harvest", help="ingest your git commit messages")
    # Repeatable: more repositories means more prose and better coverage of
    # how they explain things, and the dedupe already handles overlap.
    harvest.add_argument("--repo", action="append", default=None)
    harvest.add_argument("--author", default=None)
    harvest.add_argument("--limit", type=int, default=_HARVEST_LIMIT)
    # Date windowing is the only reliable defence against untagged
    # agent-written commits: pick a window that predates the agent.
    harvest.add_argument("--since", default=None, help="any date git understands")
    harvest.add_argument("--until", default=None, help="e.g. 2023-01-01")
    harvest.add_argument(
        "--allow-ai-authored",
        action="store_true",
        help="keep commits signed by a coding agent (off by default)",
    )
    harvest.add_argument("--register", default="commit", choices=REGISTERS)
    harvest.add_argument(
        "--dry-run",
        action="store_true",
        help="show what each filter rule would reject, and store nothing",
    )
    harvest.set_defaults(func=cmd_harvest)

    remember = sub.add_parser("remember", help="add one sample explicitly")
    remember.add_argument("text")
    remember.add_argument("--register", default="email", choices=REGISTERS)
    remember.set_defaults(func=cmd_remember)

    sub.add_parser("status", help="corpus statistics").set_defaults(func=cmd_status)

    rec = sub.add_parser("record", help="store a draft this tool produced")
    rec.add_argument("draft")
    rec.add_argument("--register", default="email", choices=REGISTERS)
    rec.add_argument("--task", default=None)
    rec.set_defaults(func=cmd_record)

    corr = sub.add_parser("correct", help="attach the user's rewrite to the last draft")
    corr.add_argument("final")
    corr.add_argument("--register", default="email", choices=REGISTERS)
    corr.set_defaults(func=cmd_correct)

    ev = sub.add_parser("eval", help="score a draft against the corpus")
    ev.add_argument("draft", nargs="?", default=None)
    ev.add_argument("--file", default=None, help="read the draft from a file")
    ev.add_argument("--register", default=None, choices=REGISTERS)
    ev.add_argument(
        "--against",
        default=None,
        help="path to text known NOT to be the user's, to calibrate the floor",
    )
    ev.set_defaults(func=cmd_eval)

    dr = sub.add_parser("drift", help="has your recent writing moved away from your older?")
    dr.add_argument("--register", default=None, choices=REGISTERS)
    dr.set_defaults(func=cmd_drift)

    forget = sub.add_parser("forget", help="delete matching samples")
    forget.add_argument("query")
    forget.set_defaults(func=cmd_forget)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.data_dir:
        os.environ["CLAUDE_PLUGIN_DATA"] = str(Path(args.data_dir).expanduser())
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
