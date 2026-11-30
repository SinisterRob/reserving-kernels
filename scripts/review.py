#!/usr/bin/env python3
"""Track which files (and lines) have had a manual line-by-line review.

The ledger (.review/ledger.tsv) stores, per file, the git blob hash of the
version that was reviewed. A blob hash identifies exact file contents, so any
later edit shows up as "changed", and `git diff <old blob> <new blob>` shows
precisely the lines not yet reviewed. Reviewed files are never modified.

Usage:
    scripts/review.py status [--all] [--json]   # what needs review
    scripts/review.py mark PATH... [--dry-run]  # record PATHs as reviewed at HEAD
    scripts/review.py diff PATH                 # lines changed since last review

Exit codes: 0 ok, 1 usage or validation error, 2 git failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import os
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

LEDGER_HEADER = (
    "# Manual review ledger, maintained by scripts/review.py. One row per reviewed file.\n"
    "# blob = git blob hash of the reviewed contents; commit = HEAD when marked.\n"
    "path\tblob\treviewed_on\tcommit\n"
)


class ReviewError(Exception):
    """A usage or validation problem the user can fix (exit code 1)."""


class GitError(Exception):
    """A git command failed (exit code 2)."""


@dataclass(frozen=True)
class Config:
    ledger: Path
    timezone: ZoneInfo
    include: tuple[str, ...]
    exclude: tuple[str, ...]


@dataclass(frozen=True)
class Entry:
    path: str
    blob: str
    reviewed_on: str
    commit: str


@dataclass(frozen=True)
class FileStatus:
    path: str
    state: str  # "reviewed" | "changed" | "unreviewed"
    total_lines: int
    unreviewed_lines: int
    reviewed_on: str | None


def git(*args: str, check: bool = True) -> str:
    """Runs git in the current directory and returns stdout without the trailing newline."""
    proc = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout.rstrip("\n")


def load_config(path: Path) -> Config:
    """Reads the TOML config; every key is required so nothing is silently defaulted."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ReviewError(f"config not found: {path}") from e
    missing = {"ledger", "timezone", "include", "exclude"} - raw.keys()
    if missing:
        raise ReviewError(f"config {path} is missing keys: {', '.join(sorted(missing))}")
    return Config(
        ledger=Path(raw["ledger"]),
        timezone=ZoneInfo(raw["timezone"]),
        include=tuple(raw["include"]),
        exclude=tuple(raw["exclude"]),
    )


def in_scope(path: str, cfg: Config) -> bool:
    """Returns true when path matches an include glob and no exclude glob."""
    return any(fnmatch.fnmatch(path, p) for p in cfg.include) and not any(
        fnmatch.fnmatch(path, p) for p in cfg.exclude
    )


def scoped_files(cfg: Config) -> list[str]:
    """Returns every git-tracked file in scope, sorted for deterministic output."""
    tracked = git("ls-files").splitlines()
    return sorted(p for p in tracked if in_scope(p, cfg))


def read_ledger(cfg: Config) -> dict[str, Entry]:
    """Parses the ledger TSV; a missing ledger means nothing has been reviewed yet."""
    if not cfg.ledger.exists():
        return {}
    entries: dict[str, Entry] = {}
    lines = cfg.ledger.read_text(encoding="utf-8").splitlines()
    rows = [ln for ln in lines if ln and not ln.startswith("#")]
    for lineno, row in enumerate(rows[1:], start=2):  # rows[0] is the column header
        cols = row.split("\t")
        if len(cols) != 4:
            raise ReviewError(f"{cfg.ledger}: data row {lineno} has {len(cols)} columns, want 4")
        entry = Entry(*cols)
        entries[entry.path] = entry
    return entries


def write_ledger(cfg: Config, entries: dict[str, Entry]) -> None:
    """Writes the ledger sorted by path so diffs of the ledger itself stay small."""
    cfg.ledger.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(
        f"{e.path}\t{e.blob}\t{e.reviewed_on}\t{e.commit}\n"
        for e in sorted(entries.values(), key=lambda e: e.path)
    )
    cfg.ledger.write_text(LEDGER_HEADER + body, encoding="utf-8")


def working_blob(path: str, *, write: bool = False) -> str:
    """Returns the git blob hash of the working-tree file, optionally storing it for diffs."""
    args = ["hash-object", "-w", "--", path] if write else ["hash-object", "--", path]
    return git(*args)


def head_blob(path: str) -> str | None:
    """Returns the blob hash of path at HEAD, or None if HEAD doesn't contain it."""
    out = git("rev-parse", "--verify", "--quiet", f"HEAD:{path}", check=False)
    return out or None


def count_lines(path: str) -> int:
    """Returns the number of non-blank lines; blank lines need no review."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return sum(1 for line in f if line.strip())
    except FileNotFoundError as e:
        raise ReviewError(f"tracked file missing from working tree: {path}") from e


def added_lines(old_blob: str, new_blob: str) -> int | None:
    """Returns lines added between two blobs, or None if the old blob isn't in this clone."""
    exists = subprocess.run(["git", "cat-file", "-e", old_blob], capture_output=True, check=False)
    if exists.returncode != 0:
        return None
    numstat = git("diff", "--numstat", old_blob, new_blob)
    if not numstat:
        return 0
    added = numstat.split("\t", 1)[0]
    return int(added) if added.isdigit() else None  # "-" means binary


def file_status(path: str, entry: Entry | None) -> FileStatus:
    """Classifies one file and estimates how many of its lines still need review."""
    total = count_lines(path)
    if entry is None:
        return FileStatus(path, "unreviewed", total, total, None)
    current = working_blob(path)
    if current == entry.blob:
        return FileStatus(path, "reviewed", total, 0, entry.reviewed_on)
    added = added_lines(entry.blob, working_blob(path, write=True))
    pending = total if added is None else min(added, total)  # unknown history: assume all
    return FileStatus(path, "changed", total, pending, entry.reviewed_on)


def cmd_status(cfg: Config, show_all: bool, as_json: bool) -> int:
    """Prints per-file review state and an overall line-coverage summary."""
    ledger = read_ledger(cfg)
    statuses = [file_status(p, ledger.get(p)) for p in scoped_files(cfg)]
    total = sum(s.total_lines for s in statuses)
    pending = sum(s.unreviewed_lines for s in statuses)
    summary = {
        "files": len(statuses),
        "reviewed": sum(s.state == "reviewed" for s in statuses),
        "changed": sum(s.state == "changed" for s in statuses),
        "unreviewed": sum(s.state == "unreviewed" for s in statuses),
        "lines_total": total,
        "lines_reviewed": total - pending,
        "lines_reviewed_pct": round(100.0 * (total - pending) / total, 1) if total else 100.0,
    }
    if as_json:
        print(json.dumps({"summary": summary, "files": [s.__dict__ for s in statuses]}, indent=2))
        return 0
    order = {"changed": 0, "unreviewed": 1, "reviewed": 2}  # most actionable first
    for s in sorted(statuses, key=lambda s: (order[s.state], s.path)):
        if s.state == "reviewed" and not show_all:
            continue
        when = s.reviewed_on or "never"
        detail = f"{s.unreviewed_lines}/{s.total_lines} lines"
        print(f"{s.state:<10}  {when:<10}  {detail:>14}  {s.path}")
    print(
        f"\n{summary['reviewed']}/{summary['files']} files reviewed "
        f"({summary['changed']} changed since review, {summary['unreviewed']} never reviewed); "
        f"{summary['lines_reviewed']}/{total} lines ({summary['lines_reviewed_pct']}%)"
    )
    return 0


def normalize_target(target: str, caller_cwd: Path, repo_root: Path) -> str:
    """Resolves a user-supplied path (relative to caller_cwd) to a repo-relative POSIX path."""
    resolved = (caller_cwd / target).resolve()
    try:
        return resolved.relative_to(repo_root).as_posix()
    except ValueError:
        return Path(target).as_posix().rstrip("/")


def expand_targets(cfg: Config, targets: list[str]) -> list[str]:
    """Expands directories to their in-scope tracked files; rejects out-of-scope paths."""
    scoped = scoped_files(cfg)
    out: list[str] = []
    for t in targets:
        norm = Path(t).as_posix().rstrip("/")
        if norm == ".":
            out.extend(scoped)
        elif Path(norm).is_dir():
            matches = [p for p in scoped if p.startswith(norm + "/")]
            if not matches:
                raise ReviewError(f"{t}: no in-scope tracked files under this directory")
            out.extend(matches)
        elif norm in scoped:
            out.append(norm)
        else:
            raise ReviewError(f"{t}: not a tracked, in-scope file (see .review/config.toml)")
    return sorted(set(out))


def cmd_mark(cfg: Config, targets: list[str], dry_run: bool) -> int:
    """Records files as reviewed at HEAD; refuses files with uncommitted changes."""
    paths = expand_targets(cfg, targets)
    dirty = [p for p in paths if working_blob(p) != head_blob(p)]
    if dirty:
        raise ReviewError(
            "commit these first so the reviewed version exists in history:\n  "
            + "\n  ".join(dirty)
        )
    ledger = read_ledger(cfg)
    today = dt.datetime.now(cfg.timezone).date().isoformat()
    commit = git("rev-parse", "--short=12", "HEAD")
    for p in paths:
        blob = working_blob(p)  # equals the HEAD blob, checked above
        prev = ledger.get(p)
        verb = "unchanged" if prev and prev.blob == blob else "mark"
        print(f"{verb:<9}  {p}")
        ledger[p] = Entry(p, blob, today, commit)
    if dry_run:
        print(f"\n--dry-run: ledger not written ({len(paths)} files)")
        return 0
    write_ledger(cfg, ledger)
    print(f"\nrecorded {len(paths)} files as reviewed on {today} at {commit}")
    return 0


def cmd_diff(cfg: Config, target: str) -> int:
    """Shows the diff from the last reviewed version to the working tree."""
    if Path(target).is_dir():
        raise ReviewError("diff takes a single file, not a directory")
    (path,) = expand_targets(cfg, [target])
    entry = read_ledger(cfg).get(path)
    if entry is None:
        raise ReviewError(f"{path} has never been reviewed; read the whole file")
    print(f"# {path}: last reviewed {entry.reviewed_on} at {entry.commit}", flush=True)
    return subprocess.run(
        ["git", "diff", entry.blob, working_blob(path, write=True)], check=False
    ).returncode


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--config", type=Path, default=Path(".review/config.toml"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_status = sub.add_parser("status", help="list files that need review")
    p_status.add_argument("--all", action="store_true", help="also list reviewed files")
    p_status.add_argument("--json", action="store_true", help="machine-readable output")
    p_mark = sub.add_parser("mark", help="record files as reviewed at HEAD")
    p_mark.add_argument("paths", nargs="+")
    p_mark.add_argument("--dry-run", action="store_true", help="show what would be recorded")
    p_diff = sub.add_parser("diff", help="show lines changed since the last review")
    p_diff.add_argument("path")
    args = parser.parse_args(argv)

    caller_cwd = Path.cwd().resolve()
    try:
        root = git("rev-parse", "--show-toplevel")
    except GitError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    repo_root = Path(root).resolve()
    os.chdir(repo_root)  # all ledger paths are repo-relative
    try:
        cfg = load_config(args.config)
        if args.cmd == "status":
            return cmd_status(cfg, args.all, args.json)
        if args.cmd == "mark":
            paths = [normalize_target(p, caller_cwd, repo_root) for p in args.paths]
            return cmd_mark(cfg, paths, args.dry_run)
        target = normalize_target(args.path, caller_cwd, repo_root)
        return cmd_diff(cfg, target)
    except ReviewError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except GitError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
