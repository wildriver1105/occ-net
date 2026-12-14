"""Offline, append-only sea-trial catalogue. Run from the occ-net project root."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from data_storage import copy_new, digest

ROOT = Path("data/sessions")
SPLITS = ("train", "val", "test")
MEDIA = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".heic",
    ".tif",
    ".tiff",
    ".dng",
    ".mp4",
    ".m4v",
    ".mkv",
    ".mov",
    ".avi",
    ".insv",
    ".360",
    ".mjpeg",
    ".mts",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
    hash TEXT PRIMARY KEY, bytes INTEGER NOT NULL, location TEXT UNIQUE NOT NULL,
    media_split TEXT
);
CREATE TABLE IF NOT EXISTS voyages(
    id TEXT PRIMARY KEY, boat TEXT NOT NULL, split TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs(
    id TEXT PRIMARY KEY, voyage TEXT NOT NULL REFERENCES voyages,
    started_utc TEXT NOT NULL, camera TEXT NOT NULL, mode TEXT NOT NULL, area TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batches(
    run TEXT REFERENCES runs, revision INTEGER, decision TEXT NOT NULL, note TEXT NOT NULL,
    recorded_utc TEXT NOT NULL, PRIMARY KEY(run,revision)
);
CREATE TABLE IF NOT EXISTS entries(
    run TEXT, revision INTEGER, path TEXT, hash TEXT NOT NULL REFERENCES files,
    PRIMARY KEY(run,revision,path), FOREIGN KEY(run,revision) REFERENCES batches
);
CREATE INDEX IF NOT EXISTS by_hash ON entries(hash);
"""


def utc(value):
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError("Specify a UTC offset, e.g. +09:00")
    return dt.astimezone(timezone.utc).isoformat()


def connect(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "catalog.sqlite3", timeout=30)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db


def reserve(db, key, size, location, split):
    """One canonical file per digest. Shared settings/logs do not assign a split."""
    row = db.execute(
        "SELECT location,media_split,bytes FROM files WHERE hash=?", (key,)
    ).fetchone()
    if row:
        saved, prior, nbytes = row
        if nbytes != size:
            raise ValueError(f"Size mismatch for {saved}")
        if prior and split and prior != split:
            raise ValueError(f"Duplicate media crosses {prior}/{split}: {saved}")
        if split and not prior:
            db.execute("UPDATE files SET media_split=? WHERE hash=?", (split, key))
        return saved
    db.execute("INSERT INTO files VALUES(?,?,?,?)", (key, size, location, split))
    return location


def index_buoy(db, root, source, manifest):
    """Reserve the reviewed split for existing images without copying them."""
    groups = {}
    seen = set()
    with db:
        db.execute("BEGIN IMMEDIATE")
        for line in manifest.read_text().splitlines():
            rec = json.loads(line)
            split, key = rec["split"], rec["sha256"]
            p = (source / rec["source"]).resolve()
            if (
                split not in SPLITS
                or groups.setdefault(rec["group"], split) != split
                or key in seen
                or not p.is_relative_to(source.resolve())
                or digest(p) != key
            ):
                raise ValueError(f"Inconsistent buoy data: {p}")
            seen.add(key)
            reserve(
                db, key, p.stat().st_size, os.path.relpath(p, root.resolve()), split
            )
    print(f"{len(seen)} buoy images, {len(groups)} groups indexed")


def input_files(folder, root):
    if (
        not folder.is_dir()
        or folder.is_relative_to(root)
        or root.is_relative_to(folder)
    ):
        raise ValueError(
            "Pass a completed capture directory outside the session catalogue"
        )
    files = []
    for p in sorted(folder.rglob("*")):
        if p.name == ".DS_Store" or p.name.startswith("._"):
            continue
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError(f"Unsupported link or special file: {p}")
        if p.is_file():
            files.append(p)
    if not files:
        raise ValueError("No recording or review files found")
    return files


def store(db, root, path, split, staging):
    key = digest(path)
    target = Path("store") / key[:2] / key
    saved = reserve(db, key, path.stat().st_size, str(target), split)
    # External buoy files reserve splits. Never expose a writable link to them.
    dst = root / target
    if saved != str(target):
        if digest(root / saved) != key:
            raise ValueError(f"Reference file changed: {saved}")
        db.execute("UPDATE files SET location=? WHERE hash=?", (str(target), key))
    staged = staging / key
    if dst.exists():
        if dst.is_symlink() or digest(dst) != key:
            raise ValueError(f"Damaged catalogue file: {dst}")
    elif not staged.exists():
        copy_new(path, staged)
        if digest(staged) != key:
            raise ValueError(f"File changed during import: {path}")
        staged.chmod(0o444)
    return key, dst


def register(db, root, run, folder, *, trip=None, note="", decision="pending"):
    """Append a raw capture or a complete review snapshot. Never overwrite a version."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", run):
        raise ValueError("Invalid run ID")
    folder = folder.resolve()
    root = root.resolve()
    paths = input_files(folder, root)
    if not trip and decision not in ("hold", "approved"):
        raise ValueError("Invalid review decision")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if trip:
            voyage, boat, started, camera, mode, area, requested = trip
            if not all(x.strip() for x in (voyage, boat, camera)):
                raise ValueError("Missing voyage, boat or camera")
            previous = db.execute(
                "SELECT boat,split FROM voyages WHERE id=?", (voyage,)
            ).fetchone()
            if previous:
                if previous[0] != boat or (requested and requested != previous[1]):
                    raise ValueError(
                        "Voyage already registered with another boat or split"
                    )
                split = previous[1]
            else:
                bucket = int(hashlib.sha256(voyage.encode()).hexdigest(), 16) % 10
                split = requested or (
                    "train" if bucket < 7 else "val" if bucket < 9 else "test"
                )
                if split not in SPLITS:
                    raise ValueError("Invalid split")
                db.execute("INSERT INTO voyages VALUES(?,?,?)", (voyage, boat, split))
            db.execute(
                "INSERT INTO runs VALUES(?,?,?,?,?,?)",
                (run, voyage, utc(started), camera, mode, area),
            )
            revision = 0
        else:
            row = db.execute(
                "SELECT split FROM runs JOIN voyages ON voyage=voyages.id WHERE runs.id=?",
                (run,),
            ).fetchone()
            if not row or not note.strip():
                raise ValueError("Review requires an existing run, decision and note")
            split = row[0]
            revision = db.execute(
                "SELECT max(revision)+1 FROM batches WHERE run=?", (run,)
            ).fetchone()[0]
        db.execute(
            "INSERT INTO batches VALUES(?,?,?,?,?)",
            (run, revision, decision, note, datetime.now(timezone.utc).isoformat()),
        )
        dest = (
            root / "runs" / run / ("raw" if revision == 0 else f"review-{revision:04}")
        )
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            stage = Path(temp) / "content"
            staging = Path(temp) / "blobs"
            staging.mkdir()
            for path in paths:
                rel = path.relative_to(folder)
                key, stored = store(
                    db,
                    root,
                    path,
                    split if path.suffix.lower() in MEDIA else None,
                    staging,
                )
                db.execute(
                    "INSERT INTO entries VALUES(?,?,?,?)",
                    (run, revision, str(rel), key),
                )
                link = stage / rel
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(os.path.relpath(stored, (dest / rel).parent))
            # Do not publish partial uploads when a later file fails a split check.
            for blob in staging.iterdir():
                target = root / "store" / blob.name[:2] / blob.name
                target.parent.mkdir(parents=True, exist_ok=True)
                blob.rename(target)
            stage.rename(dest)
    return revision, split, len(paths)


def verify(db, root):
    if (
        db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("Catalogue integrity check failed")
    n = 0
    for key, size, location in db.execute("SELECT hash,bytes,location FROM files"):
        p = root / location
        if p.stat().st_size != size or digest(p) != key:
            raise ValueError(f"Modified file: {p}")
        n += 1
    for run, rev, rel, loc, split, reserved in db.execute("""
        SELECT run,revision,path,location,split,media_split FROM entries
        JOIN files USING(hash) JOIN runs ON runs.id=run JOIN voyages ON voyages.id=voyage
    """):
        p = root / "runs" / run / ("raw" if rev == 0 else f"review-{rev:04}") / rel
        if not p.samefile(root / loc) or (
            p.suffix.lower() in MEDIA and split != reserved
        ):
            raise ValueError(f"Invalid session reference: {p}")
    print(f"Verified {n} unique files")


def inventory(db, approved=False):
    """List immutable versions with metadata, paths and hashes for downstream use."""
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    for r in cursor.execute(
        """
        SELECT run,voyage,boat,started_utc,camera,area,mode,split,revision,decision,note,
               recorded_utc,path,hash AS sha256,bytes,location
        FROM entries JOIN batches USING(run,revision) JOIN files USING(hash)
        JOIN runs ON run=runs.id JOIN voyages ON voyage=voyages.id
        WHERE NOT ? OR EXISTS (
          SELECT 1 FROM batches latest WHERE latest.run=entries.run
          AND latest.revision=(SELECT MAX(revision) FROM batches WHERE run=entries.run)
          AND latest.decision='approved' AND entries.revision IN (0,latest.revision)
        )
        ORDER BY run,revision,path
    """,
        (approved,),
    ):
        print(json.dumps(dict(r), ensure_ascii=False))


def verify_snapshot(snapshot):
    """Verify all tracked files plus the contents of the local review backup."""
    hashes = json.loads((snapshot / "sha256.json").read_text())
    for name, key in hashes.items():
        if digest(Path(name)) != key:
            raise ValueError(f"Snapshot mismatch: {name}")
    with zipfile.ZipFile(snapshot / "review-46.zip") as archive:
        for name in archive.namelist():
            if hashlib.sha256(archive.read(name)).hexdigest() != hashes[name]:
                raise ValueError(f"Archived annotation mismatch: {name}")
    print(f"Verified {len(hashes)} snapshot files and review backup")


def sample(db, limit):
    """Select a stable, capped set of stills per approved training voyage."""
    if limit < 1:
        raise ValueError("Expected a positive limit")
    # Hash order produces a reproducible sample independent of the import order.
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    rows = cursor.execute("""
        WITH latest AS (
           SELECT run,max(revision) AS revision FROM batches GROUP BY run
        )
        SELECT voyage,run,path,hash,location FROM entries
        JOIN files USING(hash) JOIN runs ON runs.id=run
        JOIN voyages ON voyage=voyages.id
        WHERE revision=0 AND split='train' AND run IN (
            SELECT run FROM latest JOIN batches USING(run,revision)
            WHERE decision='approved'
        ) ORDER BY voyage,hash,run,path
    """)
    seen = set()
    selected = {}
    for row in rows:
        voyage, key = row["voyage"], row["hash"]
        if Path(row["path"]).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        if key in seen or selected.get(voyage, 0) >= limit:
            continue
        seen.add(key)
        selected[voyage] = selected.get(voyage, 0) + 1
        print(json.dumps(dict(row), ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    sub = p.add_subparsers(dest="command", required=True)
    seed = sub.add_parser("index-buoy")
    seed.add_argument(
        "--source", type=Path, default=Path("data/Buoy 5TH VERSION.v12i.yolov11")
    )
    seed.add_argument(
        "--manifest", type=Path, default=Path("data/buoy_routes/manifest.jsonl")
    )
    raw = sub.add_parser("ingest")
    review = sub.add_parser("review")
    for cmd in (raw, review):
        cmd.add_argument("run")
        cmd.add_argument("folder", type=Path)
    for flag in ("voyage", "boat", "started", "camera"):
        raw.add_argument("--" + flag, required=True)
    raw.add_argument(
        "--mode", choices=["motor", "sail", "mixed", "unknown"], default="unknown"
    )
    raw.add_argument("--area", default="")
    raw.add_argument("--split", choices=SPLITS)
    review.add_argument("--decision", choices=["hold", "approved"], required=True)
    review.add_argument("--note", required=True)
    sub.add_parser("verify").add_argument("--snapshot", type=Path)
    sub.add_parser("sample").add_argument("--per-voyage", type=int, required=True)
    sub.add_parser("inventory").add_argument("--approved", action="store_true")
    args = p.parse_args()
    if (
        args.command in ("verify", "inventory", "sample", "review")
        and not (args.root / "catalog.sqlite3").is_file()
    ):
        raise SystemExit("Missing session catalogue")
    with closing(connect(args.root)) as db:
        if args.command == "index-buoy":
            index_buoy(db, args.root, args.source, args.manifest)
        elif args.command == "verify":
            verify(db, args.root)
            if args.snapshot:
                verify_snapshot(args.snapshot)
        elif args.command == "sample":
            sample(db, args.per_voyage)
        elif args.command == "inventory":
            inventory(db, args.approved)
        else:
            if args.command == "ingest":
                trip = (
                    args.voyage,
                    args.boat,
                    args.started,
                    args.camera,
                    args.mode,
                    args.area,
                    args.split,
                )
                result = register(db, args.root, args.run, args.folder, trip=trip)
            else:
                result = register(
                    db,
                    args.root,
                    args.run,
                    args.folder,
                    note=args.note,
                    decision=args.decision,
                )
            rev, split, count = result
            print(f"{args.run} revision={rev} split={split} files={count}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise SystemExit(str(exc)) from exc
