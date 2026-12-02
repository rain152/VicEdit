"""Audit the published Stage 1 CSV against local media and write an atomic training snapshot."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "stage1"
META = ROOT / "VicEdit-data/metadata"
FIELDS = ["category", "prompt", "src_video", "tgt_video", "source"]


def atomic(path, writer):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer(stream)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_rows(path, fields, rows):
    def write(f):
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)
    atomic(path, write)


def audit(base):
    csv_path = META / "train_stage1_10types.csv"
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected metadata columns: {reader.fieldnames}")
        rows = list(reader)
    counts = Counter(r["category"] for r in rows)
    expected = json.loads((META / "stats.json").read_text())["stage1"][csv_path.name]
    if len(rows) != expected["rows"] or counts != expected["categories"]:
        raise ValueError("Stage 1 CSV no longer matches the published category counts")
    expected_paths = defaultdict(set)
    for row in rows:
        if not row["prompt"].strip():
            raise ValueError("Empty training prompt")
        for key in ("src_video", "tgt_video"):
            path = Path(row[key])
            if path.is_absolute() or ".." in path.parts or path.suffix != ".mp4":
                raise ValueError(f"Unexpected video path: {path}")
            expected_paths[str(path.parent)].add(path.name)
    available = set()
    for prefix, names in expected_paths.items():
        try:
            with os.scandir(base / prefix) as files:
                for entry in files:
                    if entry.name in names and entry.is_file() and entry.stat().st_size > 0:
                        available.add(f"{prefix}/{entry.name}")
        except FileNotFoundError:
            pass
    ready, missing = [], []
    for row in rows:
        absent = [k for k in ("src_video", "tgt_video") if row[k] not in available]
        if absent:
            missing.append(dict(row, missing_keys=",".join(absent)))
        else:
            ready.append(row)
    write_rows(BASE / "ready.csv", FIELDS, ready)
    write_rows(BASE / "missing.csv", FIELDS + ["missing_keys"], missing)
    by_type = Counter(r["category"] for r in ready)
    report = dict(data_root=str(base), csv=str(csv_path), pairs=len(rows), ready=len(ready),
                  missing=len(missing), required_distinct_mp4=sum(map(len, expected_paths.values())),
                  present_distinct_mp4=len(available),
                  categories={k: {"ready": by_type[k], "total": v} for k,v in counts.items()})
    atomic(BASE / "status.json", lambda f: json.dump(report, f, indent=2))
    return report, ready


def weight_errors(check_hash):
    errors = []
    for item in json.loads((BASE / "weights.json").read_text()):
        p = ROOT / item["local"]
        if not p.is_file() or p.stat().st_size != item["bytes"]:
            errors.append(f"missing or incomplete: {p}")
        elif check_hash and item["sha256"]:
            with p.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != item["sha256"]:
                errors.append(f"SHA256 mismatch: {p}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["full", "public", "available"], default="full")
    parser.add_argument("--status", action="store_true", help="Report even if full training is blocked")
    parser.add_argument("--hash", action="store_true", help="Re-read weight bytes and check source SHA-256s")
    parser.add_argument("--snapshot", type=Path, help="Write the selected subset after successful checks")
    parser.add_argument("--one-sample", action="store_true", help="Select one complete pair for the smoke run")
    args = parser.parse_args()
    base = Path(os.environ.get("STAGE1_DATA_ROOT", BASE / "data")).resolve()
    report, ready = audit(base)
    print(f"Stage 1: {report['ready']:,}/{report['pairs']:,} complete video pairs; "
          f"{report['present_distinct_mp4']:,}/{report['required_distinct_mp4']:,} distinct MP4s.")
    for k,v in report["categories"].items():
        print(f"  {k:22} {v['ready']:6,} / {v['total']:6,}")
    problems = weight_errors(args.hash)
    for error in problems:
        print(error, file=sys.stderr)
    if not problems:
        print("Weights: all files " + ("verified against upstream SHA-256." if args.hash else "present with expected sizes."))
    if args.status:
        return int(args.hash and bool(problems))
    if args.scope == "public":
        ready = [r for r in ready if r["source"] != "openve-ext"]
    target = {"full": report["pairs"], "public":60000, "available":1}[args.scope]
    if len(ready) < target:
        problems.append(f"scope={args.scope}: {len(ready):,} ready, {target:,} required. See stage1/status.json")
        print(problems[-1], file=sys.stderr)
    if not problems and args.snapshot:
        write_rows(args.snapshot, FIELDS, ready[:1] if args.one_sample else ready)
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
