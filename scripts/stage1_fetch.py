"""Fetch only the official archives needed by the Stage 1 CSV; resume by byte ranges."""
import argparse
import contextlib
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
import shutil
import tarfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "stage1"
CACHE = WORK / "transfer"
DATA = WORK / "data"
CSV = ROOT / "VicEdit-data/metadata/train_stage1_10types.csv"
HUB = os.environ.get("STAGE1_HUB", "https://hf-mirror.com").rstrip("/")
BLOCK = 32 * 1024**2
KIWI = dict(repo="linyq/wan2.2_ti2v_5b_qwen25vl_3b_stage2_img_vid_720x1280_81f",
            revision="6c51b191134115ebd78eb65df8ee60388486f0ec", path="model.safetensors",
            bytes=10094492960, sha256="fcaf05eaf5d469d1348cbac11e29cf5f2dbdd794c465a2e615889fa4805e0f77")


PRINT_LOCK = threading.Lock()

def log(message):
    with PRINT_LOCK:
        print(time.strftime("%F %T"), message, flush=True)


class Ranges:
    def __init__(self, item, model=False):
        self.item = item
        self.url = (f"{HUB}/" + ("" if model else "datasets/") +
                    f"{item['repo']}/resolve/{item['revision']}/{quote(item['path'])}?download=true")
        self.cache = CACHE / item["sha256"]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.signed = None

    def redirect(self, previous):
        with self.lock:
            if self.signed is None or self.signed == previous:
                # A fresh resolve is needed when a signed URL expires during a large transfer.
                with requests.get(self.url, params={"stage1": int(time.time() // 300)},
                                  allow_redirects=False, stream=True, timeout=30) as response:
                    response.raise_for_status()
                    self.signed = response.headers.get("Location", self.url)
            return self.signed

    def get(self, start):
        end = min(start + BLOCK, self.item["bytes"]) - 1
        size = end - start + 1
        part = self.cache / str(start)
        if part.is_file() and part.stat().st_size == size:
            return part
        temp = part.with_suffix(".tmp")
        previous = None
        for attempt in range(12):
            try:
                url = self.redirect(previous)
                with requests.get(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                                  stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    expected = f"bytes {start}-{end}/{self.item['bytes']}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"wrong HTTP range for {self.item['path']} at {start}")
                    with temp.open("wb") as out:
                        for block in response.iter_content(1024**2):
                            out.write(block)
                if temp.stat().st_size != size:
                    raise IOError("short range")
                temp.replace(part)
                return part
            except (requests.RequestException, OSError, ValueError) as exc:
                if attempt == 11:
                    raise RuntimeError(f"download failed: {self.item['path']} at {start}") from None
                previous = self.signed
                log(f"retry {attempt+1}: {self.item['path']} at {start} ({type(exc).__name__})")
                time.sleep(min(60, 2**attempt))

    def blocks(self, parallel):
        offsets = iter(range(0, self.item["bytes"], BLOCK))
        digest = hashlib.sha256()
        with ThreadPoolExecutor(parallel) as pool:
            # The public OpenVE parts are at most 20 GiB. Keep the network workers
            # busy even if an early range is slower than the later ones.
            pending = [pool.submit(self.get, offset) for offset in offsets]
            for future in pending:
                part = future.result()
                with part.open("rb") as stream:
                    while block := stream.read(1024**2):
                        digest.update(block)
                        yield block
        if digest.hexdigest() != self.item["sha256"]:
            shutil.rmtree(self.cache)
            raise ValueError(f"SHA256 mismatch: {self.item['path']}")


class BlockStream(io.RawIOBase):
    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, dest):
        if not self.pending:
            self.pending = memoryview(next(self.blocks, b""))
        n = min(len(dest), len(self.pending))
        dest[:n] = self.pending[:n]
        self.pending = self.pending[n:]
        return n


def run_group(group, items, prefix, wanted, parallel):
    done = CACHE / "done" / group
    # Markers are receipts for a completed transfer. Re-run if an output was removed.
    if done.exists() and all((DATA / p).is_file() for p in json.loads(done.read_text())):
        return
    log(f"reading {group}, {sum(x['bytes'] for x in items)/1e9:.2f} GB")
    stage = CACHE / "extract" / group
    stage.mkdir(parents=True, exist_ok=True)
    sources = [Ranges(x) for x in items]
    blocks = (b for src in sources for b in src.blocks(parallel))
    selected = set()
    with io.BufferedReader(BlockStream(blocks), buffer_size=1024**2) as raw, gzip.GzipFile(fileobj=raw) as gz:
        with tarfile.open(fileobj=gz, mode="r|", bufsize=1024**2) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                # Reconstruct from the *CSV's* whitelisted names, never extract archive paths.
                name = Path(member.name).name
                if name not in wanted:
                    continue
                if name in selected:
                    raise ValueError(f"ambiguous duplicate {name} in {group}")
                selected.add(name)
                with tar.extractfile(member) as inp, (stage / name).open("wb") as out:
                    shutil.copyfileobj(inp, out, 1024**2)
                if member.size <= 0 or (stage / name).stat().st_size != member.size:
                    raise ValueError(f"invalid member: {name}")
        # Consume the gzip footer and verify every part hash before publishing any rows.
        while gz.read(2**20):
            pass
        while raw.read(2**20):
            pass
    target = DATA / prefix
    target.mkdir(parents=True, exist_ok=True)
    for name in selected:
        dest = target / name
        if dest.exists():
            with dest.open("rb") as old, (stage / name).open("rb") as new:
                if hashlib.file_digest(old, "sha256").digest() != hashlib.file_digest(new, "sha256").digest():
                    raise ValueError(f"conflicting videos for {dest}")
        else:
            (stage / name).replace(dest)
    done.parent.mkdir(parents=True, exist_ok=True)
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps([f"{prefix}/{name}" for name in sorted(selected)]))
    tmp.replace(done)
    for src in sources:
        shutil.rmtree(src.cache)
    shutil.rmtree(stage)
    log(f"published {group}: {len(selected)} verified videos")


def public_data(parallel):
    wanted = defaultdict(set)
    with CSV.open() as f:
        for row in csv.DictReader(f):
            for k in ("src_video", "tgt_video"):
                p = Path(row[k])
                wanted[str(p.parent)].add(p.name)
    groups = defaultdict(list)
    for item in json.loads((WORK / "public_archives.json").read_text()):
        path = Path(item["path"])
        if path.parts[0] == "videos":
            category = path.name.split(".")[0].removesuffix("_new")
            prefix = "openve3m/" + category
            kind, group = "openve", category
        elif path.parts[0] == "local_style_transfer_upload":
            number = path.name.split(".")[0]
            prefix = "senorita/local_style_transfer/" + number
            kind, group = "style", f"style_{int(number):03d}"
        else:
            category = path.parts[0].removesuffix("_upload")
            prefix = f"senorita/{category}/{path.parts[1]}"
            kind, group = "paint", f"{category}_{path.parts[1]}_{path.name.split('.')[0]}"
        if prefix in wanted:
            groups[kind, group, prefix].append(item)
    from stage1_check import audit
    last_report = 0
    failures = []
    # Start small shards and split OpenVE archives independently; cap concurrent socket count.
    with contextlib.ExitStack() as stack:
        pools = {k: stack.enter_context(ThreadPoolExecutor(n)) for k,n in (("style",3),("openve",2),("paint",1))}
        futures = {}
        for (kind, group, prefix), items in sorted(groups.items()):
            items.sort(key=lambda x:x["path"])
            f = pools[kind].submit(run_group, group, items, prefix, wanted[prefix], parallel)
            futures[f] = group
        for f in as_completed(futures):
            try:
                f.result()
                if time.monotonic() - last_report >= 300:
                    report, _ = audit(DATA)
                    log(f"available pairs: {report['ready']}/{report['pairs']}")
                    last_report = time.monotonic()
            except Exception as exc:
                failures.append(futures[f])
                log(f"FAILED {futures[f]}: {exc}")
    report, _ = audit(DATA)
    log(f"available pairs: {report['ready']}/{report['pairs']}")
    if failures:
        raise SystemExit("Run again to resume failed groups: " + ", ".join(failures))
    log("Public archive pass complete. Run the path audit for the actual usable pair count.")


def kiwi(parallel):
    dest = ROOT / "ckpt/kiwi_edit_instruct_720p.safetensors"
    if dest.is_file():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == KIWI["sha256"]:
                return
        raise ValueError(f"Unexpected existing file: {dest}")
    dest.parent.mkdir(exist_ok=True)
    source = Ranges(KIWI, model=True)
    tmp = dest.with_suffix(".assembling")
    with tmp.open("wb") as f:
        for block in source.blocks(parallel):
            f.write(block)
    tmp.replace(dest)
    shutil.rmtree(source.cache)
    log(f"verified {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("data","kiwi"))
    parser.add_argument("--streams", type=int, default=4, choices=range(1,33), metavar="1..32")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / (args.task + ".lock")).open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, f"The {args.task} download already holds the transfer lock. See stage1/logs/.\n")
        (kiwi if args.task == "kiwi" else public_data)(args.streams)
