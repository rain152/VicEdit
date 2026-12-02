"""Restore the pinned files in stage1/weights.json, verifying every published digest."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

from stage1_fetch import ROOT, KIWI, kiwi
import requests


def restore(item):
    path = ROOT / item["local"]
    if path.is_file():
        if path.stat().st_size == item["bytes"]:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]:
                    print("verified", item["local"], flush=True)
                    return
        raise ValueError(f"Unexpected existing weight: {path}")
    if item["repo"] == KIWI["repo"]:
        kiwi(8)
        return
    # Per-file Git revision and SHA-256 from the publisher's ModelScope index.
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".download")
    url = f"https://modelscope.cn/models/{item['repo']}/resolve/{item['revision']}/{item['file']}"
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with temp.open("wb") as f:
            for block in response.iter_content(4*1024**2):
                f.write(block)
    with temp.open("rb") as f:
        if temp.stat().st_size != item["bytes"] or hashlib.file_digest(f,"sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"Invalid download: {item['file']}")
    temp.replace(path)


if __name__ == "__main__":
    import fcntl
    from stage1_fetch import CACHE
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE/"kiwi.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        items = json.loads((ROOT/"stage1/weights.json").read_text())
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(restore, items))
