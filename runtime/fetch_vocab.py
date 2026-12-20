"""Fetch just the 28 ranked vocabulary files. Default mode prints a plan."""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.request

BASE = ("https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6/"
        "resolve/289359b3992d3f7838c5c7cbde9390efa09fd870/aux/")


def entries():
    files = {}
    for line in Path(__file__).with_name("vocab.sha256").read_text().splitlines():
        if not re.fullmatch(r"[0-9a-f]{64}  vocab/[A-Za-z0-9_-]+[.]bin", line):
            raise ValueError(line)
        digest, name = line.split()
        files[name] = digest
    if len(files) != 28 or "vocab/core48k.bin" not in files:
        raise ValueError("Incomplete vocabulary manifest")
    return files


def fetch(root, name, expected):
    target = root / name
    if os.path.lexists(target):
        if target.is_symlink() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Conflicting file: {target}")
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + name, timeout=30) as r:
                data = r.read(1048577)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected data: {name}")
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        tmp = Path(d) / "verified"
        tmp.write_bytes(data)
        os.link(tmp, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, metavar="WEIGHTS_DIR")
    root = parser.parse_args().download
    files = entries()
    if root is None:
        for name in files:
            print(BASE + name)
        return
    if (root / "vocab").is_symlink():
        raise ValueError("Use a separate weights directory without a vocab symlink")
    (root / "vocab").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(fetch, root, name, digest) for name, digest in files.items()]
        for job in jobs:
            job.result()
    print("Verified all 28 ranked vocabulary files")


if __name__ == "__main__":
    main()
