"""Prepare the two halves of the front helper's final-layer expert bank."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

HALF = 192 * 6266880


def split(src, output, half=HALF):
    paths = [src / f"blk.39.ffn_{name}_exps.weight" for name in ("gate", "up", "down")]
    if any(p.stat().st_size != 2 * half for p in paths):
        raise ValueError("Expected three full native layer 39 matrices")
    output.mkdir(parents=True, exist_ok=False)
    for j in range(2):
        (output / f"part{j}").mkdir()
    for path in paths:
        with path.open("rb") as source:
            for j in range(2):
                final = output / f"part{j}" / path.name
                with tempfile.TemporaryDirectory(dir=final.parent) as d:
                    part = Path(d) / "tmp"
                    digest = hashlib.sha256()
                    left = half
                    with part.open("xb") as f:
                        while left:
                            data = source.read(min(left, 8 << 20))
                            if not data:
                                raise EOFError(path)
                            f.write(data)
                            digest.update(data)
                            left -= len(data)
                    with part.open("rb") as f:
                        if hashlib.file_digest(f, "sha256").digest() != digest.digest():
                            raise ValueError(final)
                    os.link(part, final)
                    print(digest.hexdigest(), final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    split(args.native, args.output)
