"""Offline MXFP4 conversion for Warmind 1214. Requires Python 3.11+ and a C compiler."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

PROJECTIONS = (("gate", "w1"), ("up", "w3"), ("down", "w2"))
BLOCKS = 368640
EXPERT_BYTES = BLOCKS * 17
EXPERTS = 384


def span(name, rank):
    if name not in ("gate", "up", "down") or rank not in (0, 1, 2, None):
        raise ValueError("Invalid projection or rank")
    if rank is None:
        return 0, EXPERT_BYTES
    stride, bounds = ((1224, (0, 1920, 3200, 5120)) if name == "down"
                      else (2720, (0, 768, 1536, 2304)))
    return bounds[rank] * stride, bounds[rank + 1] * stride


def tensor(f, header, base, key, dtype, size):
    info = header[key]
    a, b = info["data_offsets"]
    if info["dtype"] != dtype or a < 0 or b - a != size:
        raise ValueError(f"Unexpected format for {key}")
    f.seek(base + a)
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated tensor {key}")
    return data


def pack(lib, weights, scales):
    if not scales or len(weights) != 16 * len(scales):
        raise ValueError("Expected 16 packed bytes per E8M0 scale")
    out = c.create_string_buffer(17 * len(scales))
    args = out, weights, scales, len(scales)
    if lib.convert(*args) or lib.verify(*args):
        raise ValueError("MXFP4 round trip failed")
    return out.raw


def build(tmp):
    so = Path(tmp).resolve() / "experts.so"
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        raise RuntimeError("Install a C compiler first")
    subprocess.run([compiler, "-O3", "-shared", "-fPIC", "-std=c99",
                    str(Path(__file__).with_name("experts1214.c")), "-o", str(so)], check=True)
    lib = c.CDLL(str(so))
    for fn in (lib.convert, lib.verify):
        fn.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_uint]
        fn.restype = c.c_int
    return lib


def prepare(root, out, layer, rank, lib):
    if layer not in range(40) or (rank is not None and layer < 2):
        raise ValueError("Full layers 0–39, TP3 layers 2–39")
    idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"layers.{layer}.ffn.experts."
    src = idx[prefix + "0.w1.weight"]
    if Path(src).name != src:
        raise ValueError("Expected one source shard in the snapshot directory")
    out.mkdir(parents=True, exist_ok=True)
    with (root / src).open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError("Unexpected header size")
        header = json.loads(f.read(size))
        base = f.tell()
        targets = [(f"blk.{layer}.ffn_{name}_exps.weight", [(name, proj)])
                   for name, proj in PROJECTIONS] if rank is None else [(str(rank), PROJECTIONS)]
        for filename, parts in targets:
            dst = out / filename
            if dst.exists() or dst.is_symlink():
                raise FileExistsError(dst)
            digest = hashlib.sha256()
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                path = Path(tmp) / "partial"
                with path.open("xb") as g:
                    for name, proj in parts:
                        lo, hi = span(name, rank)
                        for i in range(EXPERTS):
                            key = f"{prefix}{i}.{proj}"
                            if any(idx[key + ext] != src for ext in (".weight", ".scale")):
                                raise ValueError("Layer split across shards")
                            w = tensor(f, header, base, key + ".weight", "I8", BLOCKS * 16)
                            s = tensor(f, header, base, key + ".scale", "F8_E8M0", BLOCKS)
                            part = pack(lib, w, s)[lo:hi]
                            g.write(part)
                            digest.update(part)
                expected = EXPERTS * sum(span(n, rank)[1] - span(n, rank)[0] for n, _ in parts)
                with path.open("rb") as g:
                    if path.stat().st_size != expected or hashlib.file_digest(g, "sha256").digest() != digest.digest():
                        raise ValueError("Output file did not verify")
                os.link(path, dst)
            print(digest.hexdigest(), dst, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path, help="Separate destination directory for each TP3 layer")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--rank", type=int, choices=range(3), help="Omit for all native rows")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        prepare(a.snapshot, a.output, a.layer, a.rank, build(tmp))
