"""Build the trial 1459 DSpark draft from pinned 1214 MTP shards. Requires NumPy."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

ALIGN = 16384
TOTAL = 7966294016
EXPECTED = "350edd1b82d59ffec4589cb96ec784e332605bfe138d1c067667fa5d905b7d5d"


def header(plan):
    def string(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(plan["tensors"]), len(plan["header"])))
    for k, t, v in plan["header"]:
        out.extend(string(k) + struct.pack("<I", t))
        if t == 8:
            out.extend(string(v))
        elif t == 4:
            out.extend(struct.pack("<I", v))
        elif t == 9 and v[0] == 4:
            out.extend(struct.pack("<IQ", 4, len(v[1])))
            for x in v[1]:
                out.extend(struct.pack("<I", x))
        else:
            raise ValueError(k)
    for k, t in plan["tensors"].items():
        dims = t["dims"]
        out.extend(string(k) + struct.pack("<I", len(dims)))
        for dim in dims:
            out.extend(struct.pack("<Q", dim))
        out.extend(struct.pack("<IQ", t["gguf_type"], t["offset"]))
    if len(out) > ALIGN:
        raise ValueError("Oversized header")
    return out.ljust(ALIGN, b"\0")


def load(root, plan):
    import numpy as np
    src = {}
    for name, sha in plan["inputs"].items():
        path = root / name
        if name not in {f"model-{i:05d}-of-00048.safetensors" for i in (44, 45, 46)}:
            raise ValueError(name)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Wrong checksum for {name}")
            f.seek(0)
            n, = struct.unpack("<Q", f.read(8))
            if n > 4_000_000:
                raise ValueError(name)
            h = json.loads(f.read(n))
        data = np.memmap(path, mode="r", dtype="u1", offset=n+8)
        for k, v in h.items():
            if k.startswith("mtp."):
                a, b = v["data_offsets"]
                if not 0 <= a < b <= len(data) or k in src:
                    raise ValueError(k)
                src[k] = v["dtype"], data[a:b]
        print("verified", name, flush=True)
    if len(src) != 2401 or set(src) != {k for t in plan["tensors"].values() for k in t["inputs"]}:
        raise ValueError("Unexpected MTP tensor inventory")
    return src


def blocks(t, src):
    import numpy as np
    keys, typ = t["inputs"], t["gguf_type"]
    if typ in (0, 1):
        dt, a = src[keys[0]]
        if dt not in ("F32", "BF16"):
            raise ValueError(dt)
        x = a.view("<f4") if dt == "F32" else (a.view("<u2").astype("<u4") << 16).view("<f4")
        y = x.astype("<f2" if typ else "<f4")
        if not np.isfinite(y).all():
            raise ValueError(keys[0])
        yield y
        return
    for w, s in zip(keys[::2], keys[1::2], strict=True):
        dt, a = src[w]
        b = src[s][1]
        if b.max() >= 255:
            raise ValueError(s)
        if typ == 39:
            a = a.reshape(-1, 16)
            z = np.empty((len(a), 17), "u1")
            z[:, 0] = b
            z[:, 1::2] = (a[:, :8] & 15) | (a[:, 8:] << 4)
            z[:, 2::2] = (a[:, :8] >> 4) | (a[:, 8:] & 240)
            yield z
            continue
        if typ != 8:
            raise ValueError(typ)
        width = t["dims"][0] // 32
        for i, scale in enumerate(b.reshape(-1, width)):
            x = a[i*1024*width:(i+1)*1024*width].reshape(32, width, 32).astype("i4")
            if np.any((x & 127) == 127):
                raise ValueError(w)
            e = (x >> 3) & 15
            v = np.ldexp(((x & 7) + 8*(e > 0)).astype("f4"), np.maximum(e, 1)-10)
            v *= np.where(x >= 128, np.float32(-1), np.float32(1))
            v = np.ldexp(v, scale.astype(int)[None, :, None]-127).reshape(-1, 32)
            d = np.abs(v).max(1) / 127
            q = v*(1/np.where(d[:, None] == 0, 1, d[:, None]))
            y = d.astype("<f2")
            if not np.isfinite(y).all():
                raise ValueError(w)
            integers = (np.sign(q)*np.floor(abs(q)+.5)).astype("i1").view("u1")
            yield np.column_stack((y.view("u1").reshape(-1, 2), integers))


def build(root, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    plan = json.loads(Path(__file__).with_name("dspark-layout.json").read_bytes())
    src = load(root, plan)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "draft.gguf"
        with stage.open("xb") as f:
            f.write(header(plan))
            for k, t in plan["tensors"].items():
                start = ALIGN + t["offset"]
                if start < f.tell() or start % ALIGN or start >= TOTAL:
                    raise ValueError(k)
                f.seek(start)
                for chunk in blocks(t, src):
                    f.write(chunk.tobytes())
                expected = math.prod(t["dims"]) * {0:128, 1:64, 8:34, 39:17}[t["gguf_type"]] // 32
                if f.tell()-start != expected or f.tell() > TOTAL:
                    raise ValueError(k)
            f.truncate(TOTAL)
        with stage.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != EXPECTED:
                raise ValueError("Draft digest mismatch")
        os.link(stage, dest)
    print(EXPECTED, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.snapshot, a.output)
