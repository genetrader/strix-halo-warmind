"""Print the pinned download plan, or verify a local Warmind snapshot offline."""
import argparse
import hashlib
from pathlib import Path

REPO = 'jcartu/WARMIND-1214'
REV = 'd0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0'
MANIFEST = 'ed0c07910ca80e2213e95e3ea0fa9d8a46ee1f7b5ecb4fb76922a135442b08ce'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(root):
    manifest = root / 'SHA256SUMS'
    if digest(manifest) != MANIFEST:
        raise ValueError('Wrong SHA256SUMS for the pinned snapshot')
    entries = dict(reversed(line.split('  ', 1)) for line in manifest.read_text().splitlines())
    names = ['config.json', 'model.safetensors.index.json', 'tokenizer.json',
             'tokenizer_config.json', 'chat_template.jinja', 'LICENSE', 'DERIVATIVE.json']
    names += [f'model-{i:05d}-of-00048.safetensors' for i in range(1, 49)]
    for name in names:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    for name in names:
        if digest(root / name) != entries[name]:
            raise ValueError('Checksum mismatch for ' + name)
        print('OK', name, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', type=Path, metavar='LOCAL_DIRECTORY')
    args = p.parse_args()
    if args.verify is None:
        print('Plan only. The full source snapshot is about 510 GB before conversion.')
        print(f'hf download {REPO} --revision {REV} --local-dir ./warmind-source')
    else:
        verify(args.verify)
