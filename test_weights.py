from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from runtime import check_weights as w


class WeightChecks(TestCase):
    def test_manifest_guard(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / 'SHA256SUMS').write_text('invalid')
            with self.assertRaises(ValueError):
                w.verify(root)

    def test_all_shards(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            names = ['config.json', 'model.safetensors.index.json', 'tokenizer.json',
                     'tokenizer_config.json', 'chat_template.jinja', 'LICENSE', 'DERIVATIVE.json']
            names.extend('model-%05d-of-00048.safetensors' % i for i in range(1, 49))
            for name in names:
                (root / name).write_bytes(name.encode())
            manifest = root / 'SHA256SUMS'
            manifest.write_text(''.join(w.digest(root / f) + '  ' + f + '\n' for f in names))
            with patch.object(w, 'MANIFEST', w.digest(manifest)), patch('builtins.print'):
                w.verify(root)
                (root / names[-1]).write_bytes(b'bad')
                with self.assertRaises(ValueError):
                    w.verify(root)
                (root / names[-1]).unlink()
                with self.assertRaises(FileNotFoundError):
                    w.verify(root)
