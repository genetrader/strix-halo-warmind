import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from runtime.check_layout import compare


class LayoutTests(TestCase):
    def test_size_and_missing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "example").write_bytes(b"123")
            self.assertEqual(compare(root, {"example": 3}), [])
            self.assertEqual(len(compare(root, {"example": 2, "absent": 1})), 2)

    def test_role_data(self):
        roles = json.loads(Path(__file__).with_name("runtime").joinpath("layout.json").read_text())
        for role, files in roles.items():
            self.assertIn("wm-fp8/model.safetensors.index.json", files)
            self.assertEqual("weights/WARMIND-1214-DSpark.gguf" in files, role != "peer")
            for name, size in files.items():
                self.assertFalse(Path(name).is_absolute())
                self.assertNotIn("..", Path(name).parts)
                self.assertGreater(size, 0)
