import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from runtime.check_usb4 import inspect


class LinkTest(unittest.TestCase):
    def test_independent_directions_and_route(self):
        with tempfile.TemporaryDirectory() as folder:
            net = Path(folder) / "tb1"
            router = net / "device"
            (router / "subsystem" / "thunderbolt").mkdir(parents=True)
            (net / "carrier").write_text("1")
            for d, rate in (("rx", "10.0"), ("tx", "20.0")):
                (router / (d + "_speed")).write_text(rate + " Gb/s")
                (router / (d + "_lanes")).write_text("2")
            with patch("pathlib.Path.resolve", autospec=True, side_effect=lambda p, **kw: p / "thunderbolt" if p.name == "subsystem" else p), patch("subprocess.check_output", return_value=b'[{"dev":"tb0"}]'):
                result = inspect(net, "192.0.2.1")
                self.assertFalse(result["unbound_matches"])
                self.assertEqual(result["rx"]["raw_gbps"], 20)
                self.assertEqual(result["tx"]["raw_gbps"], 40)
                (router / "tx_speed").write_text("20 Mb/s")
                with self.assertRaises(ValueError):
                    inspect(net, None)
