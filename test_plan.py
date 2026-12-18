from unittest import TestCase
from runtime.plan import HASHES, plan

class RuntimeTests(TestCase):
    def test_roles(self):
        for role in HASHES:
            flags, env, argv = plan(role, "192.0.2.1")
            self.assertIn("six613", flags)
            self.assertIn("MAP632=1" if role == "front" else "MAP631=1", env)
            self.assertEqual(argv[argv.index("--max-positions")+1], "262144")
            if role == "front":
                self.assertIn("127.0.0.1:18124", argv)
                self.assertNotIn("--transport", argv)
            else:
                self.assertEqual("--stage-peer-thread" in argv, role == "hub")
                self.assertEqual(argv[argv.index("--rank")+1], "0" if role == "hub" else "1")
                self.assertIn("ready885", flags)

    def test_invalid_ip(self):
        with self.assertRaises(ValueError):
            plan("peer", "invalid address")
