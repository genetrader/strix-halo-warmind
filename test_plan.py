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

    def test_994(self):
        from runtime.plan import HASHES994
        self.assertEqual(set(HASHES994), set(HASHES))
        for role in HASHES994:
            flags, env, argv = plan(role, "192.0.2.1", "994")
            self.assertEqual(argv[0], "./cut994")
            self.assertIn("WIDE982=1", env)
            self.assertIn("UNIQUE988=1", env)
            self.assertEqual("./timeline994.csv" in argv, role == "hub")
            self.assertRegex(HASHES994[role], r"^[0-9a-f]{64}$")
        with self.assertRaises(ValueError):
            plan("front", "192.0.2.1", "999")

    def test_1132(self):
        from runtime.plan import HASHES1132
        self.assertEqual(set(HASHES1132), set(HASHES))
        for role in HASHES:
            old, baseline, _ = plan(role, "192.0.2.1", "994")
            flags, env, argv = plan(role, "192.0.2.1", "1132")
            self.assertEqual(flags, old)
            self.assertEqual(set(env) - set(baseline),
                             {"SPAN1034=1", "FAST1083=1", "FAST1087=1", "FAST1093=1",
                              "FAST1097=1", "FAST1101=1", "FAST1112=1"})
            self.assertEqual(len(env), len(set(env)))
            self.assertEqual(argv[0], "./cut1132")
            self.assertEqual("./timeline1132.csv" in argv, role == "hub")
            self.assertRegex(HASHES1132[role], r"^[0-9a-f]{64}$")
