import unittest
from dataclasses import replace
from runtime.kv_bridge import FORMAT, Prefix, pack, sha
from runtime.rolling import VerifiedBindings


def fixture(token):
    h = sha(b"")
    return Prefix(FORMAT, 1024, 1025, sha(pack([token] * 1025)),
                  h, 1, h, h, h, h)


class Admission(unittest.TestCase):
    def test_live(self):
        a, b, c = map(fixture, (5, 7, 9))
        plan = VerifiedBindings([a])
        previous = plan.index
        plan.publish([b, c, b])
        prompt = pack([7] * 1025 + [2, 3, 4])
        self.assertIsNone(previous.lookup(prompt))
        entry, tail = plan.index.lookup(prompt)
        self.assertEqual((entry, list(tail)), (b, [2, 3, 4]))
        batch = [b.key, a.key, b.key]
        self.assertEqual(plan.extensions(batch), (b,))
        with self.assertRaises(ValueError):
            plan.acknowledge(batch, [b, c])
        self.assertEqual(plan.bound, {a.key})
        plan.acknowledge(batch, [b])
        self.assertEqual(plan.extensions([c.key, b.key]), (c,))
        plan.reset_worker()
        self.assertEqual(plan.extensions(batch), (b, a))

    def test_failure_atomicity(self):
        a, b, c = map(fixture, (5, 7, 9))
        plan = VerifiedBindings([a], capacity=2)
        for invalid in ([b, c], [b, replace(a, sequence=2)], [None]):
            with self.assertRaises(ValueError):
                plan.publish(invalid)
            self.assertEqual(plan.visible, {a.key: a})
        with self.assertRaises(KeyError):
            plan.extensions([b.key])
