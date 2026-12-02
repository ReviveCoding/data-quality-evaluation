import unittest

from dqv2.contrast_index import index_outputs


class ContrastIndexTest(unittest.TestCase):
    def test_partial_panels_preserve_pairing_and_values(self):
        raw = {}
        for group in ("adaptive", "drop", "hard"):
            for audit in (17, 4):
                for seed in (9, 1):
                    if group == "drop" and (audit, seed) == (4, 9):
                        continue
                    prefix = ("frozen", 10, "CIFAR-10", group)
                    raw[(*prefix, audit, seed)] = object()
        groups = index_outputs(raw)
        left = groups["frozen", 10, "CIFAR-10", "adaptive"]
        right = groups["frozen", 10, "CIFAR-10", "drop"]
        self.assertEqual(sorted(left.keys() & right.keys()), [(4, 1), (17, 1), (17, 9)])
        for key, value in raw.items():
            self.assertIs(groups[key[:4]][key[4:]], value)
        self.assertEqual(index_outputs({}), {})
