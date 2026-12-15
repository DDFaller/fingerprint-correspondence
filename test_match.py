import unittest
import numpy as np
from demo import compare, pattern, probe


class MatcherTest(unittest.TestCase):
    def test_rotated_partial_pattern_ranks_first(self):
        image = pattern(9)
        query = probe(image)
        self.assertGreater(len(compare(image, query)), 5 + len(compare(pattern(10), query)))

    def test_blank_print_has_no_evidence(self):
        self.assertEqual(compare(np.zeros((100, 100), np.uint8), pattern(3)), [])
