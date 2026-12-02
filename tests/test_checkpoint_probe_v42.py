import unittest

from span_editor.probe_checkpoint_v42 import sample_dev


class ProbeTests(unittest.TestCase):
    def test_sample_is_deterministic_and_disjoint_from_bad_rows(self):
        rows = [
            {"inputs": "[0] A. [CONTEXT] (0) A INTRODUCTION B.",
             "targets": "(0) B."},
            {"inputs": "[0] C. [CONTEXT] (0) C INTRODUCTION D.",
             "targets": "(0) D."},
            {"inputs": "broken", "targets": "broken"},
        ]
        first = sample_dev(rows, 2, 42)
        self.assertEqual(first, sample_dev(reversed(rows), 2, 42))
        self.assertEqual({row["target"] for row in first}, {"B.", "D."})


if __name__ == "__main__":
    unittest.main()
