import unittest

from span_editor.audit_v29b_failures import classify


class FailureAuditTests(unittest.TestCase):
    def test_existing_qwen_success_is_not_new_t5_gain(self):
        row = {"gold": "correct"}
        v29b = {"qwen_candidates": ["correct"],
                "t5_trials": [{"full": "correct"}]}
        self.assertEqual(classify(row, {}, v29b, {}), "covered_by_qwen")

    def test_new_t5_success(self):
        row = {"gold": "correct"}
        v29b = {"qwen_candidates": ["wrong"],
                "t5_trials": [{"full": "correct"}]}
        self.assertEqual(classify(row, {}, v29b, {}), "new_t5_success")


if __name__ == "__main__":
    unittest.main()
