import unittest

from span_editor.audit_fact_plan_v35 import evidence_surface_plan, summarize


class FactPlanAuditTests(unittest.TestCase):
    def test_table_field_with_cited_value(self):
        row = {"id": 1, "source_sentences": ["Ada plays for Old FC."],
               "sentence_index": 0, "replacement": "Ada plays for New FC.",
               "reference_ids": [0],
               "evidence_items": ["Roster [HEADER] Club [COL] Position "
                                  "[ROW] New FC [COL] Forward"]}
        result = evidence_surface_plan(row)
        self.assertEqual(result["surface_record"]["kind"], "table_field")
        self.assertEqual(result["surface_record"]["relation_proxy"], "Club")
        self.assertIn("Old", " ".join(result["removed_old_fragments"]))

    def test_uncited_match_does_not_count(self):
        row = {"id": 2, "source_sentences": ["Ada plays for Old FC."],
               "sentence_index": 0, "replacement": "Ada plays for New FC.",
               "reference_ids": [0], "evidence_items": ["Old FC roster", "New FC roster"]}
        result = evidence_surface_plan(row)
        self.assertFalse(result["novel_tokens_in_one_cited_item"])
        self.assertFalse(result["single_unit_surface_record"])
        self.assertEqual(summarize([result])["counts"].get("record_text_sentence", 0), 0)


if __name__ == "__main__":
    unittest.main()
