import json
import unittest

from span_editor.fusion_v40 import (choose_with_margin, comparison_text,
                                    parse_prose, table_candidates)
from span_editor.collect_fusion_v40 import baseline_from_saved, summarize
from span_editor.rank_fusion_v40 import grouped


class FusionV40Test(unittest.TestCase):
    def setUp(self):
        self.source = {
            "id": 1, "source": "Alex Smith plays for Red FC.",
            "source_sentences": ["Alex Smith plays for Red FC."],
            "evidence": "Roster",
            "evidence_items": ["Roster [HEADER] [COL] Name [COL] Team "
                               "[ROW] [COL] Alex Smith [COL] Blue FC"]}
        self.loc = {"sentence_index": 0, "start": 21, "end": 27,
                    "evidence_id": 0}

    def test_table_copies_aligned_team(self):
        self.assertEqual(self.source["source_sentences"][0][21:27], "Red FC")
        candidates = table_candidates(self.source, self.loc)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["replacement"], "Alex Smith plays for Blue FC.")

    def test_table_abstains_without_subject_anchor(self):
        self.source["evidence_items"][0] = self.source["evidence_items"][0].replace(
            "Alex Smith [COL]", "Another Player [COL]")
        self.assertEqual(table_candidates(self.source, self.loc), [])

    def test_directional_transfer_table_copies_destination(self):
        self.source["evidence_items"][0] = (
            "Transfers out [HEADER] [COL] Name [COL] From [COL] To [COL] Notes/Fee "
            "[ROW] [COL] Alex Smith [COL] Red FC [COL] Blue FC [COL] Permanent")
        candidates = table_candidates(self.source, self.loc)
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["replacement"], "Alex Smith plays for Blue FC.")
        self.assertEqual(candidates[0]["plan"]["column"], "To")

    def test_prose_requires_evidence_and_old_fact_removal(self):
        self.source["evidence_items"][0] = "Alex Smith joined Blue FC."
        plan = {"old_relation": "Red FC", "new_relation": "Blue FC",
                "new_sentence": "Alex Smith plays for Blue FC."}
        candidate, status = parse_prose(self.source, self.loc, json.dumps(plan))
        self.assertEqual(status, "valid")
        self.assertEqual(candidate["full"], plan["new_sentence"])
        self.assertIn("Old fact retained: False", comparison_text(self.source, candidate))
        plan["new_sentence"] = "Alex Smith plays for Red FC and Blue FC."
        self.assertEqual(parse_prose(self.source, self.loc, json.dumps(plan))[1],
                         "old_fact_retained")
        plan["new_sentence"] = "Alex Smith plays for Blue FC."
        plan["new_relation"] = "Green FC"
        self.assertEqual(parse_prose(self.source, self.loc, json.dumps(plan))[1],
                         "ungrounded_plan")
        plan["new_relation"] = "Blue FC"
        plan["new_sentence"] = "Alex Smith plays for <edit>Blue FC</edit>."
        self.assertEqual(parse_prose(self.source, self.loc, json.dumps(plan))[1],
                         "markup_leaked")

    def test_keep_margin(self):
        self.assertEqual(choose_with_margin([1.0, 1.4], 0.5), 0)
        self.assertEqual(choose_with_margin([1.0, 1.6], 0.5), 1)
        self.assertEqual(choose_with_margin([1.0], 0.5), 0)

    def test_saved_baseline_pairing_and_summary(self):
        saved = {"selected_candidate": self.loc,
                 "predicted": {"replacement": "Alex Smith plays for Blue FC.",
                               "full": "Alex Smith plays for Blue FC."}}
        baseline, status = baseline_from_saved(self.source, saved)
        self.assertEqual(status, "saved")
        self.assertEqual(baseline["full"], saved["predicted"]["full"])
        summary = summarize([{"status": "saved", "prose_status": "valid",
                              "candidates": [baseline], "silver_exact": [True]}], 1)
        self.assertEqual(summary["baseline_exact"], 1)

    def test_comparator_keeps_real_all_wrong_groups_for_calibration(self):
        baseline = {"branch": "qwen_baseline", "location": self.loc,
                    "replacement": "Alex Smith plays for Green FC.",
                    "full": "Alex Smith plays for Green FC.", "plan": {}}
        other = {**baseline, "branch": "prose_plan",
                 "replacement": "Alex Smith plays for Yellow FC.",
                 "full": "Alex Smith plays for Yellow FC."}
        result = {"id": 1, "source": self.source["source"],
                  "candidates": [baseline, other], "silver_exact": [False, False]}
        groups = grouped([result], {1: self.source})
        self.assertEqual(sum(map(len, groups.values())), 1)


if __name__ == "__main__":
    unittest.main()
