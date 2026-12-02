import unittest

from span_editor.evidence_plan_v37 import plan_transfer, revise_sentence
from span_editor.evaluate_evidence_plan_v37 import propose


LOAN_TABLE = ("2020_transfers Transfers out [HEADER] [COL] Player "
              "[COL] To club [COL] Fee [ROW] [COL] Omar Said "
              "[COL] Al-Batin [COL] Free")
DATE_TABLE = ("List_of_Major_League_Soccer_transfers_2020 Transfers "
              "[HEADER] [COL] Date [COL] Name [COL] Moving from "
              "[COL] Moving to [COL] Mode of Transfer "
              "[ROW] [COL] Dillon Powers [COL] Orlando City "
              "[COL] Dundee United [COL] Free")


class EvidencePlanTests(unittest.TestCase):
    def test_expired_loan_removed_after_confirmed_destination(self):
        old = "Omar Said plays for Orlando City on loan from Al-Nassr."
        generated = "Omar Said plays for Al-Batin on loan from Al-Nassr."
        revised, meta = revise_sentence(old, generated, LOAN_TABLE)
        self.assertEqual(revised, "Omar Said plays for Al-Batin.")
        self.assertEqual(meta["edits"], ["removed_stale_loan"])

    def test_missing_leading_date_cell_and_stale_league(self):
        old = "Dillon Powers plays for Orlando City in Major League Soccer."
        generated = "Dillon Powers plays for Dundee United in Major League Soccer."
        revised, meta = revise_sentence(old, generated, DATE_TABLE)
        self.assertEqual(revised, "Dillon Powers plays for Dundee United.")
        self.assertEqual(meta["plan"]["alignment_repair"], "omitted_leading_date")

    def test_ambiguous_identity_or_unconfirmed_destination_abstains(self):
        old = "Omar Said plays for Orlando City on loan from Al-Nassr."
        generated = "Omar Said plays for Al-Batin on loan from Al-Nassr."
        wrong = LOAN_TABLE.replace("Omar Said", "Other Player")
        self.assertEqual(revise_sentence(old, generated, wrong)[1]["status"], "abstain")
        self.assertEqual(revise_sentence(old, old, LOAN_TABLE)[1]["reason"], "destination_absent")

    def test_new_loan_is_not_deleted(self):
        table = LOAN_TABLE.replace("Free", "Loan")
        old = "Omar Said plays for Orlando City on loan from Al-Nassr."
        generated = "Omar Said plays for Al-Batin on loan from Al-Nassr."
        self.assertEqual(revise_sentence(old, generated, table)[1]["reason"],
                         "loan_status_uncertain")

    def test_undisclosed_fee_does_not_prove_loan_expired(self):
        table = LOAN_TABLE.replace("Free", "Undisclosed")
        old = "Omar Said plays for Orlando City on loan from Al-Nassr."
        generated = "Omar Said plays for Al-Batin on loan from Al-Nassr."
        self.assertEqual(revise_sentence(old, generated, table)[1]["reason"],
                         "loan_status_uncertain")

    def test_malformed_ragged_table_does_not_shift_arbitrary_columns(self):
        table = DATE_TABLE.replace("[COL] Date", "[COL] Season")
        self.assertIsNone(plan_transfer("Dillon Powers plays for Orlando City.", table)[0])

    def test_wrong_source_club_or_generated_subject_abstains(self):
        old = "Dillon Powers plays for Orlando City in Major League Soccer."
        generated = "Dillon Powers plays for Dundee United in Major League Soccer."
        wrong_origin = DATE_TABLE.replace("[COL] Orlando City", "[COL] Toronto FC")
        self.assertEqual(revise_sentence(old, generated, wrong_origin)[1]["reason"],
                         "source_club_mismatch")
        unrelated = "Another Player plays for Dundee United in Major League Soccer."
        self.assertEqual(revise_sentence(old, unrelated, DATE_TABLE)[1]["reason"],
                         "generated_subject_mismatch")

    def test_saved_generator_is_required_and_unmodified_on_abstention(self):
        source = {"source_sentences": ["Dillon Powers plays for Orlando City."],
                  "evidence_items": [DATE_TABLE]}
        baseline = {"predicted": {"sentence_index": 0,
                                   "replacement": "Dillon Powers plays for Dundee United.",
                                   "full": "Dillon Powers plays for Dundee United."},
                    "selected_candidate": {"sentence_index": 0, "evidence_id": 0}}
        full, meta, _, _ = propose(source, baseline)
        self.assertEqual(full, baseline["predicted"]["full"])
        self.assertEqual(meta["status"], "abstain")
        baseline["selected_candidate"]["evidence_id"] = 2
        with self.assertRaises(ValueError):
            propose(source, baseline)


if __name__ == "__main__":
    unittest.main()
