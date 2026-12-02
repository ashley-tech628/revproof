import unittest

from span_editor.relation_gate_v36 import relation_gate
from span_editor.train_sentence_v36 import strict_transfer


class RelationGateTests(unittest.TestCase):
    def test_accepts_explicit_transfer_pair(self):
        old = "Joshua Windass plays for Wigan Athletic."
        new = "Joshua Windass plays for Sheffield Wednesday."
        ref = ("Wigan transfers [HEADER] [COL] Name [COL] To "
               "[ROW] [COL] Josh Windass [COL] Sheffield Wednesday")
        self.assertTrue(relation_gate(old, new, ref)[0])

    def test_rejects_different_player_same_first_name(self):
        old = "Thiago Santos de Melo plays for Quảng Nam."
        new = "Thiago Santos de Melo plays for Nam Định."
        ref = ("League foreign players [HEADER] [COL] Club [COL] Player 1 "
               "[ROW] [COL] Nam Định [COL] Thiago Papel")
        self.assertFalse(relation_gate(old, new, ref)[0])

    def test_rejects_candidate_as_winner(self):
        old = "Shyne Barrow was not the incumbent."
        new = "Shyne Barrow has represented Mesopotamia since 2020."
        ref = "Election Candidates by district [ROW] Shyne Barrow, incumbent Michael"
        self.assertFalse(relation_gate(old, new, ref)[0])

    def test_rejects_wrong_direction_and_expired_loan(self):
        self.assertFalse(relation_gate(
            "The next northbound stop was 110th Street.",
            "The next northbound stop was 116th Street.",
            "The next southbound stop was 116th Street.")[0])
        self.assertFalse(relation_gate(
            "Răzvan Marin plays for Ajax.",
            "Răzvan Marin plays for Cagliari on loan from Ajax.",
            "Răzvan Marin joined Cagliari after his loan spell.")[0])

    def test_rejects_pronoun_and_venue_only(self):
        self.assertFalse(relation_gate(
            "It runs from Highway 6 to Highway 2.",
            "It runs from Highway 1 to Highway 2.",
            "Ring Road connects Highway 6 and Highway 11 to Highway 1.")[0])
        self.assertFalse(relation_gate(
            "Wigan Warriors are based in Wigan.",
            "Wigan Warriors are based in Greater Manchester.",
            "Game [HEADER] [COL] Opposition [COL] Venue "
            "[ROW] [COL] Wigan Warriors [COL] Wigan, Greater Manchester")[0])

    def test_strict_transfer_requires_complete_sentence_and_destination(self):
        ref = ("Wigan Transfers - Transfers out - Table-0-1 "
               "[HEADER] [COL] Name [COL] To [COL] Fee "
               "[ROW] [COL] Josh Windass [COL] Sheffield Wednesday [COL] Free")
        edit = {"source_sentences": ["Joshua Windass plays for Wigan."],
                "replacement": "Joshua Windass plays for Sheffield Wednesday.",
                "evidence_items": [ref]}
        detail = {"kind": "table", "index": 0, "refs": [0]}
        self.assertIsNotNone(strict_transfer(edit, detail)[0])
        bad = {**edit, "replacement": "Joshua Windass plays for as a winger for Sheffield Wednesday."}
        self.assertIsNone(strict_transfer(bad, detail)[0])
        missing = {**edit, "replacement": "Joshua Windass plays for another club."}
        self.assertIsNone(strict_transfer(missing, detail)[0])


if __name__ == "__main__":
    unittest.main()
