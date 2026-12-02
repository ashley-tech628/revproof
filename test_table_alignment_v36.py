import unittest

from span_editor.table_alignment_v36 import align_table_row


class TableAlignmentTests(unittest.TestCase):
    def test_row_decoration_keeps_column_alignment(self):
        item = ("Norway [HEADER] [COL] Name [COL] County "
                "[ROW] --- [COL] Salangen [COL] Troms og Finnmark")
        result = align_table_row(item)
        self.assertEqual(result["status"], "aligned")
        self.assertEqual(result["fields"][1],
                         {"header": "County", "value": "Troms og Finnmark"})

    def test_style_decoration_keeps_column_alignment(self):
        item = ("Transfers [HEADER] [COL] Player [COL] New team(s) "
                "[ROW] style=\"text-align: center\" [COL] Tyler Johnson "
                "[COL] Brooklyn Nets")
        result = align_table_row(item)
        self.assertEqual(result["status"], "aligned")
        self.assertEqual(result["fields"][1]["value"], "Brooklyn Nets")

    def test_ragged_columns_abstain(self):
        item = ("Teams [HEADER] [COL] Team [COL] City [COL] Coach "
                "[ROW] [COL] Lightning [COL] Putian")
        result = align_table_row(item)
        self.assertEqual(result["status"], "ragged_columns")
        self.assertEqual(result["fields"], [])

    def test_unmarked_row_abstains(self):
        item = "Results [HEADER] [COL] Rider [ROW] Mykhailo Khalilov"
        self.assertEqual(align_table_row(item)["status"], "unmarked_first_cell")


if __name__ == "__main__":
    unittest.main()
