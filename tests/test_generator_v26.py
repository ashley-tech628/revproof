import json
from pathlib import Path
import unittest

from span_editor.validate_locator_v25 import select_frozen_rows


ROOT = Path(__file__).resolve().parents[1]


class FrozenGeneratorSplitTest(unittest.TestCase):
    def test_validation_avoids_inspected_and_reserved_articles(self):
        split_file = ROOT / "research/v25_frozen_development_split.json"
        split = json.loads(split_file.read_text(encoding="utf-8"))
        seen_file = ROOT / "runs/span_v2_next100/predictions.jsonl"
        if not seen_file.is_file():
            seen_file = ROOT / "results/span_v2_frozen_dev/v2_predictions.jsonl"
        seen = {json.loads(line)["id"] for line in seen_file.read_text(
            encoding="utf-8").splitlines() if line.strip()}
        rows = select_frozen_rows(
            ROOT / "data/fruit/span_v2/span_dev_v2.jsonl", split_file, seen_file)
        ids = {row["id"] for row in rows}
        self.assertEqual(len(ids), 300)
        self.assertFalse(ids & seen)
        self.assertFalse(ids & set(split["reserved_final_ids"]))


if __name__ == "__main__":
    unittest.main()
