"""Regression tests for v4 data, cross-fit splits, plans and evidence gates."""

import unittest
import json
from pathlib import Path
import tempfile

from span_editor.compare_v4 import compare
from span_editor.evaluate_v4 import (inference_view, oracle_pair, prediction,
                                     select_ids, updater_protocol_path)
from span_editor.recover_selector_v4 import inspect_protocol, recover
from span_editor.train_selector import sentence_shortlist
from span_editor.train_selector_v4 import (complete_checkpoint, fold_for,
                                           latest_checkpoint)
from span_editor.train_updater_v4 import IndexedJsonlDataset, training_choices
from span_editor.v4_data import convert_file, convert_row, load
from span_editor.v4_plan import (apply_plan, build_plan, edit_prompt,
                                 format_evidence, parse_answer, table_fields, target,
                                 validate_edit)
from span_editor.verifier_v5 import counterfactuals, select_candidate, training_records
from span_editor.probe_slot_v6 import aligned_change, probe, representable


def raw(split="train"):
    old = "José joined Example FC in 2018."
    new = "José joined Example FC in 2020."
    second = "The club was founded in 1901."
    return {"id": 91, "split": split, "source_dataset": "FRUIT-WIKI",
            "input": (f"[0] {old} [1] {second} [CONTEXT] "
                      "(0) Rival FC roster: José joined in 2021. "
                      "(1) Example FC roster: José joined in 2020."),
            "target": f"(1) {new} [1]",
            "source": f"{old} {second}", "gold": f"{new} {second}"}


class V4Test(unittest.TestCase):
    def test_wider_data_and_reference_quality(self):
        row, reason = convert_row(raw())
        self.assertIsNone(reason)
        self.assertEqual(row["reference_ids"], [1])
        self.assertEqual(row["new_numbers"], ["2020"])
        bad = raw()
        bad["input"] = bad["input"].replace("joined in 2020", "joined in 2019")
        self.assertEqual(convert_row(bad)[1],
                         "new_number_absent_from_cited_evidence")
        dev = raw("dev")
        dev["input"] = dev["input"].replace("joined in 2020", "joined in 2019")
        self.assertIsNotNone(convert_row(dev)[0])

    def test_converter_streams_official_partition(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            base = Path(folder)
            for split, shard in (("train", "00000"), ("dev", "00009")):
                source = base / f"{split}_{shard}.jsonl"
                target_file = base / f"{split}.jsonl"
                source.write_text(json.dumps(raw(split)), encoding="utf-8")
                target_file.write_text("", encoding="utf-8")
                counts = convert_file(source, target_file, split, set())
                self.assertEqual(counts["kept"], 1)
                self.assertEqual(len(load(target_file, split)), 1)

    def test_resume_ignores_partial_quota_failed_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            good = root / "checkpoint-1000"
            bad = root / "checkpoint-2000"
            good.mkdir()
            bad.mkdir()
            for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt",
                         "model.safetensors"):
                (good / name).write_text("test", encoding="utf-8")
            (bad / "model.safetensors").write_text("partial", encoding="utf-8")
            self.assertTrue(complete_checkpoint(good))
            self.assertFalse(complete_checkpoint(bad))
            self.assertEqual(latest_checkpoint(root), good)

    def test_recovery_moves_complete_checkpoint_and_clears_failed_save(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            source = root / "workspace"
            scratch = root / "scratch"
            good = source / "checkpoint-1000"
            bad = source / "checkpoint-2000"
            good.mkdir(parents=True)
            bad.mkdir()
            for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt",
                         "model.safetensors"):
                (good / name).write_text("test", encoding="utf-8")
            (bad / "scheduler.pt").write_bytes(b"")
            report = recover(source, scratch)
            self.assertEqual(report["recovered_checkpoint"],
                             str(scratch / "checkpoint-1000"))
            self.assertFalse(report["restart_from_zero"])
            self.assertFalse(good.exists())
            self.assertFalse(bad.exists())
            self.assertTrue(complete_checkpoint(scratch / "checkpoint-1000"))

    def test_recovery_quarantines_quota_damaged_protocol(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            protocol = Path(folder) / "protocol.json"
            protocol.write_text('{"role":', encoding="utf-8")
            backup = inspect_protocol(protocol, 0)
            self.assertEqual(backup, str(protocol.with_name("protocol.json.quota_failed")))
            self.assertFalse(protocol.exists())
            self.assertTrue(Path(backup).is_file())

    def test_checkpoint_diagnostic_uses_only_previously_inspected_ids(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            seen = root / "seen.json"
            seen.write_text(json.dumps({"role": "held_out_silver_span_edit",
                                        "ids": [1, 2, 3]}), encoding="utf-8")
            self.assertEqual(select_ids(seen, {1: {}, 3: {}}, True, 1), [1])
            with self.assertRaisesRegex(ValueError, "invalid frozen"):
                select_ids(seen, {1: {}, 2: {}, 3: {}})
            checkpoint = root / "checkpoints" / "checkpoint-1000"
            checkpoint.mkdir(parents=True)
            protocol = root / "protocol.json"
            protocol.write_text("{}", encoding="utf-8")
            self.assertEqual(updater_protocol_path(checkpoint), protocol)

    def test_disk_backed_training_examples(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "encoded.jsonl"
            rows = [{"input_ids": [1, 2], "attention_mask": [1, 1],
                     "labels": [3]},
                    {"input_ids": [4], "attention_mask": [1],
                     "labels": [5, 6]}]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                            encoding="utf-8")
            dataset = IndexedJsonlDataset(path)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[1], rows[1])
            self.assertEqual(dataset[0], rows[0])
            with self.assertRaises(IndexError):
                _ = dataset[2]

    def test_oof_training_choices_have_positive_and_wrong_evidence(self):
        row, _ = convert_row(raw())
        proposals = [{"sentence_index": 0, "evidence_id": 0},
                     {"sentence_index": 1, "evidence_id": 1},
                     {"sentence_index": 0, "evidence_id": 1}]
        self.assertEqual(training_choices(row, proposals),
                         [(0, 1), (0, 0), (1, 1)])
        self.assertEqual(target(row, 0, 1), "EDIT: José joined Example FC in 2020.")
        self.assertEqual(target(row, 0, 0), "KEEP")
        self.assertEqual(fold_for(91, 3), fold_for(91, 3))

    def test_edit_only_generator_has_positive_targets_and_oracle_is_diagnostic(self):
        row, _ = convert_row(raw())
        proposals = [{"sentence_index": 0, "evidence_id": 0},
                     {"sentence_index": 0, "evidence_id": 1}]
        self.assertEqual(training_choices(row, proposals, max_negatives=0),
                         [(0, 1)])
        self.assertIn("Output exactly EDIT:", edit_prompt(row, 0, 1))
        self.assertIn("Evidence (1):", edit_prompt(row, 0, 1))
        self.assertEqual(oracle_pair(row)[0]["evidence_id"], 1)
        self.assertEqual(oracle_pair({**row, "reference_ids": []}), [])

    def test_plan_copies_other_sentences_and_hides_labels(self):
        row, _ = convert_row(raw())
        view = inference_view(row)
        self.assertNotIn("gold", view)
        self.assertNotIn("reference_ids", view)
        sentence, checks = parse_answer("EDIT: José joined Example FC in 2020.")
        self.assertEqual(checks, [])
        self.assertEqual(validate_edit(row["old"], sentence,
                                       row["evidence_items"][1]), [])
        plan = build_plan(view, 0, 1, sentence, [])
        self.assertEqual(apply_plan(view, plan), row["gold"])
        self.assertTrue(prediction(row, plan)["scores"]["full_exact"])
        self.assertIsNone(parse_answer("KEEP")[0])

    def test_inference_view_supplies_selector_evidence(self):
        row, _ = convert_row(raw())
        view = inference_view(row)
        self.assertEqual(view["evidence"], row["evidence"])
        self.assertEqual(set(sentence_shortlist(view, 2)), {0, 1})
        self.assertNotIn("reference_ids", view)

    def test_table_column_and_numeric_checks(self):
        item = ("Transfers [HEADER] [COL] Player [COL] From [COL] To "
                "[ROW] [COL] José [COL] Rival FC [COL] Example FC")
        self.assertIn("From: Rival FC", format_evidence(item))
        old = "José played for Old FC."
        wrong = "José played for Rival FC."
        self.assertIn("destination_relation_conflicts_with_table_column",
                      validate_edit(old, wrong, item))
        self.assertIn("new_number_absent_from_evidence",
                      validate_edit("He joined in 2018.", "He joined in 2022.", item))

    def test_evidence_parser_preserves_training_prompt_and_checks_empty_cells(self):
        item = ("Transfers [HEADER] [COL] Player [COL] From [COL] To [COL] Ref "
                "[ROW] [COL] Matt Eisenhuth [COL] Wests Tigers "
                "[COL] Penrith Panthers [COL]")
        self.assertEqual(format_evidence(item), item)
        self.assertEqual(table_fields(item)[2], ("To", "Penrith Panthers"))
        self.assertEqual(validate_edit("He plays for Wests Tigers.",
                                       "He plays for Penrith Panthers.", item), [])

    def test_page_title_underscores_do_not_reject_supported_name(self):
        old = "She joined Corona Brașov."
        new = "She joined CSM București."
        evidence = "CSM_București_(women's_handball) She joined CSM București."
        self.assertEqual(validate_edit(old, new, evidence), [])

    def test_table_manager_is_not_player_club(self):
        item = ("2020 season [HEADER] [COL] Team [COL] Manager [COL] Captain "
                "[ROW] [COL] Asia Euro United [COL] Sok Veasna [COL] Lay Raksmey")
        self.assertIn("player_club_relation_conflicts_with_table_column",
                      validate_edit("He is a footballer for Svay Rieng.",
                                    "He is a footballer for Sok Veasna.", item))

    def test_verifier_negatives_change_table_relation(self):
        item = ("Transfers [HEADER] [COL] Player [COL] 2020 Club [COL] 2021 Club "
                "[ROW] [COL] Matt Eisenhuth [COL] Wests Tigers "
                "[COL] Penrith Panthers")
        negatives = counterfactuals("He plays for Wests Tigers.",
                                    "He plays for Penrith Panthers.", item)
        self.assertEqual({kind for _, _, kind in negatives},
                         {"wrong_column_value", "swapped_table_columns"})
        self.assertIn("2021 Club: Wests Tigers", negatives[1][1])
        self.assertEqual(counterfactuals("He plays for Wests Tigers.",
                                         "He plays for Penrith Panthers.",
                                         "No table here"), [])
        records, counts = training_records([{
            "id": 1, "old": "He plays for Wests Tigers.",
            "replacement": "He plays for Penrith Panthers.",
            "reference_ids": [0], "evidence_items": [item]}])
        self.assertEqual([record[2] for record in records], [1, 0, 0])
        self.assertEqual(counts["swapped_table_columns"], 1)

    def test_verifier_training_and_inference_do_not_use_gold_to_select(self):
        row, _ = convert_row(raw())
        records, counts = training_records([row])
        self.assertEqual(counts["positive"], 1)
        self.assertEqual(records[0][2], 1)
        candidates = [{"plan": {"new_sentence": "A"}, "rechecks": [], "pair": 0},
                      {"plan": {"new_sentence": "B"}, "rechecks": [], "pair": 1}]
        self.assertIs(select_candidate(candidates, [0.6, 0.9], 0.8), candidates[1])
        self.assertIsNone(select_candidate(candidates, [0.6, 0.7], 0.8))

    def test_single_value_oracle_probe_expands_shared_word_suffix(self):
        row = {"id": 1, "old": "He plays for Wests Tigers.",
               "replacement": "He plays for Penrith Panthers.",
               "reference_ids": [0], "new_numbers": [],
               "evidence_items": [
                   "Transfers [HEADER] [COL] Player [COL] 2020 Club [COL] 2021 Club "
                   "[ROW] [COL] Matt Eisenhuth [COL] Wests Tigers "
                   "[COL] Penrith Panthers"]}
        self.assertEqual(aligned_change(row["old"], row["replacement"])[2],
                         "Penrith Panthers")
        self.assertTrue(representable(row)["field"])
        self.assertEqual(probe([row])["counts"]["field"], 1)
        row["replacement"] = "He joined the Penrith Panthers in 2021."
        self.assertFalse(representable(row)["field"])

    def test_paired_comparison_refuses_different_silver_targets(self):
        old = {91: {"id": 91, "source": "old", "gold_full": "new",
                    "v2_forced": {"scores": {"full_exact": False,
                                             "changed": True}}}}
        newer = {91: {"id": 91, "source": "old", "gold_full": "new",
                      "gold_new_numbers": [],
                      "v4_unverified": {"scores": {"full_exact": True,
                                                   "changed": True}},
                      "v4_verified": {"scores": {"full_exact": True,
                                                 "changed": True}}}}
        _, report = compare(old, newer)
        self.assertEqual(report["v4_verified_only_exact"], 1)
        with self.assertRaisesRegex(ValueError, "target mismatch"):
            compare(old, {91: {**newer[91], "gold_full": "other"}})


if __name__ == "__main__":
    unittest.main()
