"""CPU-only feasibility audit for evidence-first sentence edits.

This is a silver-label diagnostic. It never trains a model or reports factual
support. In particular, lexical containment is only a surface proxy.
"""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re

from span_editor.common import sha256
from span_editor.v2_data import load as load_v2
from span_editor.v4_plan import table_fields
from span_editor.validate_locator_v25 import select_frozen_rows


WORD = re.compile(r"[\w]+", re.UNICODE)
NUMBER = re.compile(r"\d+(?:[.,/–-]\d+)*")
STOP = set("a an the of in on at for to and or by as is was are were from "
           "with who that this his her its it he she they".split())


def tokens(text):
    return set(WORD.findall(text.casefold())) - STOP


def removed_fragments(old, new):
    matcher = SequenceMatcher(None, old, new, autojunk=False)
    return [old[i:j].strip() for tag, i, j, _, _ in matcher.get_opcodes()
            if tag in {"replace", "delete"} and old[i:j].strip()]


def evidence_surface_plan(row):
    """Find a cited text sentence or labelled table cell containing novel words.

    An exact lexical match does not establish entity identity, temporal
    validity, entailment, or whether this is the right table row.
    """
    index = row.get("edit_index", row.get("sentence_index"))
    sentences = row["source_sentences"]
    old = sentences[index]
    replacement = row["replacement"]
    novel = tokens(replacement) - tokens(old)
    old_numbers = set(NUMBER.findall(old))
    novel_numbers = set(NUMBER.findall(replacement)) - old_numbers
    refs = list(dict.fromkeys(i for i in row.get("reference_ids", [])
                              if isinstance(i, int) and
                              0 <= i < len(row["evidence_items"]) and
                              row["evidence_items"][i]))
    cited = [(i, row["evidence_items"][i]) for i in refs]
    has_table = any("[HEADER]" in item and "[ROW]" in item
                    for _, item in cited)
    all_in_one_item = bool(novel) and any(
        novel <= tokens(item) for _, item in cited)
    all_numbers_in_one_item = not novel_numbers or any(
        novel_numbers <= set(NUMBER.findall(item)) for _, item in cited)
    record = None
    for reference_id, item in cited:
        for header, value in table_fields(item):
            if novel and novel <= tokens(value):
                record = {"kind": "table_field", "reference_id": reference_id,
                          "relation_proxy": header, "value": value}
                break
        if record:
            break
    if record is None:
        for reference_id, item in cited:
            for sentence in re.split(r"(?<=[.!?])\s+", item):
                if novel and novel <= tokens(sentence):
                    record = {"kind": "text_sentence", "reference_id": reference_id,
                              "relation_proxy": None, "value": sentence.strip()}
                    break
            if record:
                break
    return {"id": row["id"], "source_dataset": row.get("source_dataset"),
            "operation": "KEEP" if replacement == old else "REPLACE_SENTENCE",
            "old_sentence": old, "silver_sentence": replacement,
            "removed_old_fragments": removed_fragments(old, replacement),
            "novel_content_tokens": sorted(novel),
            "novel_numbers": sorted(novel_numbers), "cited_ids": refs,
            "cited_evidence": [{"reference_id": i, "text": item}
                               for i, item in cited],
            "has_cited_reference": bool(cited), "cited_table": has_table,
            "novel_tokens_in_one_cited_item": all_in_one_item,
            "novel_numbers_in_one_cited_item": all_numbers_in_one_item,
            "single_unit_surface_record": record is not None,
            "surface_record": record,
            "gold_location": {"sentence_index": index,
                              "span_start": row.get("span_start"),
                              "span_end": row.get("span_end")}}


def summarize(plans):
    counts = Counter()
    for plan in plans:
        counts[plan["operation"]] += 1
        for key in ("has_cited_reference", "cited_table",
                    "novel_tokens_in_one_cited_item",
                    "novel_numbers_in_one_cited_item",
                    "single_unit_surface_record"):
            counts[key] += bool(plan[key])
        counts["numeric"] += bool(plan["novel_numbers"])
        counts["no_novel_content_tokens"] += not bool(plan["novel_content_tokens"])
        if plan["surface_record"]:
            counts["record_" + plan["surface_record"]["kind"]] += 1
    return {"n": len(plans), "counts": dict(sorted(counts.items()))}


def read_v10(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("source_dataset") != "FRUIT-WIKI-sentence-v10" or row.get("split") != "train":
                    raise ValueError("unexpected V10 row")
                yield row


def choose_sample(plans, n=50):
    return sorted(plans, key=lambda p: hashlib.sha256(
        f"v35-review:{p['id']}".encode()).digest())[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v10_train", "v2_dev", "v10_dev", "split",
                 "inspected_predictions", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    v2_train = load_v2(args.v2_train, "train")
    frozen = select_frozen_rows(args.v2_dev, args.split, args.inspected_predictions)
    dev_ids = {r["id"] for r in load_v2(args.v2_dev, "dev")}
    with args.v10_dev.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("split") != "dev":
                    raise ValueError("unexpected V10 development row")
                dev_ids.add(row["id"])
    train_ids = set()
    train_v2, train_v10 = [], []
    for row in v2_train:
        if row["id"] in dev_ids:
            raise ValueError("V2 train/development article overlap")
        train_ids.add(row["id"])
        train_v2.append(evidence_surface_plan(row))
    duplicate_v10, v10_rows = 0, 0
    for row in read_v10(args.v10_train):
        v10_rows += 1
        if row["id"] in dev_ids:
            raise ValueError("V10 train/development article overlap")
        if row["id"] in train_ids:
            duplicate_v10 += 1
            continue
        train_ids.add(row["id"])
        train_v10.append(evidence_surface_plan(row))
    frozen_plans = [evidence_surface_plan(row) for row in frozen]
    report = {"role": "v35_silver_fact_plan_feasibility_audit",
              "train_v2": summarize(train_v2),
              "train_v10_new_articles": summarize(train_v10),
              "train_unique_articles": len(train_ids),
              "v10_rows_scanned": v10_rows,
              "v10_duplicate_or_v2_articles_skipped": duplicate_v10,
              "frozen300": summarize(frozen_plans),
              "hard_rows_101_130": summarize(frozen_plans[100:130]),
              "source_sha256": {str(p): sha256(p) for p in (
                  args.v2_train, args.v10_train, args.v2_dev, args.v10_dev, args.split,
                  args.inspected_predictions)},
              "warning": "Gold is used only for this posthoc silver diagnostic. Surface token containment is neither a semantic fact plan nor evidence support. Current V2/V10 sources may contain only replacement labels; KEEP/DELETE/INSERT supervision must be sourced separately."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "manual_fact_plan_audit50.jsonl").open("w", encoding="utf-8") as stream:
        for plan in choose_sample(train_v2 + train_v10):
            stream.write(json.dumps(plan, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
