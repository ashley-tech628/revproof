"""Reproduce mechanical counts from the user-supplied V35 review archive."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from span_editor.table_alignment_v36 import align_table_row


ARCHIVE = Path(r"C:\Users\xinyi\Downloads\revproof_v35_pilot_review.tgz")
ROOT = "runs/"


def jsonl(stream):
    return [json.loads(line) for line in stream if line.strip()]


def main():
    with tarfile.open(ARCHIVE) as archive:
        saved = jsonl(archive.extractfile(
            ROOT + "v35_qwen30b_hard30/predictions.jsonl"))
        sample = jsonl(archive.extractfile(
            ROOT + "v35_fact_audit/manual_fact_plan_audit50.jsonl"))
        published = json.load(archive.extractfile(
            ROOT + "v35_qwen30b_hard30/summary.json"))
    assert len(saved) == published["n"] == 30
    assert len({r["id"] for r in saved}) == 30
    assert len(sample) == 50
    conditions = {}
    for kind in ("oracle", "predicted"):
        old = [bool(r["baseline_" + kind]["scores"]["full_exact"])
               for r in saved]
        new = [bool(r[kind]["fallback_prediction"]["scores"]["full_exact"])
               for r in saved]
        value = {"baseline_exact": sum(old), "new_exact": sum(new),
                 "paired_gains": sum(b and not a for a, b in zip(old, new)),
                 "paired_losses": sum(a and not b for a, b in zip(old, new)),
                 "changed_sentences": sum(
                     r["baseline_" + kind]["replacement"] !=
                     r[kind]["fallback_prediction"]["replacement"]
                     for r in saved)}
        for key in ("baseline_exact", "paired_gains", "paired_losses"):
            assert value[key] == published[kind][key]
        assert value["new_exact"] == published[kind]["model_with_invalid_fallback_exact"]
        conditions[kind] = value
    statuses = Counter()
    article_table = 0
    article_aligned = 0
    for row in sample:
        aligned = False
        has_table = False
        for cited in row["cited_evidence"]:
            status = align_table_row(cited["text"])["status"]
            statuses[status] += 1
            has_table |= status != "not_table"
            aligned |= status == "aligned"
        article_table += has_table
        article_aligned += aligned
    result = {
        "role": "v35_review_bundle_mechanical_audit",
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "n": len(saved), "ids": [r["id"] for r in saved],
        "conditions": conditions,
        "training_sample": {"n": 50, "articles_with_cited_table": article_table,
                            "articles_with_aligned_cited_row": article_aligned,
                            "evidence_item_alignment_statuses": dict(statuses)},
        "warning": "Mechanical counts only. Table alignment is not relation correctness; silver exactness is not semantic or factual support."
    }
    output = Path(__file__).with_name("v35_pilot_analysis.json")
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
