"""Score all 914 FRUIT gold predictions with the publisher's UpdateROUGE.

The UpdateROUGE implementation mirrors language/fruit/metrics.py:
extract_additions, RougeScorer(rouge1, rouge2, rougeLsum), and
BootstrapAggregator(). The publisher has not released its NER scoring script;
therefore this program reports UpdateROUGE and clearly separate diagnostics.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from span_editor.common import sha256


def extract_additions(source, target):
    return " ".join(match.group(0).strip()
                    for match in re.finditer(r"[^.]+\.?", target)
                    if match.group(0) not in source)


def load(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def score(labels, predictions):
    from rouge_score import rouge_scorer, scoring

    if len(labels) != len(predictions) or len(labels) != 914:
        raise ValueError("requires 914 paired official gold predictions")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"])
    aggregator = scoring.BootstrapAggregator()
    exact = changed = 0
    statuses = Counter()
    for i, (target, prediction) in enumerate(zip(labels, predictions)):
        if target.get("row_index") != i or set(target) != {
                "row_index", "inputs", "targets", "normalized_inputs", "normalized_targets"}:
            raise ValueError(f"gold labels out of order or malformed at {i}")
        if set(prediction) != {"normalized_targets"} or not isinstance(
                prediction["normalized_targets"], str):
            raise ValueError(f"prediction malformed at {i}")
        source = target["normalized_inputs"]
        gold = target["normalized_targets"]
        guess = prediction["normalized_targets"]
        exact += guess == gold
        changed += guess != source
        target_add = extract_additions(source, gold)
        predicted_add = extract_additions(source, guess)
        if target_add or predicted_add:
            scores = scorer.score(target=target_add, prediction=predicted_add)
        else:
            scores = {name: scoring.Score(1.0, 1.0, 1.0)
                      for name in ("rouge1", "rouge2", "rougeLsum")}
        aggregator.add_scores({f"update_{name}": value for name, value in scores.items()})
        statuses["copy_source"] += guess == source
    metrics = {key: value.mid.fmeasure * 100
               for key, value in aggregator.aggregate().items()}
    published = {
        "EdiT5-3B": {"update_rouge1": 47.4, "update_rouge2": 34.0,
                       "update_rougeLsum": 41.1},
        "Llama-3-8B-QLoRA": {"update_rouge1": 44.8, "update_rouge2": 32.9,
                              "update_rougeLsum": 39.5},
    }
    comparison = {name: {
        "published": reference,
        "ours_minus_published": {key: metrics[key] - value
                                 for key, value in reference.items()}}
        for name, reference in published.items()}
    return {"role": "official_FRUIT_WIKI_gold_test_914_UpdateROUGE",
            "n": len(labels), "update_rouge": metrics,
            "published_comparison": comparison,
            "full_exact_count": exact, "full_exact_percent": exact / len(labels) * 100,
            "changed_count": changed, "copy_source_count": statuses["copy_source"],
            "warning": "UpdateROUGE matches the released metric. Exact match is an added diagnostic. Official NER and unsupported-token scripts are not released."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputlabels", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = score(load(args.inputlabels), load(args.predictions))
    result["sha256"] = {str(p): sha256(p) for p in
                        (args.inputlabels, args.predictions)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
