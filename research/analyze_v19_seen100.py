"""Paired V17/V19 row audit on the already inspected silver development slice."""

import json
from pathlib import Path

from span_editor.evaluate_focused_v17 import candidate_pool
from span_editor.locator_v16 import gold_reachable


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return [json.loads(line) for line in (ROOT / path).open(encoding="utf-8")]


def exact(row, key):
    return bool(row[key]["scores"]["full_exact"])


def main():
    v17 = load("runs/focused_v17_datahub_5k_v2first_seen100/predictions.jsonl")
    v19 = load("revproof_v19_boundary5k_seen100/predictions.jsonl")
    assert len(v17) == len(v19) == 100
    assert [r["id"] for r in v17] == [r["id"] for r in v19]
    for key in ("predicted", "oracle"):
        gain = [b["id"] for a, b in zip(v17, v19)
                if not exact(a, key) and exact(b, key)]
        loss = [b["id"] for a, b in zip(v17, v19)
                if exact(a, key) and not exact(b, key)]
        print(key, "v17", sum(exact(r, key) for r in v17),
              "v19", sum(exact(r, key) for r in v19),
              "gained", gain, "lost", loss)
    oracle_only = [r["id"] for r in v19 if exact(r, "oracle")
                   and not exact(r, "predicted")]
    print("v19 oracle exact but final inexact", len(oracle_only), oracle_only)
    rows = {r["id"]: r for r in load("data/fruit/span_v2/span_dev_v2.jsonl")}
    v2 = load("runs/span_v2_next100/predictions.jsonl")[:100]
    v16 = load("runs/locator_v16_colab_seen100_strict/predictions.jsonl")[:100]
    index = {r["id"]: (x, y) for r, x, y in zip(v19, v2, v16)}
    for limit in (1, 4, 8):
        reachable = []
        for row_id in oracle_only:
            row, (x, y) = rows[row_id], index[row_id]
            old = row["source_sentences"][row["edit_index"]]
            if any(c["sentence_index"] == row["edit_index"] and
                   c["evidence_id"] in row["reference_ids"] and
                   gold_reachable(old, row["replacement"], c["start"], c["end"])
                   for c in candidate_pool(x, y, limit)):
                reachable.append(row_id)
        print("oracle_only cited-reconstructable top", limit,
              len(reachable), reachable)
    for a, b in zip(v17, v19):
        if exact(a, "predicted") != exact(b, "predicted"):
            print("changed_final", b["id"], "v17", exact(a, "predicted"),
                  "v19", exact(b, "predicted"),
                  "v17_origin", a["selected_origin"],
                  "v19_origin", b["selected_origin"],
                  "v19_oracle", exact(b, "oracle"),
                  "v19_first_trial", b["trials"][0]["status"] if b["trials"] else None)


if __name__ == "__main__":
    main()
