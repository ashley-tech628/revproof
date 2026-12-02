"""Read the user-supplied V37 archive; no writes to the archive."""

from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

from span_editor.v2_data import load


sys.stdout.reconfigure(encoding="utf-8")
path = Path(sys.argv[1])
with tarfile.open(path, "r:gz") as tar:
    items = [json.loads(line) for line in tar.extractfile("predictions.jsonl")]
    summary = json.load(tar.extractfile("summary.json"))
print("summary", {k: summary[k] for k in ("n", "baseline_exact", "selected_exact",
                                           "paired_gains", "paired_losses", "changed")})
print("reason-counts", Counter(x["revision"].get("reason") for x in items))
rows = {row["id"]: row for row in load("data/fruit/span_v2/span_dev_v2.jsonl", "dev")}
location = Counter()
for x in items:
    row = rows[x["id"]]
    correct_sentence = x["old_sentence"] == row["old"]
    cited_texts = [row["evidence_items"][eid] for eid in row["reference_ids"]
                   if 0 <= eid < len(row["evidence_items"])]
    cited = x["evidence"] in cited_texts and bool(x["evidence"])
    location[(correct_sentence, cited, x["baseline_exact"])] += 1
print("location-and-citation", location)
for i, x in enumerate(items, 131):
    reason = x["revision"].get("reason")
    if reason in {"no_safe_clause", "loan_status_uncertain",
                  "identity_or_destination_ambiguous"}:
        print("\nROW", i, "id", x["id"], "reason", reason,
              "baseline_exact", x["baseline_exact"])
        print("OLD", x["old_sentence"][:500])
        print("BASE", x["baseline_replacement"][:500])
        print("EVIDENCE", x["evidence"][:650])
        print("SILVER", x["silver_replacement"][:500])
print("\nJOINT-CORRECT / GENERATION-MISS SAMPLE")
shown = 0
for i, x in enumerate(items, 131):
    row = rows[x["id"]]
    cited_texts = [row["evidence_items"][eid] for eid in row["reference_ids"]
                   if 0 <= eid < len(row["evidence_items"])]
    if (x["old_sentence"] == row["old"] and x["evidence"] in cited_texts
            and not x["baseline_exact"]):
        print("\nROW", i, "id", x["id"])
        print("OLD", x["old_sentence"][:360])
        print("BASE", x["baseline_replacement"][:360])
        print("SILVER", x["silver_replacement"][:360])
        print("EVIDENCE", x["evidence"][:360])
        shown += 1
        if shown == 16:
            break
