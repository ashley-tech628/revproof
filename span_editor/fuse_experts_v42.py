"""Conservative late fusion of full-edit, short-span, and typed-table experts.

The policy is fixed before gold labels are opened: keep a valid full edit;
otherwise use a strictly aligned table candidate or the first valid local
Qwen candidate. No gold score or oracle selection enters this module.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_gold_v42 import load_inputs


def choose(full, local, source, policy="invalid_only"):
    if policy not in {"invalid_only", "invalid_or_copy_table"}:
        raise ValueError("unknown fusion policy")
    base = full["normalized_targets"]
    if full["status"] == "valid" and (
            policy == "invalid_only" or base != source):
        return base, "full_edit"
    candidates = local["candidates"]
    table = next((c for c in candidates
                  if c["branch"] in {"table_copy", "table_relation_repair"}
                  and c.get("status") == "valid"), None)
    if table is not None:
        return table["normalized_targets"], table["branch"]
    if full["status"] != "valid":
        qwen = next((c for c in candidates
                     if c["branch"] == "qwen14_local" and c.get("status") == "valid"),
                    None)
        if qwen is not None:
            return qwen["normalized_targets"], "qwen14_local"
    return base, "full_edit"


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputonly", type=Path, required=True)
    ap.add_argument("--full-rows", type=Path, required=True,
                    help="Directory containing full-edit completed_rows")
    ap.add_argument("--local-candidates", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--policy", choices=("invalid_only", "invalid_or_copy_table"),
                    default="invalid_only")
    args = ap.parse_args()
    inputs = load_inputs(args.inputonly)
    locals_ = read(args.local_candidates)
    if len(locals_) != 914:
        ap.error("local candidates must contain all 914 gold rows")
    full = [json.loads((args.full_rows / f"{i:04d}.json").read_text(encoding="utf-8"))
            for i in range(914)]
    if any(full[i]["row_index"] != i or locals_[i]["row_index"] != i
           for i in range(914)):
        ap.error("expert row order mismatch")
    full_predictions = args.full_rows.parent / "predictions.jsonl"
    if not full_predictions.is_file():
        ap.error("complete full-edit prediction file is missing")
    protocol = {"role": "v42_gold_fixed_policy_late_fusion", "n": 914,
                "policy": args.policy,
                "sha256": {str(p): sha256(p) for p in
                           (args.inputonly, args.local_candidates, full_predictions)},
                "warning": "Policy chosen without gold labels; score separately after output is fixed."}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists():
        old = json.loads(pf.read_text(encoding="utf-8"))
        if any(old.get(key) != protocol.get(key) for key in
               ("role", "n", "policy", "sha256")):
            ap.error("fusion output directory already has another policy or input")
    counts = Counter()
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as out, \
         (args.output / "decisions.jsonl").open("w", encoding="utf-8") as decisions:
        for i, (source, base, local) in enumerate(zip(inputs, full, locals_)):
            text, branch = choose(base, local, source["normalized_inputs"], args.policy)
            out.write(json.dumps({"normalized_targets": text}, ensure_ascii=False) + "\n")
            decisions.write(json.dumps({"row_index": i, "branch": branch,
                                        "full_status": base["status"]}) + "\n")
            counts[branch] += 1
    protocol["chosen_branches"] = dict(counts)
    pf.write_text(
        json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)


if __name__ == "__main__":
    main()
