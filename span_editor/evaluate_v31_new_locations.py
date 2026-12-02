"""Generate Qwen revisions only at new V30 locations on frozen articles."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import generate
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.fusion_v27 import candidate, selected_location
from span_editor.rank_candidates_v22 import silver_reachable
from span_editor.validate_locator_v25 import select_frozen_rows


KEYS = ("sentence_index", "start", "end", "evidence_id")
CATEGORIES = ("v30_lexical_pair", "v30_boundary_expansion", "baseline_untried")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def key(c):
    return tuple(c[k] for k in KEYS)


def choose_new(qwen, v28, v30, limit=6):
    """Fixed label-free portfolio: two lexical, two expanded, two original."""
    tested = {key(c) for c in [selected_location(qwen)] if c}
    tested.update(key(t["candidate"]) for t in v28["new_trials"])
    groups = {name: [] for name in CATEGORIES}
    seen = set(tested)
    for c in v30["augmented_candidates"]:
        identifier = key(c)
        if identifier in seen:
            continue
        seen.add(identifier)
        origin = c.get("origin")
        category = (origin if origin in CATEGORIES[:2] else "baseline_untried")
        groups[category].append(c)
    # Expanded candidates have a parent rank from the original/new locator pool.
    groups["v30_boundary_expansion"].sort(
        key=lambda c: (c.get("parent_rank", 10**9), c["end"] - c["start"],
                       c["sentence_index"], c["start"]))
    chosen, used = [], set()
    def take(category, count):
        group = groups[category]
        for distinct in (True, False):
            for c in group:
                if len([x for x in chosen if x.get("_v31_category") == category]) >= count:
                    return
                pair = (c["sentence_index"], c["evidence_id"])
                if key(c) in used or (distinct and pair in
                                      {(x["sentence_index"], x["evidence_id"])
                                       for x in chosen}):
                    continue
                used.add(key(c))
                chosen.append({**{k: c[k] for k in KEYS},
                               "_v31_category": category,
                               "origin": c.get("origin", "v28_pool")})
    for group_name in CATEGORIES:
        take(group_name, min(2, limit))
        if len(chosen) >= limit:
            break
    if len(chosen) < limit:
        for group_name in CATEGORIES:
            take(group_name, limit)
            if len(chosen) >= limit:
                break
    return [{k: v for k, v in c.items() if k != "_v31_category"}
            for c in chosen[:limit]]


def existing_outputs(qwen, v28):
    return [qwen["predicted"]["full"]] + [
        t["prediction"]["full"] for t in v28["new_trials"] if t["prediction"]]


def run_row(row, qwen, v28, v30, model, tokenizer, gp, torch, budget):
    source = inference_view(row)
    selected = choose_new(qwen, v28, v30, budget)
    already = [selected_location(qwen)] + [t["candidate"] for t in v28["new_trials"]]
    baseline_reachable = any(silver_reachable(row, c) for c in already if c)
    trials = []
    for c in selected:
        answer, status = generate(model, tokenizer, source, c,
                                  gp["max_input_tokens"], gp["max_target_tokens"], torch)
        phrase = answer.get("phrase") if answer else None
        edit = candidate(source, c, phrase, "v31_qwen") if phrase else None
        trials.append({"candidate": c, "answer": answer, "status": status,
                       "full": edit["full"] if edit else None})
    baseline = existing_outputs(qwen, v28)
    # These labels are consulted only after candidate choice and generation.
    return {"id": row["id"], "source": row["source"], "gold": row["gold"],
            "baseline_fulls": baseline, "new_trials": trials,
            "baseline_tested_silver_reachable": baseline_reachable,
            "tested_silver_reachable": any(silver_reachable(row, c) for c in selected),
            "baseline_union_exact": row["gold"] in baseline,
            "union_exact": row["gold"] in baseline or
                           any(t["full"] == row["gold"] for t in trials)}


def summary(saved, target, budget):
    return {"role": "v31_frozen_qwen_new_location_pilot",
            "n": len(saved), "target_n": target, "new_locations_per_article": budget,
            "v28_union_exact": sum(x["baseline_union_exact"] for x in saved),
            "v31_union_exact": sum(x["union_exact"] for x in saved),
            "new_exact_beyond_v28": sum(x["union_exact"] and
                                         not x["baseline_union_exact"] for x in saved),
            "new_locations_tested": sum(len(x["new_trials"]) for x in saved),
            "baseline_tested_silver_reachable": sum(x["baseline_tested_silver_reachable"] for x in saved),
            "combined_tested_silver_reachable": sum(
                x["baseline_tested_silver_reachable"] or x["tested_silver_reachable"]
                for x in saved),
            "statuses": dict(Counter(t["status"] for x in saved
                                     for t in x["new_trials"])),
            "warning": "Candidate union is a posthoc silver oracle, not achieved selection accuracy or factual support."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "v28_predictions", "v30_predictions", "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--stop-after", type=int, default=30)
    ap.add_argument("--new-candidates", type=int, default=6)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.max_rows <= 100 or not 1 <= args.new_candidates <= 12:
        ap.error("invalid row or candidate budget")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    qwen = read_jsonl(args.qwen_predictions)
    v28 = read_jsonl(args.v28_predictions)
    v30 = read_jsonl(args.v30_predictions)
    if len(qwen) != 300 or len(v28) != 100 or len(v30) != 100:
        ap.error("expected saved V26 300-row, V28 100-row and V30 100-row outputs")
    if any(r["id"] != q["id"] or r["id"] != a["id"] or r["id"] != b["id"] or
           r["source"] != q["source"] or r["source"] != a["source"] or
           a["coverage"]["joint_reachable"] != b["baseline"]["joint_reachable"] or
           a["union_exact"] != (r["gold"] in existing_outputs(q, a))
           for r, q, a, b in zip(frozen[:100], qwen[:100], v28, v30)):
        ap.error("saved frozen rows or baseline coverage differ")
    gp = checked_adapter(args.adapter, args.data)
    baseline_meta = json.loads((args.qwen_predictions.parent / "protocol.json").read_text(encoding="utf-8"))
    if (baseline_meta.get("adapter_weights_sha256") !=
            sha256(checkpoint_file(args.adapter, "adapter_model")) or
            baseline_meta.get("generator_protocol_sha256") !=
            sha256(args.adapter.parent / "protocol.json")):
        ap.error("Qwen adapter differs from saved V26 baseline")
    v30_meta = json.loads((args.v30_predictions.parent / "protocol.json").read_text(encoding="utf-8"))
    if (v30_meta.get("v28_predictions_sha256") != sha256(args.v28_predictions) or
            v30_meta.get("ids") != [r["id"] for r in frozen[:100]]):
        ap.error("V30 location pool differs from V28 baseline")
    protocol = {"role": "v31_frozen_qwen_new_location_pilot",
                "ids": [r["id"] for r in frozen[:args.max_rows]],
                "qwen_predictions_sha256": sha256(args.qwen_predictions),
                "v28_predictions_sha256": sha256(args.v28_predictions),
                "v30_predictions_sha256": sha256(args.v30_predictions),
                "adapter_weights_sha256": sha256(checkpoint_file(args.adapter, "adapter_model")),
                "generator_protocol_sha256": sha256(args.adapter.parent / "protocol.json"),
                "new_candidates": args.new_candidates,
                "selection": "two lexical pairs, two boundary expansions, two untried baseline locations",
                "code_sha256": sha256(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol differs; use a new directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"V31 verified {args.max_rows} frozen articles and unchanged Qwen adapter", flush=True)
    if args.prepare_only:
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.stop_after)
               if not (row_dir / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        tokenizer = AutoTokenizer.from_pretrained(gp["model"])
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(
            gp["model"], quantization_config=quant,
            device_map={"": 0}, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            result = run_row(frozen[i], qwen[i], v28[i], v30[i],
                             model, tokenizer, gp, torch, args.new_candidates)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V31 QWEN {i+1}/{args.stop_after} "
                  f"new={len(result['new_trials'])} "
                  f"old={result['baseline_union_exact']} "
                  f"union={result['union_exact']}", flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.stop_after)]
    if [x["id"] for x in saved] != [r["id"] for r in frozen[:args.stop_after]]:
        ap.error("resume IDs differ from frozen split")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in saved:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = summary(saved, args.max_rows, args.new_candidates)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
