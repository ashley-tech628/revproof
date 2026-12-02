"""Test complementary V30 locations without rerunning V28/V31 generations."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import generate
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.evaluate_v31_new_locations import key, read_jsonl
from span_editor.fusion_v27 import candidate, selected_location
from span_editor.rank_candidates_v22 import silver_reachable
from span_editor.validate_locator_v25 import select_frozen_rows


KEYS = ("sentence_index", "start", "end", "evidence_id")


def tested_locations(qwen, v28, v31):
    return ([c for c in [selected_location(qwen)] if c] +
            [t["candidate"] for t in v28["new_trials"]] +
            [t["candidate"] for t in v31["new_trials"]])


def novel_chars(c, tested):
    matching = [x for x in tested if
                (x["sentence_index"], x["evidence_id"]) ==
                (c["sentence_index"], c["evidence_id"])]
    return sum(not any(x["start"] <= pos < x["end"] for x in matching)
               for pos in range(c["start"], c["end"]))


def choose_remaining(qwen, v28, v30, v31, limit=8):
    """Fixed label-free portfolio with wider boundary and pair diversity."""
    tested = tested_locations(qwen, v28, v31)
    seen = {key(c) for c in tested}
    groups = {"lexical": [], "boundary": [], "baseline": []}
    for c in v30["augmented_candidates"]:
        if key(c) in seen:
            continue
        seen.add(key(c))
        kind = ("lexical" if c.get("origin") == "v30_lexical_pair" else
                "boundary" if c.get("origin") == "v30_boundary_expansion" else
                "baseline")
        groups[kind].append(c)
    groups["boundary"].sort(
        key=lambda c: (-novel_chars(c, tested), c.get("parent_rank", 10**9),
                       c["sentence_index"], c["start"], c["end"]))
    quotas = {"lexical": min(3, limit), "boundary": min(4, limit),
              "baseline": min(1, limit)}
    selected, selected_keys = [], set()
    def take(kind, quota):
        for distinct in (True, False):
            for c in groups[kind]:
                if sum(x["_kind"] == kind for x in selected) >= quota or len(selected) >= limit:
                    return
                pair = (c["sentence_index"], c["evidence_id"])
                used_pairs = {(x["sentence_index"], x["evidence_id"]) for x in selected}
                if key(c) in selected_keys or (distinct and pair in used_pairs):
                    continue
                selected_keys.add(key(c))
                selected.append({**{k: c[k] for k in KEYS},
                                 "origin": c.get("origin", "v28_pool"),
                                 "_kind": kind})
    for kind in ("lexical", "boundary", "baseline"):
        take(kind, quotas[kind])
    if len(selected) < limit:
        for kind in ("lexical", "boundary", "baseline"):
            take(kind, limit)
    return [{k: v for k, v in c.items() if k != "_kind"}
            for c in selected[:limit]]


def baseline_fulls(v31):
    return v31["baseline_fulls"] + [t["full"] for t in v31["new_trials"]
                                    if t["full"]]


def selection_probe(rows, qwen, v28, v30, v31, budget):
    old = new = pool = selected_count = 0
    recovered = []
    for row, q, a, b, c in zip(rows, qwen, v28, v30, v31):
        prior = any(silver_reachable(row, x) for x in tested_locations(q, a, c))
        chosen = choose_remaining(q, a, b, c, budget)
        after = prior or any(silver_reachable(row, x) for x in chosen)
        pool += any(silver_reachable(row, x) for x in b["augmented_candidates"])
        selected_count += len(chosen)
        old += prior
        new += after
        if after and not prior:
            recovered.append(row["id"])
    return {"baseline_tested_silver_reachable": old,
            "v32_tested_silver_reachable": new,
            "full_v30_pool_silver_reachable": pool,
            "new_locations_selected": selected_count,
            "newly_reached_ids": recovered}


def run_row(row, qwen, v28, v30, v31, model, tokenizer, gp, torch, budget):
    source = inference_view(row)
    selected = choose_remaining(qwen, v28, v30, v31, budget)
    trials = []
    for c in selected:
        answer, status = generate(model, tokenizer, source, c,
                                  gp["max_input_tokens"], gp["max_target_tokens"], torch)
        phrase = answer.get("phrase") if answer else None
        edit = candidate(source, c, phrase, "v32_qwen") if phrase else None
        trials.append({"candidate": c, "answer": answer, "status": status,
                       "full": edit["full"] if edit else None})
    before = baseline_fulls(v31)
    return {"id": row["id"], "source": row["source"], "gold": row["gold"],
            "v31_fulls": before, "new_trials": trials,
            "v31_union_exact": row["gold"] in before,
            "v32_union_exact": row["gold"] in before or
                               any(t["full"] == row["gold"] for t in trials)}


def summary(saved, target, budget):
    return {"role": "v32_frozen_remaining_location_pilot",
            "n": len(saved), "target_n": target,
            "new_locations_per_article": budget,
            "v31_union_exact": sum(x["v31_union_exact"] for x in saved),
            "v32_union_exact": sum(x["v32_union_exact"] for x in saved),
            "new_exact_beyond_v31": sum(x["v32_union_exact"] and
                                         not x["v31_union_exact"] for x in saved),
            "new_trials": sum(len(x["new_trials"]) for x in saved),
            "statuses": dict(Counter(t["status"] for x in saved
                                     for t in x["new_trials"])),
            "warning": "Candidate union is a posthoc silver oracle, not selected editing accuracy or factual support."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "v28_predictions", "v30_predictions", "v31_predictions",
                 "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--stop-after", type=int, default=30)
    ap.add_argument("--new-candidates", type=int, default=8)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.max_rows <= 100 or not 1 <= args.new_candidates <= 12:
        ap.error("invalid row or candidate budget")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    qwen = read_jsonl(args.qwen_predictions)
    v28 = read_jsonl(args.v28_predictions)
    v30 = read_jsonl(args.v30_predictions)
    v31 = read_jsonl(args.v31_predictions)
    if (len(qwen) != 300 or len(v28) != 100 or
            len(v30) != 100 or len(v31) != 100):
        ap.error("expected complete V26/V28/V30/V31 saved outputs")
    if any(r["id"] != q["id"] or r["id"] != a["id"] or
           r["id"] != b["id"] or r["id"] != c["id"] or
           c["union_exact"] != (r["gold"] in baseline_fulls(c))
           for r, q, a, b, c in zip(frozen[:100], qwen[:100], v28, v30, v31)):
        ap.error("saved rows are not aligned")
    gp = checked_adapter(args.adapter, args.data)
    baseline_meta = json.loads((args.qwen_predictions.parent / "protocol.json").read_text(encoding="utf-8"))
    if (baseline_meta.get("adapter_weights_sha256") !=
            sha256(checkpoint_file(args.adapter, "adapter_model")) or
            baseline_meta.get("generator_protocol_sha256") !=
            sha256(args.adapter.parent / "protocol.json")):
        ap.error("Qwen adapter differs from frozen V26")
    v31_meta = json.loads((args.v31_predictions.parent / "protocol.json").read_text(encoding="utf-8"))
    if (v31_meta.get("v30_predictions_sha256") != sha256(args.v30_predictions) or
            v31_meta.get("v28_predictions_sha256") != sha256(args.v28_predictions)):
        ap.error("V31 model inputs differ from V30/V28")
    protocol = {"role": "v32_frozen_remaining_location_pilot",
                "ids": [r["id"] for r in frozen[:args.max_rows]],
                "v31_predictions_sha256": sha256(args.v31_predictions),
                "v30_predictions_sha256": sha256(args.v30_predictions),
                "qwen_adapter_weights_sha256": sha256(checkpoint_file(args.adapter, "adapter_model")),
                "new_candidates": args.new_candidates,
                "selection": "remaining lexical pairs, wider boundary windows, then untried base",
                "code_sha256": sha256(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol changed")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    probe = selection_probe(frozen[:args.max_rows], qwen, v28, v30, v31,
                            args.new_candidates)
    reported_old = sum(c["baseline_tested_silver_reachable"] or
                       c["tested_silver_reachable"] for c in v31[:args.max_rows])
    if probe["baseline_tested_silver_reachable"] != reported_old:
        ap.error("V31 reachability does not match the reconstructed tested locations")
    (args.output / "selection_probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    print(json.dumps(probe, indent=2), flush=True)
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
            result = run_row(frozen[i], qwen[i], v28[i], v30[i], v31[i],
                             model, tokenizer, gp, torch, args.new_candidates)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V32 QWEN {i+1}/{args.stop_after} "
                  f"old={result['v31_union_exact']} "
                  f"union={result['v32_union_exact']}", flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.stop_after)]
    if [x["id"] for x in saved] != [r["id"] for r in frozen[:args.stop_after]]:
        ap.error("resume IDs differ")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for x in saved:
            stream.write(json.dumps(x, ensure_ascii=False) + "\n")
    result = summary(saved, args.max_rows, args.new_candidates)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
