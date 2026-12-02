"""Resumable collection of real Qwen, typed-table and prose-plan candidates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import generate as generate_qwen
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_multiloc_v28 import proposal_pool
from span_editor.evaluate_v2 import inference_view
from span_editor.fusion_v27 import candidate as span_candidate
from span_editor.fusion_v40 import (parse_prose, prose_messages, splice_sentence,
                                    table_candidates)
from span_editor.validate_locator_v25 import (locator_protocol,
                                               select_frozen_rows)
from span_editor.v2_data import load


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def train_rows(path, limit):
    rows = load(path, "train")
    return sorted(rows, key=lambda row: hashlib.sha256(
        f"v40:{row['id']}".encode()).digest())[:limit]


def prose_generate(model, tokenizer, source, location, max_input, torch):
    prompt = tokenizer.apply_chat_template(
        prose_messages(source, location), tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_input:
        return None, "input_too_long", None
    batch = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    batch = {key: value.to(model.device) for key, value in batch.items()}
    # The V21 adapter was trained to emit short-span JSON. Use its instruction
    # base for the independent full-sentence plan without loading another model.
    with model.disable_adapter(), torch.inference_mode():
        out = model.generate(**batch, do_sample=False, max_new_tokens=180,
                             pad_token_id=tokenizer.pad_token_id)
    raw = tokenizer.decode(out[0, batch["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip()
    candidate, status = parse_prose(source, location, raw)
    return candidate, status, raw


def baseline_from_saved(source, saved):
    loc = saved.get("selected_candidate")
    prediction = saved["predicted"]
    if not loc:
        return None, "missing_location"
    result = splice_sentence(source, loc, prediction["replacement"], "qwen_baseline")
    if result is None and prediction["full"] == source["source"]:
        result = {"branch": "qwen_baseline", "location": loc,
                  "replacement": source["source_sentences"][loc["sentence_index"]],
                  "full": source["source"], "plan": {}}
    if result is None or result["full"] != prediction["full"]:
        raise ValueError(f"saved baseline cannot be reconstructed: {source['id']}")
    return result, "saved"


def collect_one(row, saved, models, toks, lengths, generator, gen_tok,
                gp, torch):
    source = inference_view(row)
    if saved is None:
        pool = proposal_pool(source, models, toks, lengths, torch)
        location = pool[0] if pool else None
        if location is None:
            return {"id": row["id"], "status": "no_location", "candidates": []}
        baseline, status = None, "no_valid_qwen"
        for proposal in pool[:8]:
            answer, status = generate_qwen(
                generator, gen_tok, source, proposal,
                gp["max_input_tokens"], gp["max_target_tokens"], torch)
            if answer and answer.get("phrase"):
                location = proposal
                baseline = span_candidate(source, location, answer["phrase"],
                                          "qwen_baseline")
                if baseline:
                    break
        if baseline:
            baseline = {"branch": "qwen_baseline", "location": location,
                        "replacement": baseline["replacement"],
                        "full": baseline["full"], "plan": {}}
        else:
            baseline = {"branch": "qwen_baseline", "location": location,
                        "replacement": source["source_sentences"][location["sentence_index"]],
                        "full": source["source"], "plan": {}}
    else:
        baseline, status = baseline_from_saved(source, saved)
        if baseline is None:
            return {"id": row["id"], "status": status, "candidates": []}
        location = baseline["location"]
    table = table_candidates(source, location)
    prose, prose_status, raw = prose_generate(
        generator, gen_tok, source, location, gp["max_input_tokens"], torch)
    candidates = [baseline]
    seen = {baseline["full"]}
    for item in [*table, prose]:
        if item and item["full"] not in seen:
            candidates.append(item)
            seen.add(item["full"])
    # Gold enters only after every candidate has been generated and deduplicated.
    return {"id": row["id"], "status": status, "prose_status": prose_status,
            "prose_raw": raw, "candidates": candidates,
            "silver_exact": [c["full"] == row["gold"] for c in candidates],
            "gold": row["gold"], "source": row["source"]}


def summarize(rows, target):
    usable = [x for x in rows if x["candidates"]]
    return {"role": "v40_real_candidate_collection", "completed": len(rows),
            "target": target, "usable": len(usable),
            "baseline_exact": sum(x["silver_exact"][0] for x in usable),
            "union_exact": sum(any(x["silver_exact"]) for x in usable),
            "new_exact_beyond_baseline": sum(any(x["silver_exact"][1:]) and
                                             not x["silver_exact"][0] for x in usable),
            "branches": dict(Counter(c["branch"] for x in usable
                                     for c in x["candidates"])),
            "statuses": dict(Counter(x["status"] for x in rows)),
            "prose_statuses": dict(Counter(x.get("prose_status") for x in usable)),
            "warning": "Silver exact is posthoc and does not establish factual support."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train", "frozen"), required=True)
    for name in ("dev_data", "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--train-data", type=Path)
    ap.add_argument("--split", type=Path)
    ap.add_argument("--inspected-predictions", type=Path)
    ap.add_argument("--baseline-predictions", type=Path)
    ap.add_argument("--selector", type=Path)
    ap.add_argument("--v2-locator", type=Path)
    ap.add_argument("--max-rows", type=int, default=200)
    ap.add_argument("--stop-after", type=int, default=30)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.max_rows:
        ap.error("invalid row budget")
    needed = (("train_data", "selector", "v2_locator") if args.mode == "train" else
              ("split", "inspected_predictions", "baseline_predictions"))
    if any(getattr(args, name) is None for name in needed):
        ap.error("missing required inputs for mode")
    gp = checked_adapter(args.adapter, args.dev_data)
    if args.mode == "train":
        rows = train_rows(args.train_data, args.max_rows)
        dev_ids = {r["id"] for r in load(args.dev_data, "dev")}
        if len(rows) != args.max_rows or any(r["id"] in dev_ids for r in rows):
            ap.error("train cohort is short or overlaps development")
        dirs = {"selector": args.selector, "v2": args.v2_locator}
        roles = {"selector": "reference_supervised_sentence_evidence_selector",
                 "v2": "evidence_item_span_locator_v2"}
        protocols = {n: locator_protocol(p, roles[n], sha256(args.dev_data))
                     for n, p in dirs.items()}
        saved = None
    else:
        rows = select_frozen_rows(args.dev_data, args.split,
                                  args.inspected_predictions)[:args.max_rows]
        all_saved = read_jsonl(args.baseline_predictions)
        bp_file = args.baseline_predictions.parent / "protocol.json"
        if not bp_file.is_file():
            ap.error("frozen baseline protocol missing")
        bp = json.loads(bp_file.read_text(encoding="utf-8"))
        if (bp.get("adapter_weights_sha256") !=
                sha256(checkpoint_file(args.adapter, "adapter_model")) or
                bp.get("generator_protocol_sha256") !=
                sha256(args.adapter.parent / "protocol.json")):
            ap.error("frozen Qwen baseline uses a different adapter")
        if (len(all_saved) != 300 or
                [x["id"] for x in rows] != [x["id"] for x in all_saved[:len(rows)]] or
                any(x["source"] != y["source"] for x, y in zip(rows, all_saved))):
            ap.error("frozen baseline IDs or source do not match")
        saved, dirs, protocols = all_saved, {}, {}
    files = [args.dev_data, args.adapter.parent / "protocol.json",
             checkpoint_file(args.adapter, "adapter_model"), Path(__file__),
             Path(__file__).with_name("fusion_v40.py"),
             Path(__file__).with_name("evidence_plan_v37.py"),
             Path(__file__).with_name("table_alignment_v36.py"),
             Path(__file__).with_name("relation_gate_v36.py")]
    files += ([args.train_data, *[checkpoint_file(p, "model") for p in dirs.values()]]
              if args.mode == "train" else
              [args.split, args.inspected_predictions, args.baseline_predictions,
               args.baseline_predictions.parent / "protocol.json"])
    protocol = {"role": "v40_real_generated_candidate_pilot", "mode": args.mode,
                "max_rows": args.max_rows, "ids": [r["id"] for r in rows],
                "sha256": {str(p): sha256(p) for p in files},
                "warning": "All generation uses source/evidence only; gold is posthoc."}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol changed; use another directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"V40 verified {len(rows)} {args.mode} rows and generator lineage", flush=True)
    if args.prepare_only:
        return
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    pending = [i for i in range(args.stop_after)
               if not (completed / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM, AutoModelForQuestionAnswering,
                                  AutoModelForSequenceClassification, AutoTokenizer,
                                  BitsAndBytesConfig)
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        models, toks = {}, {}
        for name, path in dirs.items():
            toks[name] = AutoTokenizer.from_pretrained(path, use_fast=True)
            cls = (AutoModelForSequenceClassification if name == "selector"
                   else AutoModelForQuestionAnswering)
            models[name] = cls.from_pretrained(path).cuda().eval()
        lengths = {name: p["max_length"] for name, p in protocols.items()}
        gen_tok = AutoTokenizer.from_pretrained(gp["model"])
        if gen_tok.pad_token_id is None:
            gen_tok.pad_token = gen_tok.eos_token
        gen_tok.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(
            gp["model"], quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        generator = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            result = collect_one(rows[i], saved[i] if saved else None,
                                 models, toks, lengths, generator, gen_tok, gp, torch)
            temp = completed / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(completed / f"{i:04d}.json")
            print(f"V40 {args.mode.upper()} {i+1}/{args.stop_after} "
                  f"candidates={len(result['candidates'])} "
                  f"prose={result.get('prose_status')} "
                  f"union={any(result.get('silver_exact', []))}", flush=True)
    results = [json.loads((completed / f"{i:04d}.json").read_text(encoding="utf-8"))
               for i in range(args.stop_after)]
    if [x["id"] for x in results] != [r["id"] for r in rows[:args.stop_after]]:
        ap.error("resume IDs changed")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    with (args.output / "manual_review.jsonl").open("w", encoding="utf-8") as stream:
        for row, result in zip(rows, results):
            if len(result["candidates"]) < 2:
                continue
            loc = result["candidates"][0]["location"]
            item = {"id": row["id"], "old_sentence":
                    row["source_sentences"][loc["sentence_index"]],
                    "evidence": row["evidence_items"][loc["evidence_id"]],
                    "silver_replacement": row["replacement"],
                    "candidate_sentences": [x["replacement"] for x in result["candidates"]],
                    "branches": [x["branch"] for x in result["candidates"]],
                    "silver_exact": result["silver_exact"],
                    "new_exact_beyond_baseline":
                    any(result["silver_exact"][1:]) and not result["silver_exact"][0]}
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = summarize(results, args.stop_after)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
