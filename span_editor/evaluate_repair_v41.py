"""Paired evaluation of baseline Qwen drafts and evidence-conditioned repair."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.collect_repair_v41 import cohort
from span_editor.common import sha256
from span_editor.evaluate import edit_content_f1, reconstruct_at
from span_editor.evaluate_generator_v26 import checkpoint_file
from span_editor.repair_v41 import apply_answer, messages
from span_editor.train_repair_v41 import read_drafts, split_id
from span_editor.validate_locator_v25 import select_frozen_rows


def generate(model, tokenizer, old, draft, evidence, evidence_id, max_input, max_target, torch):
    prompt = tokenizer.apply_chat_template(
        messages(old, draft, evidence, evidence_id), tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_input:
        return draft, "input_too_long", ""
    batch = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    batch = {key: value.to(model.device) for key, value in batch.items()}
    with torch.inference_mode():
        out = model.generate(**batch, do_sample=False, max_new_tokens=max_target,
                             pad_token_id=tokenizer.pad_token_id)
    raw = tokenizer.decode(out[0, batch["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip()
    revised, status = apply_answer(raw, draft, evidence)
    return revised, status, raw


def summarize(results, role):
    n = len(results)
    return {"role": role, "n": n,
            "baseline_exact": sum(r["baseline_exact"] for r in results),
            "repaired_exact": sum(r["repaired_exact"] for r in results),
            "paired_gains": sum(r["repaired_exact"] and not r["baseline_exact"]
                                for r in results),
            "paired_losses": sum(r["baseline_exact"] and not r["repaired_exact"]
                                 for r in results),
            "mean_edit_f1": {"baseline": sum(r["baseline_edit_f1"] for r in results) / n,
                             "repaired": sum(r["repaired_edit_f1"] for r in results) / n},
            "statuses": dict(Counter(r["status"] for r in results)),
            "warning": "Silver exact is not proof of factual support; held uses training articles."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("held", "frozen"), required=True)
    for name in ("v2_train", "v10_train", "v2_dev", "drafts", "base_adapter",
                 "repair_adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--split", type=Path)
    ap.add_argument("--inspected-predictions", type=Path)
    ap.add_argument("--baseline-predictions", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if args.start < 0 or args.limit < 1:
        ap.error("invalid evaluation range")
    if not (args.repair_adapter / "adapter_config.json").is_file():
        ap.error("trained repair adapter missing")
    train_protocol = args.repair_adapter.parent / "protocol.json"
    if not train_protocol.is_file():
        ap.error("repair training protocol missing")
    tp = json.loads(train_protocol.read_text(encoding="utf-8"))
    if tp.get("role") != "v41_real_draft_local_repair_qwen14":
        ap.error("wrong repair adapter protocol")
    if (tp["sha256"].get(str(checkpoint_file(args.base_adapter, "adapter_model"))) !=
            sha256(checkpoint_file(args.base_adapter, "adapter_model"))):
        ap.error("repair training used another baseline adapter")
    if args.mode == "held":
        dp = json.loads((args.drafts.parent / "protocol.json").read_text(encoding="utf-8"))
        if tp["sha256"].get(str(args.drafts)) != sha256(args.drafts):
            ap.error("held drafts differ from training protocol")
        all_rows = cohort(args.v2_train, args.v10_train, args.v2_dev, dp["cohort_size"])
        saved = read_drafts(args.drafts)
        if [r["id"] for r in saved] != [r["id"] for r in all_rows[:len(saved)]]:
            ap.error("held draft article IDs changed")
        pairs = [(row, draft) for row, draft in zip(all_rows, saved)
                 if split_id(row["id"]) == "held"]
        files = [args.v2_train, args.v10_train, args.v2_dev, args.drafts]
    else:
        if not all((args.split, args.inspected_predictions, args.baseline_predictions)):
            ap.error("frozen mode requires split, inspected and baseline predictions")
        all_rows = select_frozen_rows(args.v2_dev, args.split,
                                      args.inspected_predictions)
        with args.baseline_predictions.open(encoding="utf-8") as stream:
            saved = [json.loads(line) for line in stream if line.strip()]
        if (len(saved) != len(all_rows) or
                [r["id"] for r in saved] != [r["id"] for r in all_rows] or
                any(r["source"] != s["source"] for r, s in zip(all_rows, saved))):
            ap.error("frozen baseline IDs changed")
        bp_file = args.baseline_predictions.parent / "protocol.json"
        bp = json.loads(bp_file.read_text(encoding="utf-8"))
        if (bp.get("adapter_weights_sha256") !=
                sha256(checkpoint_file(args.base_adapter, "adapter_model")) or
                bp.get("generator_protocol_sha256") !=
                sha256(args.base_adapter.parent / "protocol.json")):
            ap.error("frozen baseline uses a different Qwen adapter")
        pairs = list(zip(all_rows, saved))
        files = [args.v2_dev, args.split, args.inspected_predictions,
                 args.baseline_predictions, bp_file]
    pairs = pairs[args.start:args.start + args.limit]
    if len(pairs) != args.limit:
        ap.error(f"only {len(pairs)} rows in requested range")
    files += [train_protocol, checkpoint_file(args.repair_adapter, "adapter_model"),
              Path(__file__), Path(__file__).with_name("repair_v41.py")]
    protocol = {"role": f"v41_{args.mode}_paired_repair", "start": args.start,
                "limit": args.limit, "ids": [r["id"] for r, _ in pairs],
                "sha256": {str(path): sha256(path) for path in files}}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol changed")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"V41 verified {len(pairs)} {args.mode} paired articles", flush=True)
    if args.prepare_only:
        return
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-14B", quantization_config=quant, device_map={"": 0},
        attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, args.repair_adapter).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    for i, (row, saved) in enumerate(pairs):
        target = completed / f"{i:04d}.json"
        if target.is_file():
            continue
        loc = saved.get("location") if args.mode == "held" else saved.get("selected_candidate")
        draft = saved.get("draft") if args.mode == "held" else saved["predicted"]["replacement"]
        baseline_full = (reconstruct_at(row, loc["sentence_index"], draft)
                         if loc and draft else row["source"])
        if args.mode == "frozen" and baseline_full != saved["predicted"]["full"]:
            ap.error(f"baseline reconstruction disagrees on {row['id']}")
        if loc and draft:
            old = row["source_sentences"][loc["sentence_index"]]
            evidence = row["evidence_items"][loc["evidence_id"]]
            revised, status, raw = generate(
                model, tok, old, draft, evidence, loc["evidence_id"],
                tp["max_input_tokens"], tp["max_target_tokens"], torch)
            repaired_full = reconstruct_at(row, loc["sentence_index"], revised)
        else:
            revised, status, raw = draft, "no_baseline_location", ""
            repaired_full = baseline_full
        result = {"id": row["id"], "location": loc, "draft": draft,
                  "revised": revised, "status": status, "raw": raw,
                  "baseline_full": baseline_full, "repaired_full": repaired_full,
                  "baseline_exact": baseline_full == row["gold"],
                  "repaired_exact": repaired_full == row["gold"],
                  "baseline_edit_f1": edit_content_f1(row["source"], baseline_full, row["gold"]),
                  "repaired_edit_f1": edit_content_f1(row["source"], repaired_full, row["gold"])}
        temp = target.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temp.replace(target)
        print(f"V41 {args.mode.upper()} {i+1}/{len(pairs)} status={status} "
              f"baseline={result['baseline_exact']} repaired={result['repaired_exact']}", flush=True)
    results = [json.loads((completed / f"{i:04d}.json").read_text(encoding="utf-8"))
               for i in range(len(pairs))]
    if [r["id"] for r in results] != [r["id"] for r, _ in pairs]:
        ap.error("resumed results have wrong article IDs")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    with (args.output / "manual_review.jsonl").open("w", encoding="utf-8") as stream:
        for (row, _), result in zip(pairs, results):
            if result["baseline_full"] == result["repaired_full"]:
                continue
            loc = result["location"]
            review = {"id": row["id"], "old_sentence": row["source_sentences"][loc["sentence_index"]],
                      "evidence": row["evidence_items"][loc["evidence_id"]],
                      "draft": result["draft"], "revised": result["revised"],
                      "silver_target": row["replacement"],
                      "baseline_exact": result["baseline_exact"],
                      "repaired_exact": result["repaired_exact"],
                      "human_support": "", "human_note": ""}
            stream.write(json.dumps(review, ensure_ascii=False) + "\n")
    summary = summarize(results, protocol["role"])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
