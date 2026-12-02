"""Evaluate a saved V42 checkpoint on official train shard 9 (development).

The sample is selected by input hash before inference. Gold targets are used
only after every selected prediction has been written. This is a development
diagnostic, never a gold_test or published benchmark result.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from fruit_data import normalize_fruit
from span_editor.common import sha256
from span_editor.full_edit_v42 import (copy_program, evidence_items, messages,
                                      read_tfrecord, source_sentences,
                                      validate_program)
from span_editor.score_gold_v42 import extract_additions
from span_editor.train_sentence_v36 import complete_checkpoint


DEV_NAME = "article_pairs.update.diff.all.text.reference.tfrecords-00009-of-00010"


def sample_dev(rows, limit, seed):
    selected = []
    for row in rows:
        try:
            source_sentences(row["inputs"])
            if not evidence_items(row["inputs"]):
                continue
            source, target = normalize_fruit(row["inputs"], row["targets"])
        except ValueError:
            continue
        key = hashlib.sha256(f"v42-dev-{seed}:".encode() + row["inputs"].encode()).hexdigest()
        selected.append((key, {"inputs": row["inputs"], "source": source,
                               "target": target}))
    selected.sort(key=lambda pair: pair[0])
    if len(selected) < limit:
        raise ValueError(f"only {len(selected)} valid dev rows, requested {limit}")
    return [row for _, row in selected[:limit]]


def metric(rows, field):
    import numpy as np
    from rouge_score import rouge_scorer, scoring

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"])
    aggregator = scoring.BootstrapAggregator()
    exact = changed = 0
    for row in rows:
        source, target, prediction = row["source"], row["target"], row[field]
        exact += prediction == target
        changed += prediction != source
        additions = extract_additions(source, target)
        predicted = extract_additions(source, prediction)
        scores = (scorer.score(target=additions, prediction=predicted)
                  if additions or predicted else
                  {key: scoring.Score(1, 1, 1) for key in
                   ("rouge1", "rouge2", "rougeLsum")})
        aggregator.add_scores(scores)
    np.random.seed(42)
    return {"n": len(rows), "full_exact": exact, "changed": changed,
            "update_rouge": {key: value.mid.fmeasure * 100
                             for key, value in aggregator.aggregate().items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-shard", type=Path, required=True)
    ap.add_argument("--training-output", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-input-tokens", type=int)
    ap.add_argument("--baseline-output", type=Path)
    args = ap.parse_args()
    if args.dev_shard.name != DEV_NAME or args.dev_shard.parent.name != "train":
        ap.error("requires official train shard 00009, reserved as development")
    if not 1 <= args.n <= 500:
        ap.error("n must be between 1 and 500")
    protocol_file = args.training_output / "protocol.json"
    if not protocol_file.is_file():
        ap.error("V42 training protocol missing")
    train_protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if train_protocol.get("role") != "v42_official_fruit_full_edit_train_only":
        ap.error("wrong training protocol")
    max_input_tokens = args.max_input_tokens or train_protocol["max_input_tokens"]
    if not train_protocol["max_input_tokens"] <= max_input_tokens <= 4096:
        ap.error("probe input limit must be between training limit and 4096")
    all_checkpoints, latest = complete_checkpoint(args.training_output / "trainer_state")
    if latest is None:
        ap.error("no complete checkpoint yet; wait for a save step")
    if args.checkpoint:
        checkpoint = args.checkpoint
        if checkpoint.resolve() not in {path.resolve() for path in all_checkpoints}:
            ap.error("requested checkpoint is outside this training output")
        if (checkpoint / "checkpoint-is-incomplete.txt").exists() or not all(
                (checkpoint / name).is_file() for name in
                ("adapter_config.json", "trainer_state.json", "optimizer.pt",
                 "scheduler.pt")):
            ap.error("requested checkpoint is incomplete")
    else:
        checkpoint = latest
    weights = next((checkpoint / name for name in
                    ("adapter_model.safetensors", "adapter_model.bin")
                    if (checkpoint / name).is_file()), None)
    if weights is None:
        ap.error("checkpoint weights missing")
    rows = sample_dev(read_tfrecord(args.dev_shard), args.n, args.seed)
    input_hash = hashlib.sha256("\n".join(row["inputs"] for row in rows).encode()).hexdigest()
    protocol = {"role": "v42_official_train_shard9_checkpoint_probe",
                "dev_sha256": sha256(args.dev_shard),
                "training_protocol_sha256": sha256(protocol_file),
                "checkpoint": str(checkpoint),
                "checkpoint_weights_sha256": sha256(weights),
                "sample_inputs_sha256": input_hash,
                "n": args.n, "seed": args.seed,
                "max_input_tokens": max_input_tokens}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output belongs to another checkpoint or sample")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    done = args.output / "completed_rows"
    done.mkdir(exist_ok=True)
    pending = [i for i in range(args.n) if not (done / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        name = train_protocol["model"]
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported()
                                    else torch.float16))
        base = AutoModelForCausalLM.from_pretrained(
            name, quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, checkpoint).eval()
        for i in pending:
            row = rows[i]
            prompt = tok.apply_chat_template(
                messages(row["inputs"]), tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            ids = tok(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_input_tokens:
                program, full, status = copy_program(row["inputs"]), row["source"], "input_too_long"
            else:
                batch = tok(prompt, add_special_tokens=False, return_tensors="pt")
                batch = {key: value.to(model.device) for key, value in batch.items()}
                with torch.inference_mode():
                    output = model.generate(
                        **batch, do_sample=False,
                        max_new_tokens=train_protocol["max_target_tokens"],
                        pad_token_id=tok.pad_token_id)
                generated = output[0, len(ids):]
                program = tok.decode(generated, skip_special_tokens=True).strip()
                if (len(generated) >= train_protocol["max_target_tokens"] and
                        generated[-1].item() != tok.eos_token_id):
                    full, status = None, "output_truncated"
                else:
                    full, status = validate_program(row["inputs"], program)
                if full is None:
                    full = row["source"]
            item = {"index": i, "prediction": full, "program": program,
                    "status": status, "input_tokens": len(ids)}
            target = done / f"{i:04d}.json"
            temp = target.with_suffix(".json.tmp")
            temp.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
            temp.replace(target)
            print(f"V42 DEV {i+1}/{args.n} status={status}", flush=True)
    predictions = [json.loads((done / f"{i:04d}.json").read_text(encoding="utf-8"))
                   for i in range(args.n)]
    if [item["index"] for item in predictions] != list(range(args.n)):
        ap.error("resumed row index mismatch")
    report_rows = [{**row, "prediction": item["prediction"]}
                   for row, item in zip(rows, predictions)]
    model_result = metric(report_rows, "prediction")
    copy_result = metric([{**row, "prediction": row["source"]}
                          for row in rows], "prediction")
    statuses = dict(Counter(item["status"] for item in predictions))
    step = int(checkpoint.name.rsplit("-", 1)[-1])
    summary = {"role": "v42_official_train_shard9_checkpoint_probe",
               "checkpoint_step": step, "n": args.n,
               "max_input_tokens": max_input_tokens,
               "model": model_result, "copy_source": copy_result,
               "statuses": statuses,
               "input_lengths": {
                   "over_training_limit": sum(
                       item["input_tokens"] > train_protocol["max_input_tokens"]
                       for item in predictions),
                   "over_probe_limit": sum(item["input_tokens"] > max_input_tokens
                                           for item in predictions),
                   "maximum": max(item["input_tokens"] for item in predictions)},
               "warning": "Development silver data only. Do not compare these scores to the 914-row public gold benchmark."}
    if args.baseline_output:
        baseline_protocol = json.loads((args.baseline_output / "protocol.json").read_text(
            encoding="utf-8"))
        if any(baseline_protocol.get(key) != protocol[key] for key in
               ("sample_inputs_sha256", "checkpoint_weights_sha256", "n", "seed")):
            ap.error("baseline used a different sample or checkpoint")
        baseline = [json.loads((args.baseline_output / "completed_rows" /
                                f"{i:04d}.json").read_text(encoding="utf-8"))
                    for i in range(args.n)]
        if [item["index"] for item in baseline] != list(range(args.n)):
            ap.error("baseline row index mismatch")
        baseline_rows = [{**row, "prediction": item["prediction"]}
                         for row, item in zip(rows, baseline)]
        summary["paired_baseline"] = {
            "max_input_tokens": baseline_protocol.get("max_input_tokens",
                                                      train_protocol["max_input_tokens"]),
            "model": metric(baseline_rows, "prediction"),
            "exact_gains": sum(new["prediction"] == row["target"] and
                               old["prediction"] != row["target"]
                               for row, old, new in zip(rows, baseline, predictions)),
            "exact_losses": sum(old["prediction"] == row["target"] and
                                new["prediction"] != row["target"]
                                for row, old, new in zip(rows, baseline, predictions)),
            "outputs_changed": sum(old["prediction"] != new["prediction"]
                                   for old, new in zip(baseline, predictions)),
            "previously_long_now_valid": sum(old["status"] == "input_too_long"
                                              and new["status"] == "valid"
                                              for old, new in zip(baseline, predictions)),
        }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row, item in zip(rows, predictions):
            stream.write(json.dumps({"inputs": row["inputs"], "source": row["source"],
                                     "target": row["target"], **item},
                                    ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
