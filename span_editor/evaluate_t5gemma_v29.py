"""Measure trained T5Gemma candidate gains on saved V26/V28 frozen outputs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_v2 import inference_view
from span_editor.fusion_v27 import candidate, parse_t5, selected_location, t5_prompt
from span_editor.validate_locator_v25 import select_frozen_rows


KEYS = ("sentence_index", "start", "end", "evidence_id")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def locations(qwen, v28):
    proposals = [selected_location(qwen)] + [t["candidate"] for t in v28["new_trials"]]
    out, seen = [], set()
    for item in proposals:
        if item is None:
            continue
        key = tuple(item[k] for k in KEYS)
        if key not in seen:
            seen.add(key)
            out.append({k: item[k] for k in KEYS})
    return out


def qwen_outputs(qwen, v28):
    return [qwen["predicted"]["full"]] + [
        t["prediction"]["full"] for t in v28["new_trials"] if t["prediction"]]


def generate(model, tokenizer, source, loc, torch, max_input, max_target):
    prompt = t5_prompt(source, loc)
    ids = tokenizer(prompt, return_tensors="pt", truncation=False)
    if ids["input_ids"].shape[-1] > max_input:
        return [], "input_too_long"
    ids = {k: v.to(model.device) for k, v in ids.items()}
    with torch.inference_mode():
        output = model.generate(**ids, max_new_tokens=max_target,
                                num_beams=2, num_return_sequences=2,
                                do_sample=False)
    old = source["source_sentences"][loc["sentence_index"]]
    phrases = []
    for seq in output:
        phrase = parse_t5(tokenizer.decode(seq, skip_special_tokens=True),
                          old, loc["start"], loc["end"])
        if phrase and "<edit>" not in phrase and "</edit>" not in phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases, "valid" if phrases else "empty_or_invalid"


def run_row(row, qwen, v28, model, tokenizer, torch, max_input, max_target):
    source = inference_view(row)
    trials = []
    for loc in locations(qwen, v28):
        phrases, status = generate(model, tokenizer, source, loc, torch,
                                   max_input, max_target)
        for phrase in phrases:
            edit = candidate(source, loc, phrase, "t5gemma_trained")
            trials.append({"location": loc, "phrase": phrase,
                           "status": "valid" if edit else "invalid_splice",
                           "full": edit["full"] if edit else None})
        if not phrases:
            trials.append({"location": loc, "phrase": None,
                           "status": status, "full": None})
    return {"id": row["id"], "source": row["source"], "gold": row["gold"],
            "qwen_full": qwen["predicted"]["full"],
            "qwen_candidates": qwen_outputs(qwen, v28),
            "t5_trials": trials}


def summary(saved, target):
    qwen_first = sum(x["qwen_full"] == x["gold"] for x in saved)
    qwen_union = sum(x["gold"] in x["qwen_candidates"] for x in saved)
    t5 = sum(any(t["full"] == x["gold"] for t in x["t5_trials"])
             for x in saved)
    combined = sum(x["gold"] in x["qwen_candidates"] or
                   any(t["full"] == x["gold"] for t in x["t5_trials"])
                   for x in saved)
    return {"role": "v29_frozen_trained_t5gemma_candidate_probe",
            "n": len(saved), "target_n": target,
            "qwen_single_exact": qwen_first,
            "v28_qwen_union_exact": qwen_union,
            "t5_candidate_exact": t5,
            "combined_union_exact": combined,
            "t5_extra_beyond_v28": combined - qwen_union,
            "t5_trials": sum(len(x["t5_trials"]) for x in saved),
            "statuses": dict(Counter(t["status"] for x in saved
                                     for t in x["t5_trials"])),
            "warning": "Posthoc silver candidate oracle; no ranker or achieved end-to-end accuracy. Factual support requires review."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "v28_predictions", "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--stop-after", type=int, default=30)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.max_rows <= 100:
        ap.error("require 1 <= stop-after <= max-rows <= 100")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    qwen = read_jsonl(args.qwen_predictions)
    v28 = read_jsonl(args.v28_predictions)
    if len(qwen) != 300 or len(v28) != 100:
        ap.error("expected saved V26 frozen300 and V28 frozen100 predictions")
    if any(r["id"] != q["id"] or r["id"] != v["id"] or
           r["source"] != q["source"] or r["source"] != v["source"] or
           r["gold"] != v["gold"] or
           v["qwen_full"] != q["predicted"]["full"] or
           v["union_exact"] != (r["gold"] in qwen_outputs(q, v))
           for r, q, v in zip(frozen[:100], qwen[:100], v28)):
        ap.error("saved V26 and V28 rows are not aligned")
    training = json.loads((args.adapter.parent / "protocol.json").read_text(encoding="utf-8"))
    training_scripts = {"v29_t5gemma_cited_replacement_pilot": "train_t5gemma_v29.py",
                        "v29b_t5gemma_eos_repair_pilot": "train_t5gemma_v29b.py"}
    script = training_scripts.get(training.get("role"))
    if (script is None or training.get("v2_dev_sha256") != sha256(args.data) or
            training.get("code_sha256") != sha256(Path(__file__).with_name(script))):
        ap.error("adapter protocol does not match frozen development file")
    if not (args.adapter / "adapter_config.json").is_file():
        ap.error("trained adapter missing")
    rows = frozen[:args.max_rows]
    protocol = {"role": "v29_frozen_trained_t5gemma_candidate_probe",
                "ids": [r["id"] for r in rows],
                "qwen_predictions_sha256": sha256(args.qwen_predictions),
                "v28_predictions_sha256": sha256(args.v28_predictions),
                "training_protocol_sha256": sha256(args.adapter.parent / "protocol.json"),
                "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors"),
                "code_sha256": sha256(Path(__file__)),
                "prompt_sha256": sha256(Path(__file__).with_name("fusion_v27.py"))}
    if protocol["prompt_sha256"] != training["prompt_sha256"]:
        ap.error("prompt changed since T5 training")
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("evaluation protocol changed; use a new output directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"V29 verified {len(rows)} frozen articles and saved Qwen candidates", flush=True)
    if args.prepare_only:
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.stop_after)
               if not (row_dir / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        tokenizer = AutoTokenizer.from_pretrained(args.adapter)
        base = AutoModelForSeq2SeqLM.from_pretrained(
            training["model"], dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            low_cpu_mem_usage=True, device_map={"": 0}).eval()
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            result = run_row(rows[i], qwen[i], v28[i], model, tokenizer, torch,
                             training["max_input_tokens"],
                             training["max_target_tokens"])
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V29 T5 {i+1}/{args.stop_after} "
                  f"candidates={len(result['t5_trials'])} "
                  f"qwen_union={result['gold'] in result['qwen_candidates']} "
                  f"t5={any(t['full'] == result['gold'] for t in result['t5_trials'])}",
                  flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.stop_after)]
    if [x["id"] for x in saved] != [r["id"] for r in rows[:args.stop_after]]:
        ap.error("resume IDs do not match frozen split")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for x in saved:
            stream.write(json.dumps(x, ensure_ascii=False) + "\n")
    report = summary(saved, args.max_rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
