"""Inspect raw trained T5Gemma generations before changing the V29 protocol."""

import argparse
import json
from pathlib import Path

from span_editor.evaluate_t5gemma_v29 import locations, read_jsonl
from span_editor.evaluate_v2 import inference_view
from span_editor.fusion_v27 import candidate, parse_t5, t5_prompt
from span_editor.train_t5gemma_v29 import training_example
from span_editor.v2_data import load
from span_editor.validate_locator_v25 import select_frozen_rows


def inspect_prompt(model, tokenizer, prompt, old, loc, torch, target=None):
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    inputs = {k: v.to(model.device) for k, v in encoded.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, num_beams=2, num_return_sequences=2,
                                max_new_tokens=96, do_sample=False)
    decoded = []
    for sequence in output:
        raw = tokenizer.decode(sequence, skip_special_tokens=True)
        phrase = parse_t5(raw, old, loc["start"], loc["end"])
        decoded.append({"raw": raw[:250],
                        "raw_with_special_tokens": tokenizer.decode(sequence, skip_special_tokens=False)[:250],
                        "token_ids_first_24": sequence[:24].tolist(),
                        "parsed_phrase": phrase,
                        "same_as_old_span": raw.strip() == old[loc["start"]:loc["end"]],
                        "matches_training_target": raw.strip() == target if target is not None else None})
    return {"input_tokens": len(encoded["input_ids"][0]), "generations": decoded}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "v28_predictions", "v2_train", "adapter"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--rows", type=int, default=3)
    args = ap.parse_args()
    if not 1 <= args.rows <= 10:
        ap.error("rows must be 1..10")
    rows = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    qwen = read_jsonl(args.qwen_predictions)
    v28 = read_jsonl(args.v28_predictions)
    if len(qwen) != 300 or len(v28) != 100 or any(
            rows[i]["id"] != qwen[i]["id"] or rows[i]["id"] != v28[i]["id"]
            for i in range(args.rows)):
        ap.error("frozen predictions do not match development rows")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    if not torch.cuda.is_available():
        ap.error("CUDA required")
    protocol = json.loads((args.adapter.parent / "protocol.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        protocol["model"], dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        low_cpu_mem_usage=True, device_map={"": 0}).eval()
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    print(json.dumps({"tokenizer_pad": tokenizer.pad_token_id,
                      "tokenizer_eos": tokenizer.eos_token_id,
                      "model_decoder_start": model.config.decoder_start_token_id,
                      "model_eos": model.config.eos_token_id,
                      "generation_eos": model.generation_config.eos_token_id},
                     ensure_ascii=False), flush=True)
    inspected = 0
    for edit in load(args.v2_train, "train"):
        sample, status = training_example(edit)
        if status != "usable":
            continue
        prompt, target = sample
        loc = {"sentence_index": edit["edit_index"],
               "start": edit["span_start"], "end": edit["span_end"]}
        old = edit["source_sentences"][loc["sentence_index"]]
        print(json.dumps({"type": "training_example", "id": edit["id"],
                          "old_span": old[loc["start"]:loc["end"]],
                          "target": target,
                          "result": inspect_prompt(model, tokenizer, prompt, old,
                                                   loc, torch, target)},
                         ensure_ascii=False), flush=True)
        inspected += 1
        if inspected == 2:
            break
    for i in range(args.rows):
        row = inference_view(rows[i])
        locs = locations(qwen[i], v28[i])
        if not locs:
            print(json.dumps({"type": "frozen", "id": row["id"],
                              "status": "no_location"}), flush=True)
            continue
        loc = locs[0]
        old = row["source_sentences"][loc["sentence_index"]]
        result = inspect_prompt(model, tokenizer, t5_prompt(row, loc),
                                old, loc, torch)
        for generation in result["generations"]:
            phrase = generation["parsed_phrase"]
            output = candidate(row, loc, phrase, "t5gemma") if phrase else None
            generation["splice_valid"] = output is not None
            generation["silver_exact"] = bool(output and output["full"] == rows[i]["gold"])
        print(json.dumps({"type": "frozen", "id": row["id"],
                          "location": loc,
                          "old_span": old[loc["start"]:loc["end"]],
                          "result": result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
