"""Generate official FRUIT gold predictions from input-only JSONL.

No gold labels are opened, imported or passed to this process.  Results are
saved per row so an interrupted DataHub run can resume without rerunning.
"""

import argparse
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.full_edit_v42 import (copy_program, messages,
                                      validate_program)


def load_inputs(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != 914 or [r.get("row_index") for r in rows] != list(range(914)):
        raise ValueError("expected ordered 914-row gold input-only file")
    if any(set(r) != {"row_index", "inputs", "normalized_inputs"} for r in rows):
        raise ValueError("input file contains unexpected fields, possibly gold labels")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputonly", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-input-tokens", type=int, default=1536)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=914)
    args = ap.parse_args()
    if not 0 <= args.start < args.stop <= 914:
        ap.error("invalid [start, stop) range")
    rows = load_inputs(args.inputonly)
    train_protocol_path = args.adapter.parent / "protocol.json"
    if not (args.adapter / "adapter_config.json").is_file() or not train_protocol_path.is_file():
        ap.error("missing V42 adapter or protocol")
    train_protocol = json.loads(train_protocol_path.read_text(encoding="utf-8"))
    if train_protocol.get("role") != "v42_official_fruit_full_edit_train_only":
        ap.error("adapter has wrong training role")
    weights = next((args.adapter / name for name in
                    ("adapter_model.safetensors", "adapter_model.bin")
                    if (args.adapter / name).is_file()), None)
    if weights is None:
        ap.error("adapter weights missing")
    if (not train_protocol["max_input_tokens"] <= args.max_input_tokens <= 4096 or
            args.max_new_tokens != train_protocol["max_target_tokens"]):
        ap.error("inference input limit must be at least the training limit and at most 4096; output budget must match training")
    protocol = {"role": "v42_official_gold_full_edit_inference",
                "inputonly_sha256": sha256(args.inputonly),
                "training_protocol_sha256": sha256(train_protocol_path),
                "adapter_weights_sha256": sha256(weights),
                "model": train_protocol["model"],
                "max_input_tokens": args.max_input_tokens,
                "max_new_tokens": args.max_new_tokens,
                "warning": "Inference uses input-only data. Score only after all 914 predictions exist."}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory belongs to another protocol")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    pending = [i for i in range(args.start, args.stop)
               if not (completed / f"{i:04d}.json").is_file()]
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
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported()
                                    else torch.float16))
        base = AutoModelForCausalLM.from_pretrained(
            name, quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            row = rows[i]
            prompt = tok.apply_chat_template(
                messages(row["inputs"]), tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            ids = tok(prompt, add_special_tokens=False).input_ids
            if len(ids) > args.max_input_tokens:
                program, status = copy_program(row["inputs"]), "input_too_long"
                full = row["normalized_inputs"]
            else:
                batch = tok(prompt, add_special_tokens=False, return_tensors="pt")
                batch = {key: value.to(model.device) for key, value in batch.items()}
                with torch.inference_mode():
                    output = model.generate(
                        **batch, do_sample=False, max_new_tokens=args.max_new_tokens,
                        pad_token_id=tok.pad_token_id)
                generated = output[0, len(ids):]
                program = tok.decode(generated, skip_special_tokens=True).strip()
                if (len(generated) >= args.max_new_tokens and
                        generated[-1].item() != tok.eos_token_id):
                    full, status = None, "output_truncated"
                else:
                    full, status = validate_program(row["inputs"], program)
                if full is None:
                    full = row["normalized_inputs"]
            result = {"row_index": i, "normalized_targets": full,
                      "program": program, "status": status}
            target = completed / f"{i:04d}.json"
            temp = target.with_suffix(".json.tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(target)
            print(f"V42 GOLD {i+1}/914 status={status}", flush=True)
    if all((completed / f"{i:04d}.json").is_file() for i in range(914)):
        results = [json.loads((completed / f"{i:04d}.json").read_text(encoding="utf-8"))
                   for i in range(914)]
        if [r["row_index"] for r in results] != list(range(914)):
            ap.error("resumed row index mismatch")
        with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as out:
            for result in results:
                out.write(json.dumps({"normalized_targets": result["normalized_targets"]},
                                     ensure_ascii=False) + "\n")
        print("V42 GOLD 914/914 complete; predictions.jsonl ready for scoring", flush=True)


if __name__ == "__main__":
    main()
