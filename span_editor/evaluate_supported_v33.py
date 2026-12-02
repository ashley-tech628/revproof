"""Paired V33/V21 generation at identical saved locations on frozen articles."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction
from span_editor.evaluate_focused_v17 import generate
from span_editor.evaluate_generator_v26 import checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.evaluate_v31_new_locations import read_jsonl
from span_editor.validate_locator_v25 import select_frozen_rows


def run_row(row, baseline, v31, model, tokenizer, protocol, torch):
    source = inference_view(row)
    output = {"id": row["id"], "source": row["source"], "gold": row["gold"],
              "baseline_oracle_exact": baseline["oracle"]["full"] == row["gold"],
              "baseline_predicted_exact": baseline["predicted"]["full"] == row["gold"]}
    for name, location in (("oracle", baseline["oracle_input"]),
                           ("predicted", baseline["selected_candidate"])):
        answer, status = (generate(model, tokenizer, source, location,
                                   protocol["max_input_tokens"],
                                   protocol["max_target_tokens"], torch)
                          if location else (None, "no_location"))
        phrase = answer.get("phrase") if answer else None
        prediction = make_prediction(
            row, location["sentence_index"] if phrase else None,
            location["start"] if phrase else None,
            location["end"] if phrase else None, phrase, 80)
        output[name] = {"location": location, "answer": answer,
                        "status": status, "prediction": prediction}
    if v31 is not None:
        output["v31_union_exact"] = v31["union_exact"]
        output["v31_plus_v33_top1_union_exact"] = (
            v31["union_exact"] or output["predicted"]["prediction"]["full"] == row["gold"])
    return output


def summarize(saved, target):
    result = {"role": "v33_frozen_paired_generator_pilot",
              "n": len(saved), "target_n": target,
              "baseline_oracle_exact": sum(x["baseline_oracle_exact"] for x in saved),
              "v33_oracle_exact": sum(x["oracle"]["prediction"]["scores"]["full_exact"]
                                      for x in saved),
              "baseline_predicted_exact": sum(x["baseline_predicted_exact"] for x in saved),
              "v33_predicted_exact": sum(x["predicted"]["prediction"]["scores"]["full_exact"]
                                         for x in saved),
              "oracle_paired_gains": sum(x["oracle"]["prediction"]["scores"]["full_exact"]
                                         and not x["baseline_oracle_exact"] for x in saved),
              "oracle_paired_losses": sum(x["baseline_oracle_exact"] and not
                                          x["oracle"]["prediction"]["scores"]["full_exact"]
                                          for x in saved),
              "predicted_paired_gains": sum(x["predicted"]["prediction"]["scores"]["full_exact"]
                                            and not x["baseline_predicted_exact"] for x in saved),
              "predicted_paired_losses": sum(x["baseline_predicted_exact"] and not
                                             x["predicted"]["prediction"]["scores"]["full_exact"]
                                             for x in saved),
              "statuses": {name: dict(Counter(x[name]["status"] for x in saved))
                           for name in ("oracle", "predicted")},
              "warning": "Oracle uses silver gold location. Frozen development exact match does not prove factual support."}
    comparable = [x for x in saved if "v31_union_exact" in x]
    if comparable:
        result["v31_comparable_n"] = len(comparable)
        result["v31_union_exact"] = sum(x["v31_union_exact"] for x in comparable)
        result["v31_plus_v33_top1_union_exact"] = sum(
            x["v31_plus_v33_top1_union_exact"] for x in comparable)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions",
                 "baseline_predictions", "v31_predictions", "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=30)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.max_rows <= 300:
        ap.error("max rows must be 1..300")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    baseline = read_jsonl(args.baseline_predictions)
    v31 = read_jsonl(args.v31_predictions)
    if len(baseline) != 300 or len(v31) != 100:
        ap.error("expected complete V26 and V31 saved predictions")
    if any(r["id"] != x["id"] or r["source"] != x["source"] or
           r["gold"] != x["gold"] for r, x in zip(frozen, baseline)):
        ap.error("V26 baseline differs from frozen development")
    if any(r["id"] != x["id"] or r["gold"] != x["gold"]
           for r, x in zip(frozen[:100], v31)):
        ap.error("V31 does not match the first 100 frozen articles")
    model_protocol_path = args.adapter.parent / "protocol.json"
    if not (args.adapter / "adapter_config.json").is_file() or not model_protocol_path.is_file():
        ap.error("V33 trained adapter and protocol are missing")
    model_protocol = json.loads(model_protocol_path.read_text(encoding="utf-8"))
    if (model_protocol.get("role") != "v33_supported_qwen14_continuation" or
            model_protocol.get("model") != "Qwen/Qwen3-14B" or
            model_protocol.get("v2_dev_sha256") != sha256(args.data)):
        ap.error("adapter protocol differs from V33 paired data")
    base_meta_path = args.baseline_predictions.parent / "protocol.json"
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    if (model_protocol.get("base_adapter_sha256") !=
            base_meta.get("adapter_weights_sha256") or
            model_protocol.get("base_protocol_sha256") !=
            base_meta.get("generator_protocol_sha256")):
        ap.error("V33 was not continued from the V26 baseline adapter")
    protocol = {"role": "v33_frozen_paired_generator_pilot",
                "ids": [r["id"] for r in frozen],
                "baseline_predictions_sha256": sha256(args.baseline_predictions),
                "v31_predictions_sha256": sha256(args.v31_predictions),
                "adapter_sha256": sha256(checkpoint_file(args.adapter, "adapter_model")),
                "model_protocol_sha256": sha256(model_protocol_path),
                "code_sha256": sha256(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol changed; choose a new directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("V33 verified 300 frozen rows and paired V21/V33 adapter lineage", flush=True)
    if args.prepare_only:
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.max_rows)
               if not (row_dir / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-14B", quantization_config=quant,
            device_map={"": 0}, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            item = run_row(frozen[i], baseline[i], v31[i] if i < 100 else None,
                           model, tokenizer, model_protocol, torch)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V33 EVAL {i+1}/{args.max_rows} "
                  f"oracle={item['oracle']['prediction']['scores']['full_exact']} "
                  f"predicted={item['predicted']['prediction']['scores']['full_exact']}",
                  flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.max_rows)]
    if [x["id"] for x in saved] != [x["id"] for x in frozen[:args.max_rows]]:
        ap.error("completed rows do not match frozen ID order")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in saved:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    result = summarize(saved, args.max_rows)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
