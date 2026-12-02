"""Resumably collect real V21 Qwen drafts on article-disjoint training rows."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction
from span_editor.evaluate_focused_v17 import generate
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.locator_v16 import positive_reference
from span_editor.train_locator_v16 import select_training
from span_editor.v2_data import load


def cohort(v2_train, v10_train, v2_dev, limit):
    previous = select_training(v2_train, v10_train, 2000, 3000)
    excluded = {row["id"] for row in previous}
    dev = {row["id"] for row in load(v2_dev, "dev")}
    if excluded & dev:
        raise ValueError("V21 training articles overlap development")
    available = [row for row in load(v2_train, "train")
                 if row["id"] not in excluded and row["id"] not in dev
                 and any(positive_reference(row, i) for i in row["reference_ids"])]
    available.sort(key=lambda row: hashlib.sha256(
        f"v41:{row['id']}".encode()).digest())
    if len(available) < limit:
        raise ValueError(f"only {len(available)} disjoint, cited training rows")
    return available[:limit]


def collect_one(row, model, tokenizer, gp, torch):
    # Silver location and citation are allowed in *training only*.  Generation
    # receives only source/evidence.  Silver replacement is inspected after it.
    source = inference_view(row)
    refs = [i for i in row["reference_ids"] if positive_reference(row, i)]
    if not refs:
        return {"id": row["id"], "status": "no_positive_reference"}
    loc = {"sentence_index": row["edit_index"], "start": row["span_start"],
           "end": row["span_end"], "evidence_id": refs[0]}
    answer, status = generate(model, tokenizer, source, loc,
                              gp["max_input_tokens"], gp["max_target_tokens"], torch)
    if not answer or not answer.get("phrase"):
        return {"id": row["id"], "status": status, "location": loc}
    prediction = make_prediction(row, loc["sentence_index"], loc["start"],
                                 loc["end"], answer["phrase"], 80)
    return {"id": row["id"], "status": status, "location": loc,
            "draft": prediction["replacement"],
            "draft_full_exact": prediction["full"] == row["gold"],
            "generator_raw": answer["raw"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v10_train", "v2_dev", "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--cohort-size", type=int, default=5500)
    ap.add_argument("--stop-after", type=int, default=3000)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.cohort_size:
        ap.error("invalid collection budget")
    gp = checked_adapter(args.adapter, args.v2_dev)
    rows = cohort(args.v2_train, args.v10_train, args.v2_dev, args.cohort_size)
    files = [args.v2_train, args.v10_train, args.v2_dev,
             args.adapter.parent / "protocol.json",
             checkpoint_file(args.adapter, "adapter_model"), Path(__file__)]
    protocol = {"role": "v41_real_drafts_train_only", "cohort_size": len(rows),
                "ids": [row["id"] for row in rows],
                "sha256": {str(path): sha256(path) for path in files},
                "location": "silver training citation/span; never used at evaluation"}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("existing output has a different protocol")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"V41 verified {len(rows)} article-disjoint training rows", flush=True)
    if args.prepare_only:
        return
    done_dir = args.output / "completed_rows"
    done_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.stop_after)
               if not (done_dir / f"{i:05d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        tok = AutoTokenizer.from_pretrained(gp["model"])
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(
            gp["model"], quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            result = collect_one(rows[i], model, tok, gp, torch)
            tmp = done_dir / f"{i:05d}.json.tmp"
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(done_dir / f"{i:05d}.json")
            print(f"V41 DRAFT {i+1}/{args.stop_after} {result['status']} "
                  f"exact={result.get('draft_full_exact')}", flush=True)
    collected = [json.loads((done_dir / f"{i:05d}.json").read_text(encoding="utf-8"))
                 for i in range(args.stop_after)]
    if [r["id"] for r in collected] != [r["id"] for r in rows[:args.stop_after]]:
        ap.error("resumed rows disagree with cohort")
    with (args.output / "drafts.jsonl").open("w", encoding="utf-8") as stream:
        for row in collected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"n": len(collected), "valid": sum("draft" in r for r in collected),
               "draft_exact": sum(r.get("draft_full_exact", False) for r in collected),
               "statuses": dict(Counter(r["status"] for r in collected))}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
