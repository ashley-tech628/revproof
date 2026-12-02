"""Frozen-30 headroom probe: Qwen3-14B edits at distinct predicted locations."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction
from span_editor.evaluate_focused_v17 import generate
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.multiloc_v28 import select_diverse
from span_editor.probe_candidates_v24 import inspect
from span_editor.validate_locator_v25 import (locator_protocol,
                                               select_frozen_rows, v2_candidates)


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def proposal_pool(row, models, toks, lengths, torch):
    source = inference_view(row)
    _, v2 = v2_candidates(models["selector"], toks["selector"],
                              models["v2"], toks["v2"], source, torch,
                              lengths["selector"], lengths["v2"])
    return [{"origin": "v2", **{k: c[k] for k in
             ("sentence_index", "start", "end", "evidence_id")}}
            for c in v2 if c["end"] - c["start"] <= 80]


def run_row(row, old, models, toks, lengths, generator, gen_tok,
            generator_protocol, torch, new_limit):
    pool = proposal_pool(row, models, toks, lengths, torch)
    baseline = old["selected_candidate"]
    keys = ("sentence_index", "start", "end", "evidence_id")
    if baseline and baseline["origin"] == "v2" and not any(
            all(c[k] == baseline[k] for k in keys) for c in pool):
        raise ValueError(f"saved Qwen candidate missing from reconstructed pool: {row['id']}")
    chosen = select_diverse(pool, baseline, new_limit)
    source = inference_view(row)
    generated = []
    for c in chosen:
        answer, status = generate(generator, gen_tok, source, c,
                                  generator_protocol["max_input_tokens"],
                                  generator_protocol["max_target_tokens"], torch)
        pred = (make_prediction(row, c["sentence_index"], c["start"],
                                c["end"], answer["phrase"], 80)
                if answer and answer.get("phrase") else None)
        generated.append({"candidate": c, "answer": answer,
                          "status": status, "prediction": pred})
    qwen_full = old["predicted"]["full"]
    outputs = [qwen_full] + [g["prediction"]["full"] for g in generated
                             if g["prediction"]]
    return {"id": row["id"], "source": row["source"], "gold": row["gold"],
            "qwen_full": qwen_full, "new_trials": generated,
            "candidate_pool": pool, "coverage": inspect(row, pool),
            "union_exact": row["gold"] in outputs,
            "new_exact": any(g["prediction"] and
                             g["prediction"]["full"] == row["gold"]
                             for g in generated)}


def summary(saved, target):
    return {"role": "v28_frozen_multilocation_qwen_headroom",
            "n": len(saved), "target_n": target,
            "qwen_exact": sum(x["qwen_full"] == x["gold"] for x in saved),
            "union_exact": sum(x["union_exact"] for x in saved),
            "new_exact_beyond_qwen": sum(x["new_exact"] and
                                          x["qwen_full"] != x["gold"] for x in saved),
            "new_trials": sum(len(x["new_trials"]) for x in saved),
            "new_valid": sum(t["prediction"] is not None for x in saved
                             for t in x["new_trials"]),
            "statuses": dict(Counter(t["status"] for x in saved
                                     for t in x["new_trials"])),
            "pool_silver_reachable": sum(x["coverage"]["joint_reachable"]
                                         for x in saved),
            "warning": "Union uses gold only after inference. This is a candidate upper bound on frozen development silver, not achieved accuracy or factual support."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "selector", "v2_locator", "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--stop-after", type=int, default=30)
    ap.add_argument("--new-candidates", type=int, default=3)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.max_rows <= 300 or not 1 <= args.new_candidates <= 7:
        ap.error("invalid row or candidate budget")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    qwen = load_jsonl(args.qwen_predictions)
    if (len(qwen) != 300 or [r["id"] for r in frozen] != [x["id"] for x in qwen] or
            any(r["source"] != x["source"] for r, x in zip(frozen, qwen))):
        ap.error("saved Qwen predictions are not paired with frozen 300 rows")
    gp = checked_adapter(args.adapter, args.data)
    baseline_protocol_file = args.qwen_predictions.parent / "protocol.json"
    if not baseline_protocol_file.is_file():
        ap.error("V26 baseline protocol missing")
    bp = json.loads(baseline_protocol_file.read_text(encoding="utf-8"))
    dirs = {"selector": args.selector, "v2": args.v2_locator}
    roles = {"selector": "reference_supervised_sentence_evidence_selector",
             "v2": "evidence_item_span_locator_v2"}
    protocols = {name: locator_protocol(path, roles[name], sha256(args.data))
                 for name, path in dirs.items()}
    weights = {name: sha256(checkpoint_file(path, "model"))
               for name, path in dirs.items()}
    if (bp.get("ids") != [r["id"] for r in frozen] or
            bp.get("adapter_weights_sha256") != sha256(checkpoint_file(args.adapter, "adapter_model")) or
            bp.get("generator_protocol_sha256") != sha256(args.adapter.parent / "protocol.json") or
            any(bp.get("locator_weights_sha256", {}).get(n) != weights[n]
                for n in dirs) or
            any(bp.get("locator_protocol_sha256", {}).get(n) !=
                sha256(p.parent / "protocol.json") for n, p in dirs.items())):
        ap.error("models differ from the saved V26 baseline; comparison would be invalid")
    rows = frozen[:args.max_rows]
    protocol = {"role": "v28_frozen_multilocation_qwen_headroom",
                "ids": [r["id"] for r in rows],
                "qwen_predictions_sha256": sha256(args.qwen_predictions),
                "v26_protocol_sha256": sha256(baseline_protocol_file),
                "new_candidates": args.new_candidates,
                "selection": "V2-only pool: alternate sentence, same-sentence span, then ranked remainder"}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol differs; choose another directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(f"V28 verified {len(rows)} paired articles and exact V26 checkpoints", flush=True)
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.stop_after)
               if not (row_dir / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM, AutoModelForQuestionAnswering,
                                  AutoModelForSequenceClassification, AutoTokenizer,
                                  BitsAndBytesConfig)
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        toks, models = {}, {}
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
            gp["model"], quantization_config=quant,
            device_map={"": 0}, attn_implementation="sdpa")
        generator = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            result = run_row(rows[i], qwen[i], models, toks, lengths,
                             generator, gen_tok, gp, torch, args.new_candidates)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V28 MULTILOC {i+1}/{args.stop_after} "
                  f"new={len(result['new_trials'])} "
                  f"qwen={result['qwen_full']==result['gold']} "
                  f"union={result['union_exact']}", flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.stop_after)]
    if [x["id"] for x in saved] != [r["id"] for r in rows[:args.stop_after]]:
        ap.error("resume IDs differ from frozen split")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for x in saved:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    report = summary(saved, args.max_rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
