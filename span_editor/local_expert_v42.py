"""Run the trained local-span and typed-table experts on official input only.

This is a separate candidate pass. It never reads gold labels or changes the
full-edit expert's output. A later fusion pass decides whether to use it.
"""

import argparse
import json
from pathlib import Path

from fruit_local import collapse
from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import candidate_pool, generate
from span_editor.evaluate_gold_v42 import load_inputs
from span_editor.full_edit_v42 import evidence_items, source_sentences
from span_editor.fusion_v40 import table_candidates
from span_editor.probe_locator_v16 import locate_pairs
from span_editor.validate_locator_v25 import v2_candidates


def source_view(row):
    return {"id": row["row_index"], "source": row["normalized_inputs"],
            "source_sentences": source_sentences(row["inputs"]),
            "evidence": row["inputs"].split("[CONTEXT]", 1)[1].strip(),
            "evidence_items": evidence_items(row["inputs"])}


def splice(source, candidate, phrase):
    i, a, b = (candidate[k] for k in ("sentence_index", "start", "end"))
    sentences = source["source_sentences"].copy()
    if not 0 <= i < len(sentences) or not 0 <= a < b <= len(sentences[i]):
        return None
    sentences[i] = sentences[i][:a] + phrase + sentences[i][b:]
    return collapse(" ".join(sentences))


def collect_one(row, models, toks, lengths, generator, gen_tok, torch, budget):
    source = source_view(row)
    pairs, v2 = v2_candidates(
        models["selector"], toks["selector"], models["v2"], toks["v2"],
        source, torch, lengths["selector"], lengths["v2"])
    spans = []
    if "span" in models and pairs:
        pair_ids = list(dict.fromkeys((p["sentence_index"], p["evidence_id"])
                                      for p in pairs))
        spans = locate_pairs(models["span"], toks["span"], source, pair_ids,
                             torch, max_length=lengths["span"],
                             spans_per_pair=8, max_candidates=16,
                             max_span_chars=80)
    proposals = candidate_pool({"candidates": v2},
                               {"predicted_candidates": spans}, budget, first="v2")
    results = []
    for loc in proposals:
        for candidate in table_candidates(source, loc):
            results.append({"branch": candidate["branch"],
                            "normalized_targets": candidate["full"],
                            "location": loc, "status": "valid",
                            "plan": candidate.get("plan", {})})
        answer, status = generate(generator, gen_tok, source, loc, 512, 64, torch)
        if answer and answer.get("phrase"):
            full = splice(source, loc, answer["phrase"])
            if full and full != source["source"]:
                results.append({"branch": "qwen14_local",
                                "normalized_targets": full,
                                "location": loc, "status": status,
                                "mean_token_logprob": answer.get("mean_token_logprob")})
        if len(results) >= 4:
            break
    unique = list({r["normalized_targets"]: r for r in reversed(results)}.values())
    unique.reverse()
    return {"row_index": row["row_index"], "candidates": unique[:4],
            "proposal_count": len(proposals)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputonly", type=Path, required=True)
    ap.add_argument("--selector", type=Path, required=True)
    ap.add_argument("--v2-locator", type=Path, required=True)
    ap.add_argument("--span-locator", type=Path)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=914)
    args = ap.parse_args()
    if not 0 <= args.start < args.stop <= 914 or not 1 <= args.budget <= 16:
        ap.error("invalid row range or candidate budget")
    rows = load_inputs(args.inputonly)
    dirs = {"selector": args.selector, "v2": args.v2_locator}
    if args.span_locator:
        dirs["span"] = args.span_locator
    for name, path in dirs.items():
        if not (path / "config.json").is_file():
            ap.error(f"missing {name} model: {path}")
    if not (args.adapter / "adapter_config.json").is_file():
        ap.error("missing V21 Qwen14 adapter")
    protocol = {"role": "v42_official_gold_local_candidates_input_only",
                "inputonly_sha256": sha256(args.inputonly), "budget": args.budget,
                "models": {key: str(path) for key, path in dirs.items()},
                "adapter": str(args.adapter)}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory has another protocol")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    pending = [i for i in range(args.start, args.stop)
               if not (completed / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM, AutoModelForQuestionAnswering,
                                  AutoModelForSequenceClassification, AutoTokenizer,
                                  BitsAndBytesConfig)

        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        toks, models, lengths = {}, {}, {}
        for name, path in dirs.items():
            toks[name] = AutoTokenizer.from_pretrained(path, use_fast=True)
            cls = (AutoModelForSequenceClassification if name == "selector"
                   else AutoModelForQuestionAnswering)
            models[name] = cls.from_pretrained(path).cuda().eval()
            protocol_file = path.parent / "protocol.json"
            lengths[name] = (json.loads(protocol_file.read_text(encoding="utf-8"))
                             .get("max_length", 384) if protocol_file.is_file() else 384)
        gen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
        if gen_tok.pad_token_id is None:
            gen_tok.pad_token = gen_tok.eos_token
        gen_tok.padding_side = "left"
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported()
                                    else torch.float16))
        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-14B", quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        generator = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            result = collect_one(rows[i], models, toks, lengths, generator,
                                 gen_tok, torch, args.budget)
            target = completed / f"{i:04d}.json"
            temp = target.with_suffix(".json.tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(target)
            print(f"V42 LOCAL {i+1}/914 candidates={len(result['candidates'])}", flush=True)
    if all((completed / f"{i:04d}.json").is_file() for i in range(914)):
        with (args.output / "candidates.jsonl").open("w", encoding="utf-8") as out:
            for i in range(914):
                item = json.loads((completed / f"{i:04d}.json").read_text(encoding="utf-8"))
                if item["row_index"] != i:
                    ap.error("resumed candidate index mismatch")
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
        print("V42 LOCAL 914/914 complete", flush=True)


if __name__ == "__main__":
    main()
