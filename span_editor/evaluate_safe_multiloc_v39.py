"""Fresh frozen-cohort test of evidence-gated Qwen multi-location selection.

Three new Qwen candidates are generated per article. The score margin is
followed by an edit-range/evidence gate. Silver gold is evaluation-only.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import edit_content_f1
from span_editor.evaluate_focused_v17 import generate
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_multiloc_v28 import proposal_pool
from span_editor.evaluate_v2 import inference_view
from span_editor.fusion_v27 import candidate
from span_editor.multiloc_v28 import select_diverse
from span_editor.select_multiloc_v38 import MARGIN
from span_editor.safe_select_v39 import safe_choose
from span_editor.validate_locator_v25 import locator_protocol, select_frozen_rows


START, LIMIT, NEW_CANDIDATES = 260, 40, 3


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare(args):
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    qwen = read_jsonl(args.qwen_predictions)
    if (len(qwen) != 300 or [r["id"] for r in frozen] != [x["id"] for x in qwen] or
            any(r["source"] != x["source"] for r, x in zip(frozen, qwen))):
        raise ValueError("saved Qwen predictions disagree with the frozen 300")
    gp = checked_adapter(args.adapter, args.data)
    baseline_protocol_file = args.qwen_predictions.with_name("protocol.json")
    if not baseline_protocol_file.is_file():
        raise ValueError("V26 baseline protocol missing")
    bp = json.loads(baseline_protocol_file.read_text(encoding="utf-8"))
    dirs = {"selector": args.selector, "v2": args.v2_locator}
    roles = {"selector": "reference_supervised_sentence_evidence_selector",
             "v2": "evidence_item_span_locator_v2"}
    protocols = {name: locator_protocol(path, roles[name], sha256(args.data))
                 for name, path in dirs.items()}
    weights = {name: checkpoint_file(path, "model") for name, path in dirs.items()}
    adapter_weights = checkpoint_file(args.adapter, "adapter_model")
    if (bp.get("ids") != [r["id"] for r in frozen] or
            bp.get("split_sha256") != sha256(args.split) or
            bp.get("inspected_predictions_sha256") != sha256(args.inspected_predictions) or
            bp.get("adapter_weights_sha256") != sha256(adapter_weights) or
            bp.get("generator_protocol_sha256") != sha256(args.adapter.parent / "protocol.json") or
            any(bp.get("locator_weights_sha256", {}).get(n) != sha256(weights[n])
                for n in dirs) or
            any(bp.get("locator_protocol_sha256", {}).get(n) !=
                sha256(path.parent / "protocol.json") for n, path in dirs.items())):
        raise ValueError("saved V26 baseline and checkpoint lineage differ")
    protocol = {"role": "v39_frozen_evidence_gated_multiloc_confirmation",
                "frozen_rows_1_based": [START + 1, START + LIMIT],
                "ids": [r["id"] for r in frozen[START:START + LIMIT]],
                "new_candidates_per_article": NEW_CANDIDATES,
                "selector_margin_nats_per_token": MARGIN,
                "source_sha256": {str(path): sha256(path) for path in
                                  (args.data, args.split, args.inspected_predictions,
                                   args.qwen_predictions, baseline_protocol_file)},
                "checkpoint_sha256": {name: sha256(path) for name, path in
                                      {**weights, "adapter": adapter_weights}.items()},
                "code_sha256": {path.name: sha256(path) for path in
                                (Path(__file__), Path(__file__).with_name("select_multiloc_v38.py"),
                                 Path(__file__).with_name("safe_select_v39.py"))},
                "selection": "3 V2-only diverse candidates; >=0.02 logprob margin and source/evidence safety gate"}
    return frozen[START:START + LIMIT], qwen[START:START + LIMIT], gp, dirs, protocols, protocol


def run_one(row, base, models, toks, lengths, model, gen_tok, gp, torch):
    source = inference_view(row)
    pool = proposal_pool(source, models, toks, lengths, torch)
    selected = base.get("selected_candidate")
    if selected and selected.get("origin") == "v2":
        keys = ("sentence_index", "start", "end", "evidence_id")
        if not any(all(c[k] == selected[k] for k in keys) for c in pool):
            raise ValueError(f"saved V2 candidate absent from reconstructed pool: {row['id']}")
    chosen_locations = select_diverse(pool, selected, NEW_CANDIDATES)
    trials = []
    for location in chosen_locations:
        answer, status = generate(model, gen_tok, source, location,
                                  gp["max_input_tokens"], gp["max_target_tokens"], torch)
        phrase = answer.get("phrase") if answer else None
        proposal = candidate(source, location, phrase, "v38_qwen") if phrase else None
        trials.append({"location": location, "answer": answer, "status": status,
                       "prediction": proposal})
    selected_full, decision = safe_choose(source, base, trials)
    # No row['gold'], reference_ids, or silver spans above this line.
    if decision["origin"] == "v38_alternative":
        chosen_trial = trials[decision["selected_trial_index"]]
        chosen_location = chosen_trial["location"]
        chosen_replacement = chosen_trial["prediction"]["replacement"]
    else:
        chosen_location = selected
        chosen_replacement = base["predicted"]["replacement"]
    evidence = (source["evidence_items"][chosen_location["evidence_id"]]
                if chosen_location else "")
    old_sentence = (source["source_sentences"][chosen_location["sentence_index"]]
                    if chosen_location else "")
    outputs = [base["predicted"]["full"]] + [
        trial["prediction"]["full"] for trial in trials if trial["prediction"]]
    return {"id": row["id"], "baseline_full": base["predicted"]["full"],
            "selected_full": selected_full, "decision": decision,
            "selected_location": chosen_location, "selected_evidence": evidence,
            "selected_old_sentence": old_sentence,
            "selected_replacement": chosen_replacement,
            "baseline_replacement": base["predicted"]["replacement"],
            "new_trials": trials, "candidate_pool_size": len(pool),
            "gold": row["gold"], "silver_replacement": row["replacement"],
            "baseline_exact": base["predicted"]["full"] == row["gold"],
            "selected_exact": selected_full == row["gold"],
            "union_exact": row["gold"] in outputs,
            "baseline_edit_f1": edit_content_f1(row["source"], base["predicted"]["full"], row["gold"]),
            "selected_edit_f1": edit_content_f1(row["source"], selected_full, row["gold"])}


def summarize(saved):
    n = len(saved)
    return {"role": "v39_frozen_evidence_gated_multiloc_confirmation", "n": n,
            "frozen_rows_1_based": [START + 1, START + LIMIT],
            "baseline_exact": sum(x["baseline_exact"] for x in saved),
            "selected_exact": sum(x["selected_exact"] for x in saved),
            "paired_gains": sum(x["selected_exact"] and not x["baseline_exact"] for x in saved),
            "paired_losses": sum(x["baseline_exact"] and not x["selected_exact"] for x in saved),
            "candidate_union_exact": sum(x["union_exact"] for x in saved),
            "switches": sum(x["baseline_full"] != x["selected_full"] for x in saved),
            "mean_edit_content_f1": {
                "baseline": sum(x["baseline_edit_f1"] for x in saved) / n,
                "selected": sum(x["selected_edit_f1"] for x in saved) / n},
            "trial_statuses": dict(Counter(t["status"] for x in saved for t in x["new_trials"])),
            "warning": "Frozen development silver exact and posthoc candidate union are not factual support or final held-out performance."}


def write_outputs(saved, output):
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in saved:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = summarize(saved)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fields = ("id", "selected_old_sentence", "selected_evidence",
              "baseline_replacement", "selected_replacement", "silver_replacement",
              "baseline_exact", "selected_exact", "baseline_edit_f1",
              "selected_edit_f1", "selected_location", "decision")
    with (output / "manual_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in saved:
            if item["baseline_full"] != item["selected_full"]:
                writer.writerow({key: json.dumps(item[key], ensure_ascii=False)
                                 if key in ("decision", "selected_location") else item[key]
                                 for key in fields})
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "selector", "v2_locator", "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    try:
        rows, qwen, gp, dirs, protocols, protocol = prepare(args)
    except ValueError as error:
        ap.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory has a different protocol; choose another directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("V39 verified 40 frozen rows 261-300 and exact V26 checkpoints", flush=True)
    if args.prepare_only:
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(LIMIT) if not (row_dir / f"{i:04d}.json").is_file()]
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
        base_model = AutoModelForCausalLM.from_pretrained(
            gp["model"], quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        generator = PeftModel.from_pretrained(base_model, args.adapter).eval()
        for i in pending:
            result = run_one(rows[i], qwen[i], models, toks, lengths,
                             generator, gen_tok, gp, torch)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V39 {i+1}/{LIMIT} new={len(result['new_trials'])} "
                  f"switch={result['baseline_full'] != result['selected_full']} "
                  f"baseline={result['baseline_exact']} selected={result['selected_exact']}",
                  flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(LIMIT)]
    if [x["id"] for x in saved] != [r["id"] for r in rows]:
        ap.error("completed rows are not paired with frozen IDs")
    print(json.dumps(write_outputs(saved, args.output), indent=2), flush=True)


if __name__ == "__main__":
    main()
