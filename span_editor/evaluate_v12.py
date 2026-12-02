"""Compare V11's expanded, source-copy edit windows with saved V2 candidates."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from evaluate_fruit_gate import words
from span_editor.v2_augmentation import editor_prompt
from span_editor.common import write_json
from span_editor.evaluate import generate, make_prediction, summarize
from span_editor.evaluate_v2 import inference_view, phrase_checks
from span_editor.full_edits_v10 import sha256
from span_editor.train_window_v11 import adapter_weights
from span_editor.v2_data import load
from span_editor.v4_plan import _NUMBER
from span_editor.window_v11 import expand_window


def restore_boundary_whitespace(old_span, generated):
    """Restore the source window's boundary spaces after decoding."""
    if not generated:
        return generated
    left = len(old_span) - len(old_span.lstrip())
    right = len(old_span) - len(old_span.rstrip())
    return old_span[:left] + generated.strip() + (old_span[-right:] if right else '')


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def window_coverage(row, candidates, radius):
    """Silver-only diagnostic; never used to choose a candidate or prompt."""
    old = row["old"]
    for item in candidates:
        if (item["sentence_index"] != row["edit_index"] or
                item["evidence_id"] not in row["reference_ids"]):
            continue
        start, end = expand_window(old, item["start"], item["end"], radius)
        if start <= row["span_start"] and end >= row["span_end"]:
            return True
    return False


def choose(candidates, min_probability=None, min_span_score=None):
    valid = [item for item in candidates if not item["checks"]]
    forced = min(valid, key=lambda item: (-item["rank_score"], item["pair_rank"],
                                          item["span_rank"])) if valid else None
    if forced and (min_probability is not None and
                   forced["selector_probability"] < min_probability or
                   min_span_score is not None and
                   forced["score_above_null"] < min_span_score):
        return None
    return forced


def score(row, candidate, max_chars):
    if candidate is None:
        return make_prediction(row, None, None, None, "", max_chars)
    return make_prediction(row, candidate["sentence_index"],
                           candidate["start"], candidate["end"],
                           candidate["phrase"], max_chars)


def relaxed_silver(row, prediction):
    """Automatic review hints only; neither entails semantic/factual success."""
    measures = prediction["scores"]
    changed_at_target = measures["changed"] and prediction["sentence_index"] == row["edit_index"]
    normalized_exact = changed_at_target and words(prediction["full"]) == words(row["gold"])
    high_overlap = (changed_at_target and
                    measures["replacement_lcs_f1"] >= 0.9 and
                    measures["edit_content_f1"] >= 0.7)
    return {"normalized_exact": bool(normalized_exact),
            "high_overlap_review_candidate": bool(high_overlap)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--v2-predictions", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=20)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--min-selector-prob", type=float, default=0.5)
    ap.add_argument("--min-span-score", type=float, default=0.0)
    args = ap.parse_args()
    if min(args.max_rows, args.max_candidates) < 1 or args.radius < 0:
        ap.error("invalid evaluation limits")
    protocol_path = args.adapter.parent / "protocol.json"
    if not protocol_path.is_file() or not (args.adapter / "adapter_config.json").is_file():
        ap.error("missing V11 adapter or protocol")
    training = json.loads(protocol_path.read_text(encoding="utf-8"))
    if training.get("role") != "warm_v2_small_window_fields_v12":
        ap.error("adapter is not V11")
    saved = list(read_jsonl(args.v2_predictions))[:args.max_rows]
    if not saved or len({p["id"] for p in saved}) != len(saved):
        ap.error("missing or duplicate V2 predictions")
    gold = {row["id"]: row for row in load(args.data, "dev")}
    for item in saved:
        row = gold.get(item["id"])
        if row is None or item["source"] != row["source"] or item["gold_full"] != row["gold"]:
            ap.error("saved V2 predictions do not match development rows")
    run = {"role": "seen_paired_v12_expanded_window_diagnostic",
           "ids": [item["id"] for item in saved],
           "data_sha256": sha256(args.data),
           "v2_predictions_sha256": sha256(args.v2_predictions),
           "training_protocol_sha256": sha256(protocol_path),
           "adapter_weights_sha256": sha256(adapter_weights(args.adapter)),
           "radius": args.radius, "max_candidates": args.max_candidates,
           "min_selector_prob": args.min_selector_prob,
           "min_span_score": args.min_span_score,
           "warning": "Seen silver development data; no claim of factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    run_path = args.output / "evaluation_protocol.json"
    if run_path.is_file() and json.loads(run_path.read_text(encoding="utf-8")) != run:
        ap.error("evaluation output belongs to a different checkpoint or protocol")
    write_json(run_path, run)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(training["model"])
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(training["model"],
                                                 quantization_config=quant,
                                                 device_map="auto")
    editor = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for index, prior in enumerate(saved):
        row = gold[prior["id"]]
        file = completed / f"{index:04d}.json"
        if file.is_file():
            result = json.loads(file.read_text(encoding="utf-8"))
            if result["id"] != row["id"]:
                ap.error("completed row ID mismatch")
        else:
            source = inference_view(row)
            candidates = []
            for original in prior["candidates"][:args.max_candidates]:
                sentence_index = original["sentence_index"]
                evidence_id = original["evidence_id"]
                if (not 0 <= sentence_index < len(source["source_sentences"]) or
                        not 0 <= evidence_id < len(source["evidence_items"])):
                    ap.error("V2 candidate index outside input")
                old = source["source_sentences"][sentence_index]
                start, end = expand_window(old, original["start"],
                                           original["end"], args.radius)
                if end - start > training["max_window_chars"]:
                    answer = None
                    checks = ["over_window_limit"]
                    evidence_flags = []
                else:
                    question = editor_prompt(source, sentence_index,
                                             evidence_id, start, end)
                    answer = generate(editor, tokenizer, question,
                                      training["max_input_length"],
                                      training["max_target_length"], torch)
                    answer = restore_boundary_whitespace(old[start:end], answer)
                    evidence = source["evidence_items"][evidence_id]
                    surface_checks = phrase_checks(
                        answer, old[start:end], evidence,
                        old, training["max_window_chars"])
                    # A silver-correct revision may rely on another input
                    # item or a noisy citation. Keep it for textual review,
                    # while recording the absent-number concern separately.
                    evidence_flags = [reason for reason in surface_checks
                                      if reason == "new_number_absent_from_context"]
                    checks = [reason for reason in surface_checks
                              if reason not in evidence_flags]
                candidate = {"sentence_index": sentence_index,
                             "evidence_id": evidence_id, "start": start,
                             "end": end, "answer": answer, "phrase": answer,
                             "checks": checks, "evidence_flags": evidence_flags,
                             "pair_rank": original["pair_rank"],
                             "span_rank": original["span_rank"],
                             "rank_score": original["rank_score"],
                             "selector_probability": original["selector_probability"],
                             "score_above_null": original["score_above_null"]}
                if answer and not checks:
                    candidate["full_exact"] = score(row, candidate,
                                                       training["max_window_chars"])["scores"]["full_exact"]
                else:
                    candidate["full_exact"] = False
                candidates.append(candidate)
            forced = choose(candidates)
            gated = choose(candidates, args.min_selector_prob, args.min_span_score)
            result = {"id": row["id"], "source": row["source"],
                      "gold_full": row["gold"],
                      "numeric": bool(set(_NUMBER.findall(row["replacement"])) -
                                      set(_NUMBER.findall(row["old"]))),
                      "gold_window_with_cited_evidence": window_coverage(
                          row, prior["candidates"][:args.max_candidates], args.radius),
                      "v2_forced": prior["v2_forced"],
                      "v2_gated": prior["v2_gated"],
                      "candidates": candidates,
                      "v11_forced": score(row, forced, training["max_window_chars"]),
                      "v11_gated": score(row, gated, training["max_window_chars"])}
            result["relaxed_silver"] = {name: relaxed_silver(row, result[name])
                                         for name in ("v2_forced", "v11_forced")}
            temporary = file.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(file)
        results.append(result)
        print(f"V12 EVALUATE {index + 1}/{len(saved)} "
              f"exact={result['v11_forced']['scores']['full_exact']} "
              f"valid={sum(not c['checks'] for c in result['candidates'])}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"role": run["role"], "n": len(results),
               "conditions": {name: summarize(results, name) for name in
                              ("v2_forced", "v2_gated", "v11_forced", "v11_gated")},
               "gold_window_with_cited_evidence": sum(
                   r["gold_window_with_cited_evidence"] for r in results),
               "candidate_exact_upper_bound": sum(any(
                   c["full_exact"] for c in r["candidates"]) for r in results),
               "relaxed_silver_review_hints": {name: {
                   metric: sum(r["relaxed_silver"][name][metric] for r in results)
                   for metric in ("normalized_exact", "high_overlap_review_candidate")}
                   for name in ("v2_forced", "v11_forced")},
               "numeric": {"n": sum(r["numeric"] for r in results),
                           "v11_forced_exact": sum(r["numeric"] and
                                                   r["v11_forced"]["scores"]["full_exact"]
                                                   for r in results)},
               "candidate_rejections": dict(Counter(
                   reason for r in results for c in r["candidates"]
                   for reason in c["checks"])),
               "evidence_flags": dict(Counter(
                   flag for r in results for c in r["candidates"]
                   for flag in c["evidence_flags"])),
               "warning": run["warning"]}
    write_json(args.output / "summary.json", summary)
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "id", "numeric", "source", "evidence", "silver_target",
            "v2_revision", "v11_revision", "v2_exact", "v11_exact",
            "v2_normalized_exact", "v11_normalized_exact",
            "v11_high_overlap_review_candidate", "successful_revision",
            "supporting_evidence_id", "review_notes"))
        writer.writeheader()
        for result in results:
            row = gold[result["id"]]
            writer.writerow({"id": result["id"], "numeric": result["numeric"],
                             "source": result["source"], "evidence": row["evidence"],
                             "silver_target": row["gold"],
                             "v2_revision": result["v2_forced"]["full"],
                             "v11_revision": result["v11_forced"]["full"],
                             "v2_exact": result["v2_forced"]["scores"]["full_exact"],
                             "v11_exact": result["v11_forced"]["scores"]["full_exact"],
                             "v2_normalized_exact": result["relaxed_silver"]["v2_forced"]["normalized_exact"],
                             "v11_normalized_exact": result["relaxed_silver"]["v11_forced"]["normalized_exact"],
                             "v11_high_overlap_review_candidate": result["relaxed_silver"]["v11_forced"]["high_overlap_review_candidate"],
                             "successful_revision": "", "supporting_evidence_id": "",
                             "review_notes": ""})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
