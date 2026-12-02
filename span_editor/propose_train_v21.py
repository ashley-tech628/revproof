"""Generate V16 locator proposals on training articles for V21 supervision."""

import argparse
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.locator import locate_sentence_candidates
from span_editor.locator_v16 import positive_reference, training_view
from span_editor.train_locator_v16 import select_training


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2-train", type=Path, required=True)
    ap.add_argument("--v10-train", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-v2-rows", type=int, default=2000)
    ap.add_argument("--max-v10-edits", type=int, default=3000)
    ap.add_argument("--top-spans", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    if min(args.max_v2_rows, args.max_v10_edits, args.top_spans,
           args.max_length) < 1:
        ap.error("limits must be positive")
    if args.output.exists():
        ap.error("output already exists; choose a new file")
    if not (args.model_dir / "config.json").is_file():
        ap.error("missing V16 locator model; provide --model-dir")
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    import torch
    edits = select_training(args.v2_train, args.v10_train,
                            args.max_v2_rows, args.max_v10_edits)
    if len({(x["id"], x.get("edit_index", x.get("sentence_index"))) for x in edits}) != len(edits):
        ap.error("duplicate training edit keys")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir).to(
        "cuda" if torch.cuda.is_available() else "cpu").eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        for position, edit in enumerate(edits, 1):
            sentence = edit.get("edit_index", edit.get("sentence_index"))
            candidates = []
            for evidence in edit["reference_ids"][:2]:
                if not positive_reference(edit, evidence):
                    continue
                view = training_view(edit, evidence)
                for proposal in locate_sentence_candidates(
                        model, tokenizer, view, sentence, torch,
                        max_length=args.max_length, top_k=args.top_spans):
                    candidates.append({"sentence_index": sentence,
                                       "start": proposal["start"],
                                       "end": proposal["end"],
                                       "evidence_id": evidence,
                                       "score_above_null": proposal["score_above_null"]})
            candidates.sort(key=lambda x: -x["score_above_null"])
            stream.write(json.dumps({"id": edit["id"],
                                     "edit_index": sentence,
                                     "candidates": candidates},
                                    ensure_ascii=False) + "\n")
            stream.flush()
            if position == 1 or position % 250 == 0 or position == len(edits):
                print(f"V21 PROPOSE {position}/{len(edits)}", flush=True)
    temporary.replace(args.output)
    manifest = {"role": "train_only_v16_proposals_v21",
                "n": len(edits), "v2_train_sha256": sha256(args.v2_train),
                "v10_train_sha256": sha256(args.v10_train),
                "model_dir": str(args.model_dir),
                "max_length": args.max_length, "top_spans": args.top_spans,
                "proposals_sha256": sha256(args.output)}
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
