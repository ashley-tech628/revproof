"""Train a KEEP-capable comparator on real generated FRUIT train candidates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from span_editor.common import sha256
from span_editor.evaluate_v2 import inference_view
from span_editor.fusion_v40 import choose_with_margin, comparison_text
from span_editor.v2_data import load


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def partition(identifier):
    bucket = int(hashlib.sha256(f"v40-rank:{identifier}".encode()).hexdigest(), 16) % 20
    return "train" if bucket < 14 else "calibrate" if bucket < 17 else "test"


def grouped(rows, source_by_id):
    groups = {name: [] for name in ("train", "calibrate", "test")}
    for result in rows:
        if not result.get("candidates") or len(result["candidates"]) < 2:
            continue
        if result["id"] not in source_by_id:
            raise ValueError("candidate ID missing from train data")
        source = inference_view(source_by_id[result["id"]])
        if result["source"] != source["source"]:
            raise ValueError("candidate/source mismatch")
        groups[partition(result["id"])].append((source, result))
    return groups


def score_group(model, tokenizer, source, result, device, torch, max_tokens):
    batch = tokenizer([comparison_text(source, c) for c in result["candidates"]],
                      padding=True, truncation=True, max_length=max_tokens,
                      return_tensors="pt").to(device)
    return model(**batch).logits.flatten()


def predict_group(model, tokenizer, group, margin, device, torch, max_tokens):
    source, result = group
    with torch.inference_mode():
        scores = score_group(model, tokenizer, source, result, device,
                             torch, max_tokens).float().cpu().tolist()
    index = choose_with_margin(scores, margin)
    return index, scores


def evaluate(model, tokenizer, groups, margin, device, torch, max_tokens):
    selected, baseline, gains, losses, switches = 0, 0, 0, 0, 0
    for group in groups:
        result = group[1]
        choice, _ = predict_group(model, tokenizer, group, margin, device,
                                  torch, max_tokens)
        hit = result["silver_exact"][choice]
        old = result["silver_exact"][0]
        selected += hit
        baseline += old
        gains += hit and not old
        losses += old and not hit
        switches += choice != 0
    return {"n": len(groups), "baseline_exact": baseline,
            "selected_exact": selected, "paired_gains": gains,
            "paired_losses": losses, "switches": switches}


def train(args):
    candidates = read_jsonl(args.candidates)
    expected = json.loads((args.candidates.parent / "protocol.json").read_text())
    if (expected.get("mode") != "train" or len(candidates) < 100 or
            [x["id"] for x in candidates] != expected.get("ids", [])[:len(candidates)]):
        raise ValueError("need at least 100 paired real train candidates")
    train_rows = load(args.train_data, "train")
    groups = grouped(candidates, {r["id"]: r for r in train_rows})
    all_groups = [g for values in groups.values() for g in values]
    extra = sum(any(x["silver_exact"][1:]) and not x["silver_exact"][0]
                for _, x in all_groups)
    fit_groups = [g for g in groups["train"] if any(g[1]["silver_exact"])
                  and not all(g[1]["silver_exact"])]
    fit_extra = sum(any(x["silver_exact"][1:]) and not x["silver_exact"][0]
                    for _, x in fit_groups)
    if (extra < 5 or fit_extra < 3 or len(fit_groups) < 12 or
            not groups["calibrate"] or not groups["test"]):
        raise ValueError(f"insufficient complementary real positives: extra={extra}; "
                         f"fit_extra={fit_extra}; fit={len(fit_groups)}; "
                         f"groups={ {k: len(v) for k, v in groups.items()} }; "
                         "collect more training articles before fitting a comparator")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    random.seed(47)
    torch.manual_seed(47)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1).to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    model.train()
    step = 0
    for epoch in range(args.epochs):
        order = fit_groups.copy()
        random.Random(47 + epoch).shuffle(order)
        for source, result in order:
            logits = score_group(model, tokenizer, source, result, device,
                                 torch, args.max_tokens)
            mask = torch.tensor(result["silver_exact"], device=device, dtype=torch.bool)
            loss = torch.logsumexp(logits, dim=0) - torch.logsumexp(logits[mask], dim=0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 25 == 0:
                print(f"V40 RANK epoch={epoch+1} step={step} loss={loss.item():.4f}", flush=True)
    model.eval()
    margins = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    # Prefer KEEP on ties. The calibration set is disjoint from model fitting
    # and from the held test set. Losses cost twice as much as gains.
    reports = {m: evaluate(model, tokenizer, groups["calibrate"], m,
                           device, torch, args.max_tokens) for m in margins}
    chosen = max(margins, key=lambda m: (reports[m]["paired_gains"] -
                                        2 * reports[m]["paired_losses"],
                                        -reports[m]["switches"], m))
    test = evaluate(model, tokenizer, groups["test"], chosen,
                    device, torch, args.max_tokens)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    protocol = {"role": "v40_real_candidate_comparator", "model": args.model,
                "candidate_sha256": sha256(args.candidates),
                "train_data_sha256": sha256(args.train_data),
                "candidate_protocol_sha256": sha256(args.candidates.parent / "protocol.json"),
                "groups": {k: len(v) for k, v in groups.items()},
                "fit_groups": len(fit_groups),
                "fit_extra_positive_groups": fit_extra,
                "real_extra_positive_groups": extra,
                "max_tokens": args.max_tokens, "epochs": args.epochs,
                "code_sha256": {"rank": sha256(Path(__file__)),
                                "fusion": sha256(Path(__file__).with_name("fusion_v40.py"))},
                "margin": chosen, "calibration": reports[chosen], "train_held_test": test,
                "warning": "Silver exact labels; real model-generated negatives; support needs human audit."}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)


def apply(args):
    protocol = json.loads((args.comparator / "protocol.json").read_text())
    if protocol.get("role") != "v40_real_candidate_comparator":
        raise ValueError("wrong comparator protocol")
    if protocol.get("code_sha256") != {
            "rank": sha256(Path(__file__)),
            "fusion": sha256(Path(__file__).with_name("fusion_v40.py"))}:
        raise ValueError("comparator feature code changed after training")
    rows = read_jsonl(args.candidates)
    if args.mode == "train":
        source_by_id = {r["id"]: r for r in load(args.train_data, "train")}
    else:
        from span_editor.validate_locator_v25 import select_frozen_rows
        source_by_id = {r["id"]: r for r in select_frozen_rows(
            args.dev_data, args.split, args.inspected_predictions)}
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.comparator / "model", use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.comparator / "model").to("cuda" if torch.cuda.is_available() else "cpu").eval()
    device = next(model.parameters()).device
    out = []
    for index, result in enumerate(rows, 1):
        if result["id"] not in source_by_id:
            raise ValueError("candidate ID outside source split")
        source = inference_view(source_by_id[result["id"]])
        if source["source"] != result.get("source"):
            raise ValueError("candidate/source mismatch")
        if not result["candidates"]:
            continue
        choice, scores = predict_group(model, tokenizer, (source, result),
                                       protocol["margin"], device, torch,
                                       protocol["max_tokens"])
        out.append({"id": result["id"], "choice": choice,
                    "selected_branch": result["candidates"][choice]["branch"],
                    "selected_full": result["candidates"][choice]["full"],
                    "baseline_full": result["candidates"][0]["full"],
                    "scores": scores,
                    "baseline_exact": result["silver_exact"][0],
                    "selected_exact": result["silver_exact"][choice]})
        if index % 10 == 0:
            print(f"V40 SELECT {index}/{len(rows)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in out:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {"role": "v40_real_candidate_selection", "mode": args.mode,
              "n": len(out), "baseline_exact": sum(x["baseline_exact"] for x in out),
              "selected_exact": sum(x["selected_exact"] for x in out),
              "gains": sum(x["selected_exact"] and not x["baseline_exact"] for x in out),
              "losses": sum(x["baseline_exact"] and not x["selected_exact"] for x in out),
              "switches": sum(x["choice"] != 0 for x in out),
              "branches": dict(Counter(x["selected_branch"] for x in out)),
              "warning": "Frozen development results remain diagnostic; silver exact is not factual support."}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("train", "apply"))
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--train-data", type=Path)
    ap.add_argument("--dev-data", type=Path)
    ap.add_argument("--split", type=Path)
    ap.add_argument("--inspected-predictions", type=Path)
    ap.add_argument("--comparator", type=Path)
    ap.add_argument("--mode", choices=("train", "frozen"), default="train")
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()
    if args.stage == "train":
        if args.train_data is None:
            ap.error("--train-data required")
        train(args)
    else:
        if args.comparator is None:
            ap.error("--comparator required")
        if args.mode == "train" and args.train_data is None:
            ap.error("--train-data required")
        if args.mode == "frozen" and any(getattr(args, x) is None for x in
                                         ("dev_data", "split", "inspected_predictions")):
            ap.error("frozen inputs required")
        apply(args)


if __name__ == "__main__":
    main()
