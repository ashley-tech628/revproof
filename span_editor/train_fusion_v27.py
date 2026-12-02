"""Fast listwise cross-encoder pilot trained only on FRUIT train articles."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from span_editor.common import sha256
from span_editor.fusion_v27 import rank_text, train_group
from span_editor.v2_data import load


def group_accuracy(model, tokenizer, groups, device, max_tokens, torch, limit=100):
    model.eval()
    hits = 0
    with torch.inference_mode():
        for row, candidates in groups[:limit]:
            batch = tokenizer([rank_text(row, c) for c in candidates],
                              padding=True, truncation=True,
                              max_length=max_tokens, return_tensors="pt").to(device)
            scores = model(**batch).logits[:, 1]
            hits += int(scores.argmax().item() == 0)
    model.train()
    return hits, min(len(groups), limit)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--max-groups", type=int, default=1200)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch-groups", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()
    if args.max_groups < 20 or args.max_tokens < 64:
        ap.error("max-groups >= 20 and max-tokens >= 64 required")
    rows = load(args.train, "train")
    ranked = sorted(rows, key=lambda r: hashlib.sha256(
        f"v27:{r['id']}".encode()).digest())
    selected = ranked[:args.max_groups]
    groups = [(r, g) for r in selected if (g := train_group(r))]
    train = [g for g in groups if int(hashlib.sha256(
        f"holdout:{g[0]['id']}".encode()).hexdigest(), 16) % 10]
    held = [g for g in groups if not int(hashlib.sha256(
        f"holdout:{g[0]['id']}".encode()).hexdigest(), 16) % 10]
    if len(train) < 10 or len(held) < 2:
        ap.error("too few usable training/held groups")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    random.seed(42)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2).to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    step = 0
    for epoch in range(args.epochs):
        random.Random(42 + epoch).shuffle(train)
        model.train()
        for start in range(0, len(train), args.batch_groups):
            chunk = train[start:start + args.batch_groups]
            texts = [rank_text(row, c) for row, candidates in chunk
                     for c in candidates]
            batch = tokenizer(texts, padding=True, truncation=True,
                              max_length=args.max_tokens,
                              return_tensors="pt").to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=use_bf16):
                logits = model(**batch).logits[:, 1]
                losses, offset = [], 0
                for _, candidates in chunk:
                    scores = logits[offset:offset + len(candidates)]
                    losses.append(-torch.log_softmax(scores, dim=0)[0])
                    offset += len(candidates)
                loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 50 == 0:
                print(f"V27 RANKER epoch={epoch+1}/{args.epochs} "
                      f"step={step} loss={loss.item():.4f}", flush=True)
    hits, n = group_accuracy(model, tokenizer, held, device,
                             args.max_tokens, torch)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    protocol = {"role": "v27_train_only_listwise_revision_ranker",
                "train_sha256": sha256(args.train), "base_model": args.model,
                "max_groups": args.max_groups, "usable_groups": len(groups),
                "train_groups": len(train), "held_groups": len(held),
                "held_top1": hits, "held_evaluated": n,
                "max_tokens": args.max_tokens, "epochs": args.epochs,
                "training_ids_sha256": hashlib.sha256(json.dumps(
                    [r["id"] for r in selected]).encode()).hexdigest(),
                "warning": "Synthetic train negatives and silver positives; held training split is not a development score."}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)


if __name__ == "__main__":
    main()
