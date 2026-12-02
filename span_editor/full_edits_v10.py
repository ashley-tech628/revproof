"""Extract sentence revisions from every official FRUIT training shard.

Each output is an old sentence, its new evidence, and a target sentence. Gold
copy markers and references are used only while constructing training labels.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from difflib import SequenceMatcher

from fruit_local import collapse
from span_editor.edit5_v8 import SOURCE_MARKER, evidence_items, source_sentences
from span_editor.v4_plan import _NUMBER, _WORD, format_evidence


REF = re.compile(r"\((\d+)\)")
STOP = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "is", "of",
        "on", "or", "the", "to", "was", "were", "with", "which", "who"}
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z'\"(])")


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def target_slots(target, items):
    """Map literal gaps between ordered copy markers to omitted source slots."""
    previous = -1
    cursor = 0
    result = []
    for marker in list(SOURCE_MARKER.finditer(target)) + [None]:
        index = int(marker.group(1)) if marker else None
        if index is not None and index <= previous:
            raise ValueError("out-of-order source copy markers")
        fragment = target[cursor:marker.start() if marker else len(target)]
        refs = []
        def strip_reference(match):
            ref = int(match.group(1))
            if ref < len(items) and items[ref]:
                refs.append(ref)
            # The publisher's renderer strips every parenthesized integer,
            # including years. Reproduce its silver text exactly.
            return ""
        new = collapse(REF.sub(strip_reference, fragment))
        result.append((previous, index, new, list(dict.fromkeys(refs))))
        if marker is not None:
            previous = index
            cursor = marker.end()
    return result


def extract_article(raw, max_sentence_chars=800):
    if raw.get("source_dataset") != "FRUIT-WIKI" or raw.get("split") not in {"train", "dev"}:
        raise ValueError("requires converted official FRUIT training or development row")
    try:
        sentences = source_sentences(raw["input"])
        items = evidence_items(raw["input"])
        slots = target_slots(raw["target"], items)
    except (KeyError, TypeError, ValueError):
        return [], Counter({"malformed_article": 1})
    reasons = Counter()
    all_edits = []
    rendered = []
    previous = -1
    for left, right, replacement, refs in slots:
        if left != previous:
            return [], Counter({"malformed_article": 1})
        missing = list(range(left + 1, right if right is not None else len(sentences)))
        if not missing:
            if replacement:
                reasons["insertion_without_old_sentence"] += 1
                rendered.append(replacement)
            if right is not None:
                rendered.append(sentences[right])
        elif replacement:
            rendered.append(replacement)
            aligned = ([replacement] if len(missing) == 1 else
                       SENTENCE_BREAK.split(replacement))
            if len(aligned) != len(missing) or any(
                    SequenceMatcher(None, sentences[i].casefold(), text.casefold(),
                                    autojunk=False).ratio() < 0.45
                    for i, text in zip(missing, aligned)):
                reasons["ambiguous_multi_sentence_gap"] += 1
                aligned = []
            for sentence_index, revised in zip(missing, aligned):
                old = sentences[sentence_index]
                if old == revised:
                    reasons["no_change"] += 1
                    continue
                if max(len(old), len(revised)) > max_sentence_chars:
                    reasons["sentence_too_long"] += 1
                    continue
                if not refs:
                    reasons["missing_reference"] += 1
                    continue
                if len(refs) > 3:
                    reasons["too_many_cited_items_for_prompt"] += 1
                    continue
                if re.search(r"\(\d+\)", old) and not re.search(r"\(\d+\)", revised):
                    reasons["publisher_parenthesized_number_artifact"] += 1
                    continue
                novel_numbers = set(_NUMBER.findall(revised)) - set(_NUMBER.findall(old))
                cited = " ".join(items[ref] for ref in refs)
                if not novel_numbers.issubset(set(_NUMBER.findall(cited))):
                    reasons["new_number_absent_from_cited_evidence"] += 1
                else:
                    novel_words = ({w.casefold() for w in _WORD.findall(revised)} -
                                   {w.casefold() for w in _WORD.findall(old)}) - STOP
                    evidence_words = {w.casefold() for w in _WORD.findall(cited.replace("_", " "))}
                    if novel_words and not novel_words & evidence_words:
                        reasons["no_novel_content_in_cited_evidence"] += 1
                    else:
                        all_edits.append({
                            "id": raw["id"], "split": raw["split"],
                            "source_dataset": "FRUIT-WIKI-sentence-v10",
                            "sentence_index": sentence_index, "source_sentences": sentences,
                            "old": old, "replacement": revised,
                            "evidence_items": items, "reference_ids": refs,
                            "numeric": bool(novel_numbers),
                            "multi_edit_article": False,
                            "source": raw["source"], "gold": raw["gold"]})
        else:
            reasons["ambiguous_multi_sentence_gap"] += 1
        if right is not None:
            if right >= len(sentences):
                return [], Counter({"invalid_copy_index": 1})
            if missing:
                rendered.append(sentences[right])
            previous = right
    if collapse(" ".join(rendered)) != collapse(raw["gold"]):
        return [], Counter({"article_roundtrip_mismatch": 1})
    for edit in all_edits:
        edit["multi_edit_article"] = len(all_edits) > 1
    reasons["kept_edits"] += len(all_edits)
    reasons["kept_numeric_edits"] += sum(edit["numeric"] for edit in all_edits)
    reasons["kept_multi_edit_articles"] += len(all_edits) > 1
    return all_edits, reasons


def prompt(sentences, sentence_index, evidence):
    old = sentences[sentence_index]
    previous = sentences[sentence_index - 1] if sentence_index else "(none)"
    following = sentences[sentence_index + 1] if sentence_index + 1 < len(sentences) else "(none)"
    shown = "\n".join(f"Evidence {j}: {format_evidence(text)}"
                      for j, text in enumerate(evidence))
    return ("Revise this sentence using the new evidence. Preserve unrelated facts. "
            "Write only the complete revised sentence.\n"
            f"Previous: {previous}\nOld sentence: {old}\nNext: {following}\n"
            f"{shown}\nRevised sentence:")


def training_evidence(edit, distractor_rate=0.5):
    refs = edit["reference_ids"][:3]
    selected = [edit["evidence_items"][i] for i in refs]
    if len(selected) == 1:
        key = hashlib.sha256(f"{edit['id']}:{edit['sentence_index']}".encode()).digest()
        if key[0] / 255 < distractor_rate:
            choices = [i for i, item in enumerate(edit["evidence_items"])
                       if i not in edit["reference_ids"] and item]
            if choices:
                other = choices[int.from_bytes(key[1:5], "big") % len(choices)]
                if key[5] % 2:
                    selected.insert(0, edit["evidence_items"][other])
                else:
                    selected.append(edit["evidence_items"][other])
    return selected


def convert(paths, destination, split, max_sentence_chars=800):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    seen = set()
    with destination.open("w", encoding="utf-8") as output:
        for path in paths:
            for line in Path(path).open(encoding="utf-8"):
                raw = json.loads(line)
                if raw.get("split") != split:
                    raise ValueError(f"wrong split in {path}")
                if raw["id"] in seen:
                    raise ValueError(f"duplicate article ID {raw['id']}")
                seen.add(raw["id"])
                counts["articles"] += 1
                edits, reasons = extract_article(raw, max_sentence_chars)
                counts.update(reasons)
                counts["articles_with_usable_edits"] += bool(edits)
                for edit in edits:
                    output.write(json.dumps(edit, ensure_ascii=False) + "\n")
                if counts["articles"] % 10000 == 0:
                    print(f"V10 CONVERT {split}: {counts['articles']} articles, "
                          f"{counts['kept_edits']} edits", flush=True)
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", nargs="+", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    expected = {f"train_{i:05d}.jsonl" for i in range(9)}
    if {p.name for p in args.train} != expected or args.dev.name != "dev_00009.jsonl":
        ap.error("requires all nine official converted training shards and dev shard 00009")
    if not all(path.is_file() for path in [*args.train, args.dev]):
        ap.error("missing converted official FRUIT shard")
    args.output.mkdir(parents=True, exist_ok=True)
    train_counts = convert(args.train, args.output / "train.jsonl", "train")
    dev_counts = convert([args.dev], args.output / "dev.jsonl", "dev")
    manifest = {"role": "fruit_multi_edit_sentence_v10",
                "train": train_counts, "dev": dev_counts,
                "source_hashes": {p.name: sha256(p) for p in [*args.train, args.dev]},
                "output_hashes": {name: sha256(args.output / name)
                                  for name in ("train.jsonl", "dev.jsonl")},
                "warning": "Silver references and token overlap do not prove factual support."}
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
