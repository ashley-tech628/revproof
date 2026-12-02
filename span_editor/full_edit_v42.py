"""Full-article edit-program expert for the official FRUIT-WIKI task.

The model reads only the publisher's ``inputs`` field.  The output is an
EdiT5-style program: ``[n]`` copies source sentence n; other text is new.
The publisher's ``targets`` are used only as training labels or for scoring.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from fruit_data import normalize_fruit
from span_editor.v2_data import split_evidence


SOURCE_MARKER = re.compile(r"\[(\d+)\]")
REFERENCE = re.compile(r"\((\d+)\)")
TRAIN_NAME = re.compile(
    r"article_pairs\.update\.diff\.all\.text\.reference\.tfrecords-0000([0-9])-of-00010$"
)
GOLD_NAME = "article_pairs.update.diff.all.text.reference.tfrecords"
SYSTEM = (
    "Edit the old article using only the newer evidence. Return an edit program, "
    "not an explanation. Copy each unchanged source sentence as [its number]. "
    "Write complete replacement or inserted sentences literally, prefixing them "
    "with cited evidence numbers such as (2) when supported. Omit obsolete "
    "sentences. Keep copy markers in source order. Do not invent facts."
)


def source_sentences(inputs: str) -> list[str]:
    if inputs.count("[CONTEXT]") != 1:
        raise ValueError("expected exactly one context separator")
    source = inputs.split("[CONTEXT]", 1)[0].strip()
    markers = list(SOURCE_MARKER.finditer(source))
    if not markers or markers[0].start() != 0:
        raise ValueError("source must start with [0]")
    if [int(m.group(1)) for m in markers] != list(range(len(markers))):
        raise ValueError("source copy markers are not consecutive")
    return [source[m.end():markers[i + 1].start() if i + 1 < len(markers) else len(source)].strip()
            for i, m in enumerate(markers)]


def evidence_items(inputs: str) -> list[str]:
    if "[CONTEXT]" not in inputs:
        raise ValueError("missing evidence")
    return split_evidence(inputs.split("[CONTEXT]", 1)[1].strip())


def messages(inputs: str) -> list[dict[str, str]]:
    source_sentences(inputs)
    if not evidence_items(inputs):
        raise ValueError("no numbered evidence items")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": inputs.strip()}]


def validate_program(inputs: str, program: str) -> tuple[str | None, str]:
    """Validate structure before using a generative candidate; no gold access."""
    if not isinstance(program, str) or not program.strip() or len(program) > 12000:
        return None, "empty_or_long"
    program = program.strip()
    if program.startswith("```"):
        program = re.sub(r"^```(?:text)?\s*|\s*```$", "", program, flags=re.I).strip()
    if "[CONTEXT]" in program or "<|" in program:
        return None, "prompt_or_special_token_leak"
    try:
        sentences = source_sentences(inputs)
        items = evidence_items(inputs)
    except ValueError as error:
        return None, f"invalid_input:{error}"
    copies = [int(m.group(1)) for m in SOURCE_MARKER.finditer(program)]
    if copies != sorted(set(copies)) or any(i >= len(sentences) for i in copies):
        return None, "invalid_copy_order_or_index"
    # A literal year such as (2012) is article text, not an evidence marker.
    citations = [int(m.group(1)) for m in REFERENCE.finditer(program)
                 if int(m.group(1)) <= 100]
    if any(i >= len(items) or not items[i] for i in citations):
        return None, "invalid_evidence_reference"
    try:
        _, full = normalize_fruit(inputs, program)
    except (ValueError, IndexError):
        return None, "reconstruction_failed"
    if not full:
        return None, "empty_reconstruction"
    return full, "valid"


def copy_program(inputs: str) -> str:
    return " ".join(f"[{i}]" for i in range(len(source_sentences(inputs))))


def read_tfrecord(path: Path):
    """Read released processed TFRecords without requiring SeqIO/T5X."""
    from tfrecord import tfrecord_loader

    for item in tfrecord_loader(str(path), None):
        yield {"id": int(item["id"][0]) if "id" in item else None,
               "inputs": item["inputs"].decode("utf-8"),
               "targets": item["targets"].decode("utf-8")}


def require_train_shard(path: Path, allowed: range = range(8)) -> int:
    resolved = path.resolve()
    match = TRAIN_NAME.fullmatch(resolved.name)
    if not match or resolved.parent.name != "train":
        raise ValueError(f"not an official FRUIT train shard: {path}")
    index = int(match.group(1))
    if index not in allowed:
        raise ValueError(f"shard {index} reserved from generator training")
    return index


def require_gold_file(path: Path) -> None:
    resolved = path.resolve()
    if resolved.name != GOLD_NAME or resolved.parent.name != "gold_test":
        raise ValueError("expected official all-evidence gold_test TFRecord")


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
