"""Recover a complete v4 selector checkpoint from a quota-failed workspace save."""

import argparse
import json
from pathlib import Path
import re
import shutil

from span_editor.train_selector_v4 import complete_checkpoint, latest_checkpoint


_CHECKPOINT = re.compile(r"checkpoint-\d+")


def recover(source, scratch):
    source = Path(source)
    scratch = Path(scratch)
    if source.resolve() == scratch.resolve():
        raise ValueError("source and scratch must differ")
    scratch.mkdir(parents=True, exist_ok=True)
    workspace = [p for p in source.glob("checkpoint-*")
                 if p.is_dir() and _CHECKPOINT.fullmatch(p.name)]
    best = latest_checkpoint(source, scratch)
    moved = None
    if best is not None and best.parent.resolve() == source.resolve():
        target = scratch / best.name
        if target.exists():
            if not complete_checkpoint(target):
                shutil.rmtree(target)
        if not target.exists():
            shutil.move(str(best), str(target))
            moved = str(target)
        if not complete_checkpoint(target):
            raise ValueError("moved checkpoint is incomplete")
    removed = []
    for path in workspace:
        if path.exists():
            shutil.rmtree(path)
            removed.append(str(path))
    selected = latest_checkpoint(scratch)
    return {"recovered_checkpoint": str(selected) if selected else None,
            "moved": moved, "removed_workspace_checkpoints": removed,
            "restart_from_zero": selected is None}


def inspect_protocol(path, fold):
    if not path.exists():
        return None
    try:
        protocol = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        backup = path.with_name(path.name + ".quota_failed")
        if backup.exists():
            raise ValueError(f"refusing to overwrite {backup}")
        path.replace(backup)
        return str(backup)
    if (protocol.get("role") != "crossfit_sentence_evidence_selector_v4" or
            fold >= protocol["folds"]):
        raise ValueError("wrong selector run or fold")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector-run", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path,
                        default=Path("/tmp/revproof_selector_v4_state"))
    parser.add_argument("--fold", type=int, required=True)
    args = parser.parse_args()
    if args.fold < 0:
        parser.error("fold must be nonnegative")
    protocol_file = args.selector_run / "protocol.json"
    try:
        damaged_protocol_backup = inspect_protocol(protocol_file, args.fold)
    except ValueError as error:
        parser.error(str(error))
    scratch = args.scratch_root.resolve()
    if not scratch.is_relative_to(Path("/tmp").resolve()):
        parser.error("scratch root must be under /tmp")
    source = args.selector_run / f"fold_{args.fold}" / "trainer_state"
    target = scratch / f"fold_{args.fold}" / "trainer_state"
    report = recover(source, target)
    report["damaged_protocol_backup"] = damaged_protocol_backup
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
