"""Build a DataHub patch with code only, no datasets or model weights."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/repair_v41.py",
    "span_editor/collect_repair_v41.py",
    "span_editor/train_repair_v41.py",
    "span_editor/evaluate_repair_v41.py",
    "span_editor/focused_sentence_v36.py",
    "span_editor/table_alignment_v36.py",
    "span_editor/relation_gate_v36.py",
    "tests/__init__.py",
    "tests/test_repair_v41.py",
    "tools/run_v41_repair_datahub.sh",
    "research/v41_real_draft_repair.md",
)


def main():
    output = ROOT.parent / "revproof_v41_repair_datahub.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name in FILES:
            path = ROOT / name
            if name.endswith(".sh"):
                archive.writestr(name, path.read_bytes().replace(b"\r\n", b"\n"))
            else:
                archive.write(path, name)
    print(output)


if __name__ == "__main__":
    main()
