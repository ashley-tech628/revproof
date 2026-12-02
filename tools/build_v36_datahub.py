"""Build a small upload patch without datasets, models, or private files."""

from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "span_editor/table_alignment_v36.py",
    "span_editor/focused_sentence_v36.py",
    "span_editor/train_sentence_v36.py",
    "span_editor/evaluate_sentence_v36.py",
    "tests/__init__.py",
    "tests/test_table_alignment_v36.py",
    "tests/test_sentence_v36.py",
    "tools/run_v36_sentence_datahub.sh",
    "research/v35_review_and_v36_decision.md",
    "research/v36_architecture_literature.md",
    "research/v36_datahub_run.md",
]


def main():
    target = ROOT.parent / "revproof_v36_sentence_datahub.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in FILES:
            source = ROOT / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            archive.write(source, arcname=relative)
    print(target)


if __name__ == "__main__":
    main()
