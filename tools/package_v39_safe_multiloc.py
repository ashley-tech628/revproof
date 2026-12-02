"""Build the V39 DataHub confirmation upload."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/safe_select_v39.py",
    "span_editor/evaluate_safe_multiloc_v39.py",
    "span_editor/select_multiloc_v38.py",
    "span_editor/evidence_plan_v37.py",
    "span_editor/table_alignment_v36.py",
    "span_editor/relation_gate_v36.py",
    "tests/__init__.py",
    "tests/test_safe_multiloc_v39.py",
    "tests/test_multiloc_v38.py",
    "tools/run_v39_safe_multiloc_datahub.sh",
    "research/v38_review_and_v39_decision.md",
)


def main():
    output = ROOT.parent / "revproof_v39_safe_multiloc_datahub.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for relative in FILES:
            path = ROOT / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, relative)
    print(output)


if __name__ == "__main__":
    main()
