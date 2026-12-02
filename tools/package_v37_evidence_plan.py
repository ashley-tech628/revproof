"""Build the DataHub upload from V37 source files."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/evidence_plan_v37.py",
    "span_editor/evaluate_evidence_plan_v37.py",
    "span_editor/table_alignment_v36.py",
    "span_editor/relation_gate_v36.py",
    "tests/__init__.py",
    "tests/test_evidence_plan_v37.py",
    "tools/run_v37_evidence_plan_datahub.sh",
    "research/v37_evidence_plan_pilot.md",
)


def main():
    output = ROOT.parent / "revproof_v37_evidence_plan_datahub.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for relative in FILES:
            path = ROOT / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, relative)
    print(output)


if __name__ == "__main__":
    main()
