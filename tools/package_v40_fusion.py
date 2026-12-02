"""Package the V40 patch for the DataHub checkout without model weights/data."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/fusion_v40.py",
    "span_editor/evidence_plan_v37.py",
    "span_editor/table_alignment_v36.py",
    "span_editor/relation_gate_v36.py",
    "span_editor/collect_fusion_v40.py",
    "span_editor/rank_fusion_v40.py",
    "tests/__init__.py",
    "tests/test_fusion_v40.py",
    "tools/run_v40_fusion_datahub.sh",
    "research/v40_fusion_pilot.md",
)


def main():
    output = ROOT.parent / "revproof_v40_fusion_datahub.zip"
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
