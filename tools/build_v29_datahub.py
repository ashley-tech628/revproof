"""Build the small DataHub transfer package for the V29 T5Gemma pilot."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "revproof_v29_t5gemma_datahub.zip"
FILES = [
    "span_editor/train_t5gemma_v29.py",
    "span_editor/evaluate_t5gemma_v29.py",
    "span_editor/fusion_v27.py",
    "tests/__init__.py",
    "tests/test_t5gemma_v29.py",
    "tools/run_v29_t5gemma_datahub.sh",
    "research/v29_t5gemma_pilot.md",
]


def main():
    with ZipFile(OUT, "w", ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, arcname=name)
    print(f"{OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
