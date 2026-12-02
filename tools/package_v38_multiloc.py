"""Build a reproducible DataHub upload containing the V38 pilot."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/select_multiloc_v38.py",
    "span_editor/evaluate_multiloc_v38.py",
    "tests/__init__.py",
    "tests/test_multiloc_v38.py",
    "tools/run_v38_multiloc_datahub.sh",
    "research/v38_multiloc_pilot.md",
)


def main():
    output = ROOT.parent / "revproof_v38_multiloc_datahub.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for relative in FILES:
            path = ROOT / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, relative)
    print(output)


if __name__ == "__main__":
    main()
