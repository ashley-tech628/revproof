"""Package the dev-validated 1536-token V42 gold inference policy."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/evaluate_gold_v42.py",
    "tools/run_v42_official_gold_datahub.sh",
    "research/v41_to_v42_full_edit_gold_benchmark.md",
)


def main():
    output = ROOT / "revproof_v42_gold_context1536_patch.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name in FILES:
            archive.write(ROOT / name, arcname=name)
    print(output)


if __name__ == "__main__":
    main()
