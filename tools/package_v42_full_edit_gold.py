"""Create the small DataHub patch archive for V42."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "span_editor/full_edit_v42.py",
    "span_editor/train_full_edit_v42.py",
    "span_editor/prepare_gold_v42.py",
    "span_editor/evaluate_gold_v42.py",
    "span_editor/score_gold_v42.py",
    "span_editor/local_expert_v42.py",
    "span_editor/fuse_experts_v42.py",
    "tests/__init__.py",
    "tests/test_full_edit_v42.py",
    "tools/run_v42_official_gold_datahub.sh",
    "research/v41_to_v42_full_edit_gold_benchmark.md",
]


def main():
    out = ROOT / "revproof_v42_full_edit_gold_datahub.zip"
    with ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name in FILES:
            path = ROOT / name
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, arcname=name)
    print(f"Created {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
