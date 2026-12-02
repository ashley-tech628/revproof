"""Package the checkpoint development probe as a small DataHub patch."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/probe_checkpoint_v42.py",
    "tools/run_v42_checkpoint_probe_datahub.sh",
    "tests/__init__.py",
    "tests/test_checkpoint_probe_v42.py",
)


def main():
    output = ROOT / "revproof_v42_context_probe_patch.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name in FILES:
            archive.write(ROOT / name, arcname=name)
    print(output)


if __name__ == "__main__":
    main()
