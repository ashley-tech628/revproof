"""Build the small DataHub patch for transfer-only V36c CPU preflight."""

from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/train_sentence_v36.py",
    "span_editor/relation_gate_v36.py",
    "tests/__init__.py",
    "tests/test_relation_gate_v36.py",
    "tools/run_v36_sentence_datahub.sh",
    "research/v36c_transfer_pilot.md",
)


def main():
    output = ROOT.parent / "revproof_v36c_transfer_patch.zip"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == sorted(FILES)
    print(output)


if __name__ == "__main__":
    main()
