"""Build the minimal DataHub patch after the first V36 training audit."""

from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/relation_gate_v36.py",
    "span_editor/train_sentence_v36.py",
    "tests/__init__.py",
    "tests/test_relation_gate_v36.py",
    "tools/run_v36_sentence_datahub.sh",
    "research/v36_train_audit_decision.md",
)


def main():
    out = ROOT.parent / "revproof_v36b_relation_gate_patch.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, name)
    print(out)
    with zipfile.ZipFile(out) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == sorted(FILES)


if __name__ == "__main__":
    main()
