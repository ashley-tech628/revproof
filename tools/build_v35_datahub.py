"""Package V35 DataHub delta without training data or model weights."""

from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "revproof_v35_fact_plan_and_30b_pilot.zip"
FILES = (
    "span_editor/audit_fact_plan_v35.py",
    "span_editor/evaluate_model_ceiling_v35.py",
    "tests/__init__.py",
    "tests/test_v35_fact_plan.py",
    "tests/test_v35_model_ceiling.py",
    "tools/run_v35_fact_audit_datahub.sh",
    "tools/run_v35_model_ceiling_datahub.sh",
    "research/v35_pilot_datahub.md",
    "research/v34_to_v35_qualitative_gain_plan.md",
)


def main():
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(OUTPUT) as archive:
        if sorted(archive.namelist()) != sorted(FILES) or archive.testzip():
            raise ValueError("V35 archive verification failed")
    print(f"Created {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
