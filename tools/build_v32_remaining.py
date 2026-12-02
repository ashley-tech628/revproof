"""Package V32 code for the user's DataHub checkout."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


root = Path(__file__).resolve().parents[1]
out = root.parent / "revproof_v32_remaining.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for name in ("span_editor/evaluate_v32_remaining.py",
                 "tests/__init__.py",
    "tests/test_evaluate_v32_remaining.py",
                 "tools/run_v32_remaining_datahub.sh"):
        archive.write(root / name, arcname=name)
print(out)
