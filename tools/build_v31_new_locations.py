"""Build the V31 DataHub Qwen new-location evaluation package."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
out = root.parent / "revproof_v31_new_locations.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for name in ("span_editor/evaluate_v31_new_locations.py",
                 "tests/__init__.py",
    "tests/test_evaluate_v31_new_locations.py",
                 "tools/run_v31_new_locations_datahub.sh"):
        archive.write(root / name, arcname=name)
print(out)
