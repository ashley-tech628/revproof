"""Build the V30 DataHub locator-recall probe package."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
out = root.parent / "revproof_v30_locator_probe.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for name in ("span_editor/probe_locator_v30.py",
                 "tests/__init__.py",
    "tests/test_probe_locator_v30.py",
                 "tools/run_v30_locator_probe_datahub.sh"):
        archive.write(root / name, arcname=name)
print(out)
