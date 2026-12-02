"""Package the CPU-only frozen V29b failure audit."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
out = root.parent / "revproof_v29b_failure_audit.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for name in ("span_editor/audit_v29b_failures.py",
                 "tests/__init__.py",
    "tests/test_audit_v29b_failures.py",
                 "tools/run_v29b_failure_audit_datahub.sh"):
        archive.write(root / name, arcname=name)
print(out)
