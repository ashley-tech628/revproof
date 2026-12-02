"""Package the V29 raw-generation diagnostic for DataHub."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
out = root.parent / "revproof_v29_diagnostic_patch.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for name in ("span_editor/diagnose_t5gemma_v29.py",
                 "tools/run_v29_diagnose_datahub.sh"):
        archive.write(root / name, arcname=name)
print(out)
