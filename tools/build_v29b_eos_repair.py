"""Package the EOS repair without overwriting the trained V29 parent."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
out = root.parent / "revproof_v29b_eos_repair.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for name in ("span_editor/train_t5gemma_v29b.py",
                 "span_editor/evaluate_t5gemma_v29.py",
                 "tests/__init__.py",
    "tests/test_t5gemma_v29b.py",
                 "tools/run_v29b_eos_repair_datahub.sh"):
        archive.write(root / name, arcname=name)
print(out)
