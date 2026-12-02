"""Package V33 continuation training and paired evaluation for DataHub."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


root = Path(__file__).resolve().parents[1]
out = root.parent / "revproof_v33_supported_datahub.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for name in ("span_editor/train_supported_v33.py",
                 "span_editor/evaluate_supported_v33.py",
                 "tests/__init__.py",
    "tests/test_supported_v33.py",
                 "tools/run_v33_supported_datahub.sh",
                 "research/v33_supported_continuation.md"):
        archive.write(root / name, arcname=name)
print(out)
