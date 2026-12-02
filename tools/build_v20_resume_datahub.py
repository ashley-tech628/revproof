"""Package the V20 interruption recovery patch for DataHub."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/train_model_swap_v20.py",
    "tools/recover_v20_model_datahub.sh",
)


def main():
    output = ROOT.parent / "revproof_v20_resume_datahub_patch.zip"
    manifest = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                for name in FILES}
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        for name in FILES:
            bundle.write(ROOT / name, name)
        bundle.writestr("research/v20_resume_patch_manifest.json",
                        json.dumps({"files_sha256": manifest}, indent=2))
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None
    print(output, output.stat().st_size)


if __name__ == "__main__":
    main()
