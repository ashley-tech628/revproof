"""Build the small V19 code patch; training data stays on DataHub."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/focused_v19.py",
    "span_editor/train_focused_v19.py",
    "span_editor/evaluate_focused_v17.py",
    "tests/__init__.py",
    "tests/test_focused_v19.py",
    "tools/run_v19_boundary_datahub.sh",
    "tools/probe_v19_coverage.py",
    "research/v18_to_v19_research_decision.md",
)


def main():
    output = ROOT.parent / "revproof_v19_boundary_datahub_patch.zip"
    manifest = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                for name in FILES}
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        for name in FILES:
            bundle.write(ROOT / name, name)
        bundle.writestr("research/v19_patch_manifest.json",
                        json.dumps({"files_sha256": manifest}, indent=2))
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None
    print(output, output.stat().st_size)


if __name__ == "__main__":
    main()
