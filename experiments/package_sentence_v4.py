"""Package the v4 code and frozen-ID manifest for upload to DataHub."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    names = ["README.md", "research/README.md", "results/README.md",
             "research/datahub_sentence_editor_v4.md",
             "results/span_v1_fresh_dev/summary.json",
             "results/span_v2_frozen_dev/next_dev_100_v3_frozen.json",
             "results/span_v3_seen_probe/ANALYSIS.md",
             "fruit_data.py", "fruit_local.py", "fruit_span.py",
             "evaluate_fruit_gate.py", "tests/__init__.py", "tests/test_span_editor_v4.py"]
    names.extend(p.relative_to(root).as_posix() for p in
                 sorted((root / "span_editor").glob("*.py")))
    checks = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in names}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(root / name, arcname=name)
        archive.writestr("SENTENCE_EDITOR_V4_MANIFEST.json",
                         json.dumps({"role": "code_only_v4_datahub_package",
                                     "files_sha256": checks}, indent=2))
    with ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise ValueError("zip integrity failure")
    print(json.dumps({"path": str(args.output.resolve()), "files": len(names),
                      "zip_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()},
                     indent=2))


if __name__ == "__main__":
    main()
