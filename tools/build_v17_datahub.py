"""Package V17 DataHub code and paired V16 probe predictions."""

import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path.home() / "Downloads" / "revproof_v16_strict_review.tgz"
FILES = [
    "span_editor/focused_v17.py",
    "span_editor/train_focused_v17.py",
    "span_editor/evaluate_focused_v17.py",
    "span_editor/locator_v16.py",
    "span_editor/train_locator_v16.py",
    "tests/__init__.py",
    "tests/test_focused_v17.py",
    "tests/test_locator_v16.py",
    "tools/run_v17_datahub.sh",
]


def main():
    with tarfile.open(ARCHIVE, "r:gz") as source:
        prefix = "runs/locator_v16_colab_seen100_strict/"
        predictions = source.extractfile(prefix + "predictions.jsonl").read()
        summary = source.extractfile(prefix + "summary.json").read()
    rows = [json.loads(line) for line in predictions.splitlines()]
    if len(rows) != 100 or len({x["id"] for x in rows}) != 100:
        raise ValueError("V16 strict predictions are not 100 unique articles")
    out = ROOT.parent / "revproof_v17_datahub_5k_patch.zip"
    with ZipFile(out, "w", ZIP_DEFLATED) as bundle:
        for name in FILES:
            bundle.write(ROOT / name, name)
        bundle.writestr(prefix + "predictions.jsonl", predictions)
        bundle.writestr(prefix + "summary.json", summary)
        bundle.writestr("research/v17_datahub_patch_manifest.json",
                        json.dumps({"role": "v17_datahub_5k_pilot_patch",
                                    "v16_predictions_sha256": hashlib.sha256(predictions).hexdigest(),
                                    "paired_dev_sha256": "2f936e89ae8e998d65d0cbc2ea97dad5aaf4693d7b58021cfc181fa9aa7cb09e",
                                    "source": "user-supplied Colab V16 strict probe"}, indent=2))
    with ZipFile(out) as bundle:
        assert bundle.testzip() is None
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
