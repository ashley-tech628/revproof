"""Combine the user's paired FRUIT inputs with the V15 Colab source bundle."""

import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent
DEV = "data/fruit/span_v2/span_dev_v2.jsonl"
PRED = "runs/span_v2_next100/predictions.jsonl"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: build_v15_colab_ready.py INPUTS.tgz")
    with tarfile.open(sys.argv[1], "r:gz") as archive:
        raw_dev = archive.extractfile(DEV).read()
        raw_pred = archive.extractfile(PRED).read()
    dev = {item["id"]: item for item in
           (json.loads(line) for line in raw_dev.splitlines())}
    pred = [json.loads(line) for line in raw_pred.splitlines()]
    if not pred or len(pred) != len({item["id"] for item in pred}):
        raise ValueError("empty or duplicate V2 predictions")
    if any(item["id"] not in dev or item["source"] != dev[item["id"]]["source"]
           or item["gold_full"] != dev[item["id"]]["gold"] for item in pred):
        raise ValueError("development rows and V2 predictions are not paired")
    ready_zip = OUT / "revproof_v15_colab_ready.zip"
    with ZipFile(OUT / "revproof_v15_colab_code.zip") as source, ZipFile(
            ready_zip, "w", ZIP_DEFLATED) as destination:
        for name in source.namelist():
            destination.writestr(name, source.read(name))
        destination.writestr("revproof/" + DEV, raw_dev)
        destination.writestr("revproof/" + PRED, raw_pred)
    notebook = json.loads((OUT / "revproof_v15_colab.ipynb").read_text(
        encoding="utf-8"))
    notebook["cells"][0]["source"] = [
        "# RevProof V15: open-span editor\n",
        "Run on a Colab GPU. Upload the combined ready ZIP when prompted. "
        "This pilot evaluates 20 previously inspected rows.\n"]
    upload_cell = (
        "from google.colab import files\n"
        "import os, zipfile\n"
        "from pathlib import Path\n"
        "bundles = list(Path('/content').glob('revproof_v15_colab_ready*.zip'))\n"
        "if not bundles:\n"
        "    files.upload()\n"
        "    bundles = list(Path('/content').glob('revproof_v15_colab_ready*.zip'))\n"
        "if not bundles:\n"
        "    raise FileNotFoundError('Upload revproof_v15_colab_ready.zip')\n"
        "bundle = max(bundles, key=lambda path: path.stat().st_mtime)\n"
        "print('Using', bundle)\n"
        "with zipfile.ZipFile(bundle) as archive:\n"
        "    archive.extractall('/content')\n"
        "os.chdir('/content/revproof')\n"
        "assert Path('data/fruit/span_v2/span_dev_v2.jsonl').is_file()\n"
        "assert Path('runs/span_v2_next100/predictions.jsonl').is_file()\n"
        "print('Code and paired inputs ready')\n")
    notebook["cells"][2]["source"] = upload_cell.splitlines(True)
    ready_notebook = OUT / "revproof_v15_colab_ready.ipynb"
    ready_notebook.write_text(json.dumps(notebook, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"paired {len(pred)} predictions with {len(dev)} development rows")
    print(ready_zip, ready_zip.stat().st_size)
    print(ready_notebook, ready_notebook.stat().st_size)


if __name__ == "__main__":
    main()
