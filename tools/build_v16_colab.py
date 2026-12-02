"""Build a single-file Colab pilot from the locally verified FRUIT shards."""

import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
OUT = ROOT.parent
V15_INPUTS = Path.home() / "Downloads" / "revproof_v15_inputs.tgz"
V2_TRAIN = WORK / "fruit_span_v2" / "span_train_v2.jsonl"
V10_TRAIN = WORK / "fruit_v10_colab" / "train.jsonl"
V10_DEV = WORK / "fruit_v10_colab" / "dev.jsonl"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cell(source, kind="code"):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def main():
    with tarfile.open(V15_INPUTS, "r:gz") as archive:
        v2_dev = archive.extractfile("data/fruit/span_v2/span_dev_v2.jsonl").read()
        v2_predictions = archive.extractfile(
            "runs/span_v2_next100/predictions.jsonl").read()
    data = {
        "data/fruit/span_v2/span_train_v2.jsonl": V2_TRAIN.read_bytes(),
        "data/fruit/span_v2/span_dev_v2.jsonl": v2_dev,
        "data/fruit/sentence_v10/train.jsonl": V10_TRAIN.read_bytes(),
        "data/fruit/sentence_v10/dev.jsonl": V10_DEV.read_bytes(),
        "runs/span_v2_next100/predictions.jsonl": v2_predictions,
    }
    ids = {}
    for name, raw in data.items():
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if name.endswith("predictions.jsonl"):
            pred = rows
        else:
            ids[name] = {row["id"] for row in rows}
    v2_train = ids["data/fruit/span_v2/span_train_v2.jsonl"]
    v2_dev_ids = ids["data/fruit/span_v2/span_dev_v2.jsonl"]
    v10_train = ids["data/fruit/sentence_v10/train.jsonl"]
    v10_dev_ids = ids["data/fruit/sentence_v10/dev.jsonl"]
    if (v2_train | v10_train) & (v2_dev_ids | v10_dev_ids):
        raise ValueError("article ID leakage across training and dev")
    dev = {row["id"]: row for row in map(json.loads, v2_dev.splitlines())}
    if not pred or any(row["id"] not in dev or
                           row["source"] != dev[row["id"]]["source"] or
                           row["gold_full"] != dev[row["id"]]["gold"]
                           for row in pred):
        raise ValueError("V2 prediction and development rows do not match")
    manifest = {
        "role": "v16_single_shard_colab_pilot",
        "source": "official FRUIT train_00000 and dev_00009 conversions; V2 paired predictions",
        "counts": {"v2_train": len(v2_train), "v10_train_edits":
                   len(data["data/fruit/sentence_v10/train.jsonl"].splitlines()),
                   "v10_dev_edits":
                   len(data["data/fruit/sentence_v10/dev.jsonl"].splitlines()),
                   "paired_predictions": len(pred)},
        "sha256": {name: digest(raw) for name, raw in data.items()},
        "warning": "Pilot uses one of nine training shards, not the full expanded corpus."
    }
    requirements = "transformers==4.57.6\naccelerate==1.15.0\n"
    bundle = OUT / "revproof_locator_v16_colab_ready.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.glob("*.py")) + sorted((ROOT / "span_editor").glob("*.py")) + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "experiments").glob("*.py")):
            archive.write(path, "revproof/" + path.relative_to(ROOT).as_posix())
        archive.writestr("revproof/requirements-colab-v16.txt", requirements)
        archive.writestr("revproof/data/fruit/v16_input_manifest.json",
                         json.dumps(manifest, indent=2))
        for name, raw in data.items():
            archive.writestr("revproof/" + name, raw)
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"colab": {"provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            cell("# RevProof V16: train and probe the evidence-conditioned locator\n"
                 "This pilot uses one official FRUIT training shard and paired V2 development "
                 "predictions. It trains a small QA model, then measures edit-location reachability "
                 "on 100 development articles. Select a GPU runtime before running.\n", "markdown"),
            cell("import torch\n"
                 "if not torch.cuda.is_available():\n"
                 "    raise RuntimeError('Choose Runtime > Change runtime type > GPU')\n"
                 "free, total = torch.cuda.mem_get_info()\n"
                 "print(torch.cuda.get_device_name(0), "
                 "f'{free/2**30:.1f}/{total/2**30:.1f} GiB free/total')\n"),
            cell("from google.colab import files\n"
                 "from pathlib import Path\n"
                 "import os, zipfile\n"
                 "uploaded = files.upload()\n"
                 "bundles = [Path('/content') / name for name in uploaded "
                 "if name.startswith('revproof_locator_v16_colab_ready') and name.endswith('.zip')]\n"
                 "if len(bundles) != 1:\n"
                 "    raise FileNotFoundError('Upload only revproof_locator_v16_colab_ready.zip')\n"
                 "with zipfile.ZipFile(bundles[0]) as archive:\n"
                 "    if archive.testzip() is not None:\n"
                 "        raise ValueError('ZIP integrity check failed')\n"
                 "    archive.extractall('/content')\n"
                 "os.chdir('/content/revproof')\n"
                 "print('Code and data ready:', bundles[0].name)\n"),
            cell("import json, hashlib, subprocess, sys\n"
                 "from pathlib import Path\n"
                 "manifest = json.loads(Path('data/fruit/v16_input_manifest.json').read_text())\n"
                 "for name, expected in manifest['sha256'].items():\n"
                 "    actual = hashlib.sha256(Path(name).read_bytes()).hexdigest()\n"
                 "    assert actual == expected, name\n"
                 "print('Input hashes verified:', manifest['counts'])\n"
                 "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', "
                 "'requirements-colab-v16.txt'], check=True)\n"
                 "subprocess.run([sys.executable, '-m', 'unittest', "
                 "'tests.test_locator_v16', 'tests.test_span_editor_v2', 'tests.test_v2_augmentation', '-q'], "
                 "check=True)\n"),
            cell("import os, subprocess, sys\n"
                 "os.environ['HF_HOME'] = '/content/hf_cache'\n"
                 "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n"
                 "train = [sys.executable, '-u', '-m', 'span_editor.train_locator_v16',\n"
                 "         '--v2-train', 'data/fruit/span_v2/span_train_v2.jsonl',\n"
                 "         '--v2-dev', 'data/fruit/span_v2/span_dev_v2.jsonl',\n"
                 "         '--v10-train', 'data/fruit/sentence_v10/train.jsonl',\n"
                 "         '--v10-dev', 'data/fruit/sentence_v10/dev.jsonl',\n"
                 "         '--max-v2-rows', '2000', '--max-v10-edits', '2000',\n"
                 "         '--output', 'runs/locator_v16_colab_pilot']\n"
                 "print('Training V16 locator; progress appears below.', flush=True)\n"
                 "with open('/content/v16_train.log', 'w', encoding='utf-8') as log:\n"
                 "    proc = subprocess.Popen(train, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, "
                 "text=True, bufsize=1)\n"
                 "    for line in proc.stdout:\n"
                 "        print(line, end='', flush=True)\n"
                 "        log.write(line); log.flush()\n"
                 "    code = proc.wait()\n"
                 "if code:\n"
                 "    raise RuntimeError(f'Training failed ({code}); see /content/v16_train.log')\n"),
            cell("import subprocess, sys\n"
                 "probe = [sys.executable, '-u', '-m', 'span_editor.probe_locator_v16',\n"
                 "         '--data', 'data/fruit/span_v2/span_dev_v2.jsonl',\n"
                 "         '--v2-predictions', 'runs/span_v2_next100/predictions.jsonl',\n"
                 "         '--model-dir', 'runs/locator_v16_colab_pilot/model',\n"
                 "         '--max-rows', '100', '--max-pairs', '6', '--max-candidates', '8',\n"
                 "         '--output', 'runs/locator_v16_colab_seen100']\n"
                 "print('Probing 100 paired development articles.', flush=True)\n"
                 "with open('/content/v16_probe.log', 'w', encoding='utf-8') as log:\n"
                 "    proc = subprocess.Popen(probe, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, "
                 "text=True, bufsize=1)\n"
                 "    for line in proc.stdout:\n"
                 "        print(line, end='', flush=True)\n"
                 "        log.write(line); log.flush()\n"
                 "    code = proc.wait()\n"
                 "if code:\n"
                 "    raise RuntimeError(f'Probe failed ({code}); see /content/v16_probe.log')\n"
                 "print(Path('runs/locator_v16_colab_seen100/summary.json').read_text())\n"),
            cell("import tarfile\n"
                 "from google.colab import files\n"
                 "names = [\n"
                 "    'runs/locator_v16_colab_pilot/protocol.json',\n"
                 "    'runs/locator_v16_colab_pilot/train_metrics.json',\n"
                 "    'runs/locator_v16_colab_seen100/summary.json',\n"
                 "    'runs/locator_v16_colab_seen100/predictions.jsonl',\n"
                 "]\n"
                 "out = '/content/revproof_locator_v16_colab_review.tgz'\n"
                 "with tarfile.open(out, 'w:gz') as archive:\n"
                 "    for name in names:\n"
                 "        archive.add(name)\n"
                 "files.download(out)\n"),
        ]}
    notebook_path = OUT / "revproof_locator_v16_colab_ready.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(bundle, bundle.stat().st_size)
    print(notebook_path, notebook_path.stat().st_size)


if __name__ == "__main__":
    main()
