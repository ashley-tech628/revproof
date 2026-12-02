"""Build the self-contained V17 one-shard Colab pilot and notebook."""

import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent
WORK = OUT / "work"
V15 = Path.home() / "Downloads" / "revproof_v15_inputs.tgz"
V16 = Path.home() / "Downloads" / "revproof_v16_strict_review.tgz"


def cell(source, kind="code"):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def main():
    with tarfile.open(V15, "r:gz") as archive:
        dev = archive.extractfile("data/fruit/span_v2/span_dev_v2.jsonl").read()
        v2 = archive.extractfile("runs/span_v2_next100/predictions.jsonl").read()
    with tarfile.open(V16, "r:gz") as archive:
        v16 = archive.extractfile(
            "runs/locator_v16_colab_seen100_strict/predictions.jsonl").read()
        v16_summary = archive.extractfile(
            "runs/locator_v16_colab_seen100_strict/summary.json").read()
    data = {
        "data/fruit/span_v2/span_train_v2.jsonl":
            (WORK / "fruit_span_v2/span_train_v2.jsonl").read_bytes(),
        "data/fruit/span_v2/span_dev_v2.jsonl": dev,
        "data/fruit/sentence_v10/train.jsonl":
            (WORK / "fruit_v10_colab/train.jsonl").read_bytes(),
        "data/fruit/sentence_v10/dev.jsonl":
            (WORK / "fruit_v10_colab/dev.jsonl").read_bytes(),
        "runs/span_v2_next100/predictions.jsonl": v2,
        "runs/locator_v16_colab_seen100_strict/predictions.jsonl": v16,
        "runs/locator_v16_colab_seen100_strict/summary.json": v16_summary,
    }
    parsed = {name: [json.loads(line) for line in raw.splitlines() if line.strip()]
              for name, raw in data.items() if name.endswith(".jsonl")}
    train_ids = {x["id"] for name, rows in parsed.items()
                 if name.endswith("train.jsonl") or name.endswith("span_train_v2.jsonl")
                 for x in rows}
    dev_ids = {x["id"] for name, rows in parsed.items()
               if name.endswith("dev.jsonl") or name.endswith("span_dev_v2.jsonl")
               for x in rows}
    if train_ids & dev_ids:
        raise ValueError("train/dev article overlap")
    first100 = parsed["runs/span_v2_next100/predictions.jsonl"]
    strict = parsed["runs/locator_v16_colab_seen100_strict/predictions.jsonl"]
    dev_by_id = {x["id"]: x for x in parsed["data/fruit/span_v2/span_dev_v2.jsonl"]}
    if (len(first100) != 100 or len(strict) != 100 or
            len({x["id"] for x in first100}) != 100 or
            any(a["id"] != b["id"] or a["id"] not in dev_by_id or
                a["source"] != dev_by_id[a["id"]]["source"] or
                a["gold_full"] != dev_by_id[a["id"]]["gold"]
                for a, b in zip(first100, strict))):
        raise ValueError("V2, V16, and development articles are not paired")
    manifest = {"role": "v17_single_shard_colab_pilot",
                "train_articles": len(train_ids), "paired_dev_articles": 100,
                "source": "official FRUIT train shard 0 / dev shard 9 conversions",
                "sha256": {name: hashlib.sha256(raw).hexdigest()
                           for name, raw in data.items()},
                "warning": "One of nine training shards; previously inspected silver dev."}
    requirements = "transformers==4.57.6\naccelerate==1.15.0\npeft>=0.17,<0.19\nbitsandbytes>=0.47,<0.49\n"
    bundle = OUT / "revproof_focused_v17_colab_ready.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.glob("*.py")) + sorted((ROOT / "span_editor").glob("*.py")) + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "experiments").glob("*.py")):
            archive.write(path, "revproof/" + path.relative_to(ROOT).as_posix())
        archive.writestr("revproof/requirements-colab-v17.txt", requirements)
        archive.writestr("revproof/data/fruit/v17_input_manifest.json",
                         json.dumps(manifest, indent=2))
        for name, raw in data.items():
            archive.writestr("revproof/" + name, raw)

    helper = """import os, subprocess, sys
from pathlib import Path
os.chdir('/content/revproof')
os.environ['HF_HOME'] = '/content/hf_cache'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TRITON_DEFAULT_FP_FUSION'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def live(command, log_name):
    print('Running:', ' '.join(command), flush=True)
    with open('/content/' + log_name, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end='', flush=True)
            log.write(line); log.flush()
        code = proc.wait()
    if code:
        raise RuntimeError(f'Exit code {code}; inspect /content/{log_name}')
"""
    run = """live([sys.executable, '-u', '-m', 'span_editor.train_focused_v17',
      '--v2-train', 'data/fruit/span_v2/span_train_v2.jsonl',
      '--v2-dev', 'data/fruit/span_v2/span_dev_v2.jsonl',
      '--v10-train', 'data/fruit/sentence_v10/train.jsonl',
      '--v10-dev', 'data/fruit/sentence_v10/dev.jsonl',
      '--max-v2-rows', '500', '--max-v10-edits', '1000',
      '--output', 'runs/focused_v17_pilot'], 'v17_train.log')
"""
    base_eval = """live([sys.executable, '-u', '-m', 'span_editor.evaluate_focused_v17',
      '--data', 'data/fruit/span_v2/span_dev_v2.jsonl',
      '--v2-predictions', 'runs/span_v2_next100/predictions.jsonl',
      '--v16-predictions', 'runs/locator_v16_colab_seen100_strict/predictions.jsonl',
      '--max-rows', '20', '--oracle-only',
      '--output', 'runs/focused_v17_base_oracle20'], 'v17_base_oracle20.log')
print(Path('runs/focused_v17_base_oracle20/summary.json').read_text())
"""
    trained_eval = """live([sys.executable, '-u', '-m', 'span_editor.evaluate_focused_v17',
      '--data', 'data/fruit/span_v2/span_dev_v2.jsonl',
      '--v2-predictions', 'runs/span_v2_next100/predictions.jsonl',
      '--v16-predictions', 'runs/locator_v16_colab_seen100_strict/predictions.jsonl',
      '--adapter', 'runs/focused_v17_pilot/adapter',
      '--max-rows', '20', '--max-candidates', '4',
      '--output', 'runs/focused_v17_trained_seen20'], 'v17_trained_seen20.log')
print(Path('runs/focused_v17_trained_seen20/summary.json').read_text())
"""
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"colab": {"provenance": []},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"}},
                "cells": [
                    cell("# RevProof V17: evidence-bound generator pilot\n"
                         "Run top to bottom on a Colab GPU. This is a one-shard pilot; "
                         "base and trained models use the same oracle location prompt. "
                         "The trained model is also tested on V2/V16 predicted locations.\n", "markdown"),
                    cell("import torch\n"
                         "if not torch.cuda.is_available():\n"
                         "    raise RuntimeError('Choose Runtime > Change runtime type > T4 GPU')\n"
                         "print(torch.cuda.get_device_name(0))\n"),
                    cell("from google.colab import files\n"
                         "import os, zipfile\n"
                         "from pathlib import Path\n"
                         "uploaded = files.upload()\n"
                         "matches = [Path('/content') / name for name in uploaded\n"
                         "           if name.startswith('revproof_focused_v17_colab_ready') and name.endswith('.zip')]\n"
                         "if len(matches) != 1:\n"
                         "    raise FileNotFoundError('Upload revproof_focused_v17_colab_ready.zip')\n"
                         "with zipfile.ZipFile(matches[0]) as archive:\n"
                         "    if archive.testzip():\n"
                         "        raise ValueError('ZIP integrity check failed')\n"
                         "    archive.extractall('/content')\n"
                         "os.chdir('/content/revproof')\n"
                         "print('Ready:', matches[0].name)\n"),
                    cell("import hashlib, json, subprocess, sys\n"
                         "from pathlib import Path\n"
                         "manifest = json.loads(Path('data/fruit/v17_input_manifest.json').read_text())\n"
                         "for name, expected in manifest['sha256'].items():\n"
                         "    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name\n"
                         "print('Hashes and pairing verified:', manifest['train_articles'])\n"
                         "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r',\n"
                         "                'requirements-colab-v17.txt'], check=True)\n"
                         "subprocess.run([sys.executable, '-m', 'unittest',\n"
                         "                'tests.test_focused_v17', 'tests.test_locator_v16', '-q'], check=True)\n"),
                    cell(helper), cell(base_eval), cell(run), cell(trained_eval),
                    cell("import tarfile\n"
                         "from google.colab import files\n"
                         "from pathlib import Path\n"
                         "names = ['runs/focused_v17_base_oracle20/summary.json',\n"
                         "         'runs/focused_v17_base_oracle20/predictions.jsonl',\n"
                         "         'runs/focused_v17_pilot/protocol.json',\n"
                         "         'runs/focused_v17_pilot/train_metrics.json',\n"
                         "         'runs/focused_v17_trained_seen20/summary.json',\n"
                         "         'runs/focused_v17_trained_seen20/predictions.jsonl']\n"
                         "out = '/content/revproof_v17_seen20_review.tgz'\n"
                         "adapter = Path('runs/focused_v17_pilot/adapter')\n"
                         "assert (adapter / 'adapter_config.json').is_file(), 'Trained adapter missing'\n"
                         "with tarfile.open(out, 'w:gz') as archive:\n"
                         "    for name in names: archive.add(name)\n"
                         "    archive.add(adapter, arcname=str(adapter))\n"
                         "files.download(out)\n"),
                ]}
    notebook_path = OUT / "revproof_focused_v17_colab_ready.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False),
                             encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(bundle, bundle.stat().st_size)
    print(notebook_path, notebook_path.stat().st_size)


if __name__ == "__main__":
    main()
