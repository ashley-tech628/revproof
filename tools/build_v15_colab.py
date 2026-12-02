"""Build a source-only Colab bundle and a runnable pilot notebook."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent


def cell(source, kind="code"):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def main():
    requirements = ROOT / "requirements-colab-v15.txt"
    requirements.write_text(
        "transformers==4.57.6\naccelerate==1.15.0\n"
        "bitsandbytes==0.50.2\n", encoding="utf-8")
    files = sorted(ROOT.glob("*.py")) + sorted((ROOT / "span_editor").glob("*.py")) + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "experiments").glob("*.py"))
    files += [requirements, ROOT / "research" / "colab_open_span_v15.md"]
    bundle = OUT / "revproof_v15_colab_code.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, "revproof/" + path.relative_to(ROOT).as_posix())
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"colab": {"provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            cell("# RevProof V15: open-span editor\n"
                 "Run on a Colab GPU. Upload the code ZIP and the small input archive "
                 "from DataHub. This pilot evaluates 20 previously inspected rows.\n",
                 "markdown"),
            cell("import torch\n"
                 "if not torch.cuda.is_available():\n"
                 "    raise RuntimeError('Choose Runtime > Change runtime type > GPU')\n"
                 "free, total = torch.cuda.mem_get_info()\n"
                 "print(torch.cuda.get_device_name(0), f'{free/2**30:.1f}/{total/2**30:.1f} GiB free/total')\n"),
            cell("from google.colab import files\n"
                 "uploaded = files.upload()\n"
                 "required = {'revproof_v15_colab_code.zip', 'revproof_v15_inputs.tgz'}\n"
                 "if not required.issubset(uploaded):\n"
                 "    raise FileNotFoundError(f'Upload both files: {required - set(uploaded)}')\n"
                 "import os, shutil, tarfile, zipfile\n"
                 "from pathlib import Path\n"
                 "with zipfile.ZipFile('/content/revproof_v15_colab_code.zip') as archive:\n"
                 "    archive.extractall('/content')\n"
                 "with tarfile.open('/content/revproof_v15_inputs.tgz', 'r:gz') as archive:\n"
                 "    for name in ('data/fruit/span_v2/span_dev_v2.jsonl', "
                 "'runs/span_v2_next100/predictions.jsonl'):\n"
                 "        target = Path('/content/revproof') / name\n"
                 "        target.parent.mkdir(parents=True, exist_ok=True)\n"
                 "        with archive.extractfile(name) as src, target.open('wb') as dst:\n"
                 "            shutil.copyfileobj(src, dst)\n"
                 "os.chdir('/content/revproof')\n"
                 "assert Path('data/fruit/span_v2/span_dev_v2.jsonl').is_file()\n"
                 "assert Path('runs/span_v2_next100/predictions.jsonl').is_file()\n"
                 "print('Code and paired inputs ready')\n"),
            cell("import subprocess\n"
                 "subprocess.run(['python', '-m', 'pip', 'install', '-q', '-r', "
                 "'requirements-colab-v15.txt'], check=True)\n"
                 "subprocess.run(['python', '-m', 'unittest', 'tests.test_open_span_v15', "
                 "'-q'], check=True)\n"),
            cell("import os, subprocess\n"
                 "os.environ['HF_HOME'] = '/content/hf_cache'\n"
                 "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n"
                 "os.environ['TRITON_DEFAULT_FP_FUSION'] = '1'\n"
                 "command = ['python', '-u', '-m', 'span_editor.evaluate_open_span_v15',\n"
                 "           '--data', 'data/fruit/span_v2/span_dev_v2.jsonl',\n"
                 "           '--v2-predictions', 'runs/span_v2_next100/predictions.jsonl',\n"
                 "           '--max-rows', '20', '--max-candidates', '4',\n"
                 "           '--output', 'runs/qwen14_open_span_v15_seen20']\n"
                 "with open('/content/v15_live.log', 'a', encoding='utf-8') as log:\n"
                 "    process = subprocess.Popen(command, stdout=subprocess.PIPE, "
                 "stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                 "    for line in process.stdout:\n"
                 "        print(line, end='', flush=True)\n"
                 "        log.write(line)\n"
                 "        log.flush()\n"
                 "    code = process.wait()\n"
                 "if code:\n"
                 "    raise RuntimeError(f'V15 evaluation exited with code {code}; "
                 "see /content/v15_live.log')\n"
                 "from pathlib import Path\n"
                 "print(Path('runs/qwen14_open_span_v15_seen20/summary.json').read_text())\n"),
            cell("import tarfile\n"
                 "from google.colab import files\n"
                 "base = 'runs/qwen14_open_span_v15_seen20'\n"
                 "with tarfile.open('/content/revproof_v15_seen20_review.tgz', 'w:gz') as archive:\n"
                 "    for name in ('summary.json', 'predictions.jsonl', 'manual_review.csv', 'protocol.json'):\n"
                 "        archive.add(f'{base}/{name}')\n"
                 "files.download('/content/revproof_v15_seen20_review.tgz')\n")
        ]}
    notebook_path = OUT / "revproof_v15_colab.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print(bundle, bundle.stat().st_size)
    print(notebook_path, notebook_path.stat().st_size)


if __name__ == "__main__":
    main()
