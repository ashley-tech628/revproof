"""Audit V10-derived V2 training coverage before allocating GPU time."""
import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.full_edits_v10 import sha256
from span_editor.train_refine_v2 import short_window
from span_editor.window_v11 import choose_evidence, training_windows


def audit(train, v2_train, dev):
    def rows(path):
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    original = {r['id'] for r in rows(v2_train)}
    development = {r['id'] for r in rows(dev)}
    counts = Counter()
    articles = set()
    keys = set()
    for r in rows(train):
        if r.get('source_dataset') != 'FRUIT-WIKI-sentence-v10' or r.get('split') != 'train':
            raise ValueError('Expected V10 training rows')
        key = (r['id'], r['sentence_index'])
        if key in keys:
            raise ValueError(f'Duplicate edit: {key}')
        keys.add(key)
        if r['id'] in development:
            raise ValueError(f'Train/dev article overlap: {r["id"]}')
        articles.add(r['id'])
        counts['edits'] += 1
        counts['numeric'] += bool(r['numeric'])
        counts['original_v2_article_edits'] += r['id'] in original
        short = short_window(r['old'], r['replacement'])
        evidence = choose_evidence(r)
        if short is not None:
            counts['short_edits'] += 1
        if evidence is not None:
            counts['surface_supported_cited_edits'] += 1
        if short is not None and evidence is not None:
            counts['usable_short_edits'] += 1
            counts['usable_short_numeric'] += bool(r['numeric'])
            counts['usable_short_new_articles'] += r['id'] not in original
        windows = training_windows(r['old'], r['replacement'], 20)
        if len(windows) > 1:
            counts['expandable_edits'] += 1
    counts['articles'] = len(articles)
    return {'role': 'expanded_v2_data_audit', 'counts': dict(counts),
            'sha256': {str(p): sha256(p) for p in (train, v2_train, dev)},
            'warning': 'Surface overlap and silver references do not establish factual support.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True, type=Path)
    p.add_argument('--v2-train', required=True, type=Path)
    p.add_argument('--dev', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    result = audit(args.train, args.v2_train, args.dev)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
