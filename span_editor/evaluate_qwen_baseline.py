"""Zero-shot Qwen baseline on saved V2 development inputs; no gold in prompts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from span_editor.evaluate import edit_content_f1, reconstruct_at
from span_editor.evaluate_v2 import inference_view
from span_editor.common import sha256
from span_editor.v2_data import load

MODEL = 'Qwen/Qwen3-8B'


def build_prompt(source, prior, mode):
    pairs = prior['ranked_pairs'][:6]
    evidence_ids = list(dict.fromkeys(p['evidence_id'] for p in pairs))
    if not evidence_ids or any(i < 0 or i >= len(source['evidence_items']) for i in evidence_ids):
        raise ValueError('invalid predicted evidence IDs')
    if mode == 'predicted_sentence':
        indices = list(dict.fromkeys(p['sentence_index'] for p in pairs))
    elif mode == 'all_sentences':
        indices = list(range(len(source['source_sentences'])))
    else:
        raise ValueError('invalid mode')
    if not indices or any(i < 0 or i >= len(source['source_sentences']) for i in indices):
        raise ValueError('invalid sentence IDs')
    sentences = '\n'.join(f'[{i}] {source["source_sentences"][i]}' for i in indices)
    evidence = '\n'.join(f'[{i}] {source["evidence_items"][i]}' for i in evidence_ids)
    return ('Update one outdated sentence using the evidence. Preserve all other facts in the sentence, '
            'including names, dates, and qualifications. Do not add facts unsupported by the evidence. '
            'Return only a JSON object with integer "sentence_index" and string "sentence" containing '
            'the entire revised sentence. If no update is supported, return {"sentence_index": null, "sentence": ""}.\n'
            f'Candidate sentences:\n{sentences}\nEvidence:\n{evidence}'), indices, evidence_ids


def parse_answer(answer, allowed):
    try:
        data = json.loads(answer.strip())
    except (json.JSONDecodeError, TypeError):
        return None, '', 'invalid_json'
    if not isinstance(data, dict):
        return None, '', 'invalid_format'
    index, sentence = data.get('sentence_index'), data.get('sentence')
    if index is None and sentence == '':
        return None, '', 'abstained'
    if type(index) is not int or index not in allowed or not isinstance(sentence, str):
        return None, '', 'invalid_fields'
    sentence = sentence.strip()
    if not sentence or '\n' in sentence or len(sentence) > 2000:
        return None, '', 'invalid_sentence'
    return index, sentence, 'valid'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--v2-predictions', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--mode', choices=['all_sentences', 'predicted_sentence'], required=True)
    ap.add_argument('--max-rows', type=int, default=20)
    ap.add_argument('--max-input-tokens', type=int, default=4096)
    ap.add_argument('--max-new-tokens', type=int, default=512)
    args = ap.parse_args()
    if min(args.max_rows, args.max_input_tokens, args.max_new_tokens) < 1:
        ap.error('limits must be positive')
    prior = [json.loads(line) for line in args.v2_predictions.open(encoding='utf-8') if line.strip()][:args.max_rows]
    if not prior or len({p['id'] for p in prior}) != len(prior):
        ap.error('empty or duplicate V2 IDs')
    rows = {r['id']: r for r in load(args.data, 'dev')}
    for p in prior:
        r = rows.get(p['id'])
        if r is None or p['source'] != r['source'] or p['gold_full'] != r['gold']:
            ap.error('saved V2 predictions do not match development data')
    args.output.mkdir(parents=True, exist_ok=True)
    config = {'role': 'seen_zero_shot_qwen_baseline', 'model': MODEL,
              'mode': args.mode, 'ids': [p['id'] for p in prior],
              'data_sha256': sha256(args.data), 'v2_sha256': sha256(args.v2_predictions),
              'code_sha256': sha256(Path(__file__)), 'quantization': 'bitsandbytes nf4',
              'do_sample': False, 'enable_thinking': False,
              'max_input_tokens': args.max_input_tokens, 'max_new_tokens': args.max_new_tokens}
    protocol = args.output / 'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf-8')) != config:
        ap.error('output directory contains another configuration')
    protocol.write_text(json.dumps(config, indent=2), encoding='utf-8')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map='auto', quantization_config=quant).eval()
    (args.output / 'model_revision.json').write_text(json.dumps({'model_commit': getattr(model.config, '_commit_hash', None),
             'torch': torch.__version__, 'tokenizer_commit': tokenizer.init_kwargs.get('_commit_hash')}, indent=2), encoding='utf-8')
    completed = args.output / 'completed_rows'
    completed.mkdir(exist_ok=True)
    results = []
    for pos, p in enumerate(prior):
        row = rows[p['id']]
        file = completed / f'{pos:04d}.json'
        if file.exists():
            result = json.loads(file.read_text(encoding='utf-8'))
            if result['id'] != p['id']:
                raise ValueError('cached ID mismatch')
        else:
            text, allowed, evidence_ids = build_prompt(inference_view(row), p, args.mode)
            messages = [{'role': 'user', 'content': text}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(rendered, return_tensors='pt')
            token_count = inputs['input_ids'].shape[-1]
            if token_count > args.max_input_tokens:
                answer, status, index, sentence = '', 'input_too_long', None, ''
            else:
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                               pad_token_id=tokenizer.eos_token_id)
                answer = tokenizer.decode(generated[0][token_count:], skip_special_tokens=True)
                index, sentence, status = parse_answer(answer, allowed)
            full = reconstruct_at(row, index, sentence) if index is not None else row['source']
            result = {'id': row['id'], 'source': row['source'], 'gold_full': row['gold'],
                      'evidence_ids': evidence_ids, 'allowed_sentence_ids': allowed,
                      'input_tokens': token_count, 'raw_answer': answer, 'status': status,
                      'qwen': {'sentence_index': index, 'sentence': sentence, 'full': full,
                               'scores': {'full_exact': full == row['gold'], 'changed': full != row['source'],
                                          'edit_content_f1': edit_content_f1(row['source'], full, row['gold'])}},
                      'v2_forced': p['v2_forced'], 'v2_gated': p['v2_gated']}
            temp = file.with_suffix('.tmp')
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
            temp.replace(file)
        results.append(result)
        print(f'QWEN {args.mode}: {pos+1}/{len(prior)} status={result["status"]} exact={result["qwen"]["scores"]["full_exact"]}', flush=True)
    with (args.output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for r in results:
            stream.write(json.dumps(r, ensure_ascii=False) + '\n')
    summary = {'role': config['role'], 'mode': args.mode, 'n': len(results),
               'statuses': {s: sum(r['status'] == s for r in results) for s in sorted({r['status'] for r in results})},
               'conditions': {name: {'full_exact': sum(r[name]['scores']['full_exact'] for r in results),
                                     'changed': sum(r[name]['scores']['changed'] for r in results),
                                     'mean_edit_content_f1': sum(r[name]['scores']['edit_content_f1'] for r in results)/len(results)}
                              for name in ('v2_forced', 'v2_gated', 'qwen')},
               'warning': 'Inspected silver development data; exact match does not prove factual support.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (args.output / 'manual_review.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'source', 'evidence', 'gold', 'v2', 'qwen', 'status', 'semantic_complete', 'primary_fact', 'evidence_support', 'notes'])
        writer.writeheader()
        for r in results:
            row = rows[r['id']]
            writer.writerow({'id': r['id'], 'source': r['source'], 'evidence': '\n'.join(row['evidence_items'][i] for i in r['evidence_ids']),
                             'gold': r['gold_full'], 'v2': r['v2_forced']['full'], 'qwen': r['qwen']['full'], 'status': r['status']})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
