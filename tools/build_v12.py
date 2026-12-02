"""Derive the V12 pilot from the tested V11 trainer and evaluator."""
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence: {old[:80]!r}')
    return text.replace(old, new, 1)


train = (root / 'span_editor/train_window_v11.py').read_text(encoding='utf-8')
train = replace_once(train, 'from span_editor.full_edits_v10 import sha256',
                     'from span_editor.v2_augmentation import short_expanded_windows, editor_prompt\nfrom span_editor.full_edits_v10 import sha256')
train = replace_once(train, 'windows = training_windows(row["old"], row["replacement"],\n                                       broad_radius_for(row))',
                     'windows = short_expanded_windows(row["old"], row["replacement"])')
train = replace_once(train, 'question = training_prompt(row, start, end, evidence_id)',
                     'question = editor_prompt(row, row["sentence_index"], evidence_id, start, end)')
train = replace_once(train, 'output.write((json.dumps(encoded, separators=(",", ":")) + "\\n").encode())\n                counts["encoded_windows"] += 1',
                     'copies = 3 if row["numeric"] else 1\n                for _ in range(copies):\n                    output.write((json.dumps(encoded, separators=(",", ":")) + "\\n").encode())\n                counts["encoded_windows"] += copies\n                counts["numeric_oversampled_copies"] += copies - 1')
train = train.replace('warm_v2_boundary_robust_infiller_v11', 'warm_v2_small_window_fields_v12')
train = train.replace('/tmp/revproof_v11', '/tmp/revproof_v12')
train = train.replace('V11 PREPARE', 'V12 PREPARE').replace('V11 stopped', 'V12 stopped')
(root / 'span_editor/train_v12.py').write_text(train, encoding='utf-8')

evaluate = (root / 'span_editor/evaluate_window_v11.py').read_text(encoding='utf-8')
evaluate = replace_once(evaluate, 'from span_editor.common import write_json',
                        'from span_editor.v2_augmentation import editor_prompt\nfrom span_editor.common import write_json')
evaluate = replace_once(evaluate, 'question = inference_prompt(source, sentence_index,\n                                                evidence_id, start, end)',
                        'question = editor_prompt(source, sentence_index,\n                                             evidence_id, start, end)')
evaluate = evaluate.replace('warm_v2_boundary_robust_infiller_v11', 'warm_v2_small_window_fields_v12')
evaluate = evaluate.replace('seen_paired_v11_expanded_window_diagnostic', 'seen_paired_v12_expanded_window_diagnostic')
evaluate = evaluate.replace('"--radius", type=int, default=40', '"--radius", type=int, default=5')
evaluate = evaluate.replace('V11 EVALUATE', 'V12 EVALUATE')
(root / 'span_editor/evaluate_v12.py').write_text(evaluate, encoding='utf-8')
