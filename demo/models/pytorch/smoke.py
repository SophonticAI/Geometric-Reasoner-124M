#!/usr/bin/env python3
"""Compare one pair in each of the 60 level/family cells with archived outputs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch

HERE = Path(__file__).resolve().parent
DEMO = HERE.parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=['sophontic','vanilla'], required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', choices=['cpu','mps','cuda'], default='cpu')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    model_id = 'sophontic-geometric-reasoning-124m' if args.condition == 'sophontic' else 'gpt2-vanilla-124m'
    source = DEMO/'data/packets/vanilla-format-rescued-vs-sophontic-v9/answer-events.jsonl'
    selected, cells = [], {}
    for line in source.open():
        row = json.loads(line)
        if row['model_id'] != model_id:
            continue
        cell = row['level_ordinal'], row['task_family']
        if cell not in cells:
            cells[cell] = row['pair_id']
        if cells[cell] == row['pair_id']:
            selected.append(row)
    assert len(cells) == 60 and len(selected) == 120
    device = torch.device(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    started = time.monotonic()
    if args.condition == 'sophontic':
        import sophontic_geometric_reasoning as adapter
        if not args.checkpoint:
            parser.error('--checkpoint is required for sophontic')
        model, tokenizer, context = adapter._load_model(args.checkpoint, device)
        predict = lambda prompts: adapter._predict_batch(model, tokenizer, prompts, context, device)
    else:
        import vanilla_gpt2_format_rescue as adapter
        model, tokenizer, metadata = adapter._load_model(device)
        labels = ['True','False']
        ids = adapter._choice_token_ids(tokenizer, labels)
        predict = lambda prompts: adapter._predict_batch(model, tokenizer, prompts, labels, ids, device)
    checked = []
    for offset in range(0,len(selected),2):
        batch = selected[offset:offset+2]
        outputs = predict([r['prompt'] for r in batch])
        for row, output in zip(batch, outputs, strict=True):
            checked.append({'event_id':row['event_id'], 'expected':row['display_output'],
                            'actual':output, 'exact_match':output==row['display_output']})
        if offset % 20 == 0:
            print(f'{model_id}: {offset+2}/{len(selected)}',flush=True)
    report = {'model_id':model_id,'device':args.device,'level_family_cells':len(cells),
              'answer_events':len(checked),'exact_matches':sum(r['exact_match'] for r in checked),
              'source_answer_events_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'elapsed_seconds':round(time.monotonic()-started,2),'events':checked}
    if args.checkpoint:
        h = hashlib.sha256()
        with args.checkpoint.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):
                h.update(block)
        report['checkpoint_sha256'] = h.hexdigest()
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['exact_matches']}/{len(checked)} exact output matches",flush=True)
    if report['exact_matches'] != len(checked):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
