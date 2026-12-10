#!/usr/bin/env python3
"""Verify every published PairRecord, PairResult and displayed answer event."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from perturbation_paradigm.io import load_pairs
from perturbation_paradigm.handoff import validate_demo_pair_metadata, validate_pair_result

DATA = Path(__file__).resolve().parents[1] / 'data'

def rows(path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)

def check(condition, message):
    if not condition:
        raise ValueError(message)

def verify():
    index = json.loads((DATA / 'index.json').read_text())
    curriculum = DATA / index['curriculum']
    fingerprint = 'sha256:' + hashlib.sha256(curriculum.read_bytes()).hexdigest()
    check(fingerprint == 'sha256:' + index['curriculum_sha256'], 'curriculum hash')
    pairs = load_pairs(curriculum)
    by_id = {p.pair_id: p for p in pairs}
    check(len(by_id) == len(pairs) == 3000, '3,000 unique curriculum pairs')
    cells = Counter()
    for pair in pairs:
        validate_demo_pair_metadata(pair)
        cells[int(pair.ext['x-demo-level-ordinal']), pair.family] += 1
    check(len(cells) == 60 and set(cells.values()) == {50}, 'level/family balance')
    expected_full = set(by_id)
    expected_l10 = {p.pair_id for p in pairs if p.ext['x-demo-level-ordinal'] == 10}
    results = {}
    events_seen = set()
    totals = defaultdict(Counter)
    packets = []
    for packet in index['packets']:
        for name, item in packet['files'].items():
            path = DATA / item['path']
            check(path.stat().st_size == item['bytes'], f'size: {path}')
            check(hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], f'hash: {path}')
        members = defaultdict(set)
        count = 0
        for row in rows(DATA / packet['files']['pair-results.jsonl']['path']):
            pair = by_id[row['pair_id']]
            validate_pair_result(row, pair)
            check(row['curriculum_sha256'] == fingerprint, 'result curriculum binding')
            key = row['model_id'], row['run_id'], row['pair_id']
            check(key not in results, f'duplicate result: {key}')
            results[key] = row
            members[row['model_id']].add(row['pair_id'])
            totals[row['model_id']]['pairs'] += 1
            totals[row['model_id']]['strict_flips'] += row['strict_flip_success'] is True
            for side in ('original', 'perturbed'):
                totals[row['model_id']]['correct_answers'] += row[side]['correct']
                totals[row['model_id']]['parse_failures'] += row[side]['parse_status'] != 'parsed'
            count += 1
        api = packet['name'] == 'api-scale-l10-v2'
        check(len(members) == (10 if api else 2 if 'vanilla' in packet['name'] else 1), 'condition count')
        for model, ids in members.items():
            check(ids == (expected_l10 if api else expected_full), f'pair population: {model}')
        event_count = 0
        for event in rows(DATA / packet['files']['answer-events.jsonl']['path']):
            key = event['model_id'], event['run_id'], event['pair_id']
            row = results[key]
            pair = by_id[event['pair_id']]
            side = event['side']
            check(side in ('original', 'perturbed'), 'event side')
            event_key = (*key, side)
            check(event_key not in events_seen, f'duplicate event: {event_key}')
            events_seen.add(event_key)
            for field in ('curriculum_id','curriculum_sha256','expected_behavior'):
                check(event[field] == row[field], f'event/result {field}: {event_key}')
            for field in ('display_output','parse_status','parsed_answer','correct'):
                check(event[field] == row[side][field], f'event/result {field}: {event_key}')
            check(event['prompt'] == getattr(pair, side).prompt, f'prompt: {event_key}')
            check(event['gold_answer'] == getattr(pair, side).answer, f'answer: {event_key}')
            check(event['task_family'] == pair.family, f'family: {event_key}')
            for field, ext in [('level_id','x-demo-level-id'),('level_label','x-demo-level-label'),
                               ('level_ordinal','x-demo-level-ordinal'),('changed_before','x-demo-changed-before'),
                               ('changed_after','x-demo-changed-after'),('changed_occurrence','x-demo-changed-occurrence')]:
                check(event[field] == pair.ext[ext], f'event metadata {field}: {event_key}')
            check(event['gemstone_state'] == ('correct' if event['correct'] else 'incorrect'), 'gemstone correctness')
            event_count += 1
        check(event_count == 2 * count, f'event coverage: {packet["name"]}')
        packets.append({'packet': packet['name'], 'pair_results': count, 'answer_events': event_count})
    expected = {'gpt2-vanilla-124m':31, 'sophontic-geometric-reasoning-124m':3000,
                'gpt2-cot-124m':739, 'gpt2-coconut-expanded-124m':1814}
    for model, successes in expected.items():
        check(totals[model]['pairs'] == 3000 and totals[model]['strict_flips'] == successes, f'published total: {model}')
    check(len(results) == 15000 and len(events_seen) == 30000, 'total coverage')
    return {'curriculum_sha256':fingerprint, 'curriculum_pairs':len(pairs),
            'pair_results':len(results), 'answer_events':len(events_seen),
            'packets':packets, 'models':dict(sorted(totals.items()))}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = verify()
    text = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
    print(text)

if __name__ == '__main__':
    main()
