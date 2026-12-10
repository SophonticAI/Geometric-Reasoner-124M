#!/usr/bin/env python3
"""Score a complete InferenceResponse/v1 run with the original pair parser."""
from __future__ import annotations
import argparse
import json
import importlib.util
from pathlib import Path
from perturbation_paradigm.io import load_pairs
from perturbation_paradigm.handoff import build_pair_result, write_pair_results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--responses',type=Path,required=True)
    parser.add_argument('--model-id',required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--format',choices=['responses','historical'],default='responses')
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1]/'data'
    index = json.loads((data/'index.json').read_text())
    pairs = load_pairs(data/index['curriculum'])
    manifest_path = data/index['packets'][0]['files']['test-curriculum.manifest.json']['path']
    manifest = json.loads(manifest_path.read_text())
    responses = {}
    extract_answer = None
    if args.format == 'historical':
        if args.model_id not in ('gpt2-coconut-expanded-124m','gpt2-cot-124m'):
            parser.error('historical format requires a COCONUT or CoT condition')
        # Preserve the foundation packet's original display projection.
        source = data.parent/'models/mlx/evaluator/score.py'
        spec = importlib.util.spec_from_file_location('historical_answer_parser',source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        extract_answer = module.extract_answer
    for line in args.responses.open():
        row = json.loads(line)
        if args.format == 'historical':
            output = row['output']
            if args.model_id == 'gpt2-coconut-expanded-124m':
                output = extract_answer(output) or 'No readable True/False answer'
            row = {'schema_version':'perturbation-paradigm/InferenceResponse/v1',
                   'request_id':row['question_id'],'output':output}
        if row.get('schema_version') != 'perturbation-paradigm/InferenceResponse/v1':
            raise SystemExit('Unexpected response schema')
        if row['request_id'] in responses:
            raise SystemExit(f'Duplicate response: {row["request_id"]}')
        if not isinstance(row['output'],str):
            raise SystemExit('Response output must be text')
        responses[row['request_id']] = row['output']
    expected = {f'{args.model_id}.{p.pair_id}.{side}' for p in pairs for side in ('original','perturbed')}
    if set(responses) != expected:
        raise SystemExit(f'Response population mismatch: {len(expected-set(responses))} missing, {len(set(responses)-expected)} unexpected')
    results = []
    for pair in pairs:
        results.append(build_pair_result(pair,
            curriculum_id=manifest['curriculum_id'],curriculum_sha256='sha256:'+index['curriculum_sha256'],
            run_id=args.run_id,model_id=args.model_id,
            original_output=responses[f'{args.model_id}.{pair.pair_id}.original'],
            perturbed_output=responses[f'{args.model_id}.{pair.pair_id}.perturbed']))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    checksum = write_pair_results(args.output,results)
    print(json.dumps({'pairs':len(results),'strict_flips':sum(r['strict_flip_success'] is True for r in results),
                      'correct_answers':sum(r[s]['correct'] for r in results for s in ('original','perturbed')),
                      'parse_failures':sum(r[s]['parse_status'] != 'parsed' for r in results for s in ('original','perturbed')),
                      'pair_results_sha256':checksum},indent=2))

if __name__ == '__main__':
    main()
