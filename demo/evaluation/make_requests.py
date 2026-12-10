#!/usr/bin/env python3
"""Project the frozen curriculum into the existing InferenceRequest/v1 format."""
import argparse
import json
from pathlib import Path
from perturbation_paradigm.io import load_pairs

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--format',choices=['requests','historical'],default='requests')
    args = p.parse_args()
    data = Path(__file__).resolve().parents[1]/'data'
    index = json.loads((data/'index.json').read_text())
    pairs = load_pairs(data/index['curriculum'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w') as out:
        for pair in pairs:
            for side in ('original','perturbed'):
                row = {'schema_version':'perturbation-paradigm/InferenceRequest/v1',
                       'request_id':f'{args.model_id}.{pair.pair_id}.{side}',
                       'model_id':args.model_id,'pair_id':pair.pair_id,'side':side,
                       'prompt':getattr(pair,side).prompt,
                       'answer_labels':list(pair.answer_contract.labels)}
                if args.format == 'historical':
                    row = {'id':row['request_id'],'prompt':row['prompt']}
                out.write(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n')
    print(f'Wrote {2*len(pairs)} requests to {args.output}')

if __name__ == '__main__':
    main()
