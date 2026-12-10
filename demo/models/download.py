#!/usr/bin/env python3
"""Download a release checkpoint and verify its exact size and SHA-256."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent

def valid(path, model):
    if not path.is_file() or path.stat().st_size != model['bytes']:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest() == model['sha256']

def main():
    manifest = json.loads((HERE/'manifest.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition', choices=['all',*manifest['checkpoints']],default='all',nargs='?')
    parser.add_argument('--output',type=Path,default=HERE/'weights')
    parser.add_argument('--github-cli',action='store_true',help='Use authenticated gh access, including private draft releases')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    names = manifest['checkpoints'] if args.condition == 'all' else [args.condition]
    for name in names:
        model = manifest['checkpoints'][name]
        target = args.output/model['asset']
        if valid(target,model):
            print(f'Verified: {target}')
            continue
        with tempfile.TemporaryDirectory(prefix='.checkpoint-',dir=args.output) as tmp:
            source = Path(tmp)/model['asset']
            if args.github_cli:
                subprocess.run(['gh','release','download',manifest['release_tag'],'--repo',manifest['repository'],
                                '--pattern',model['asset'],'--dir',tmp],check=True)
            else:
                with urllib.request.urlopen(model['url'],timeout=60) as response, source.open('wb') as out:
                    shutil.copyfileobj(response,out)
            if not valid(source,model):
                raise SystemExit(f'Checkpoint verification failed: {model["asset"]}')
            source.replace(target)
        print(f'Downloaded and verified: {target}')

if __name__ == '__main__':
    main()
