#!/usr/bin/env python3
"""Reconstruct the four standalone release packets from deduplicated repo data."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

DATA = Path(__file__).resolve().parents[1] / 'data'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    index = json.loads((DATA / 'index.json').read_text())
    for packet in index['packets']:
        target = args.output / packet['name']
        target.mkdir(parents=True, exist_ok=True)
        for name, artifact in packet['files'].items():
            source = DATA / artifact['path']
            if hashlib.sha256(source.read_bytes()).hexdigest() != artifact['sha256']:
                raise SystemExit(f'Checksum mismatch: {source}')
            shutil.copyfile(source, target / name)
        print(target.resolve())

if __name__ == '__main__':
    main()
