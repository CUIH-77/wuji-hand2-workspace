#!/usr/bin/env python3
"""Fetch the pinned release archive atomically; never connect to the hand."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify cached archive only')
    args = parser.parse_args()
    asset = json.loads((ROOT/'upstream.lock.json').read_text())['reorient_assets']
    dest = Path(asset['cache_path']).expanduser()
    if dest.is_file():
        if digest(dest) != asset['sha256']:
            raise SystemExit(f'Checksum mismatch; existing file left untouched: {dest}')
    else:
        if args.check:
            raise SystemExit(f'Missing: {dest}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix('.zip.part')
        try:
            with urllib.request.urlopen(asset['url'], timeout=60) as response, temp.open('wb') as output:
                while block := response.read(1024*1024):
                    output.write(block)
            if digest(temp) != asset['sha256']:
                raise SystemExit('Downloaded archive checksum mismatch')
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    print(f'Archive verified: {dest}')


if __name__ == '__main__':
    main()
