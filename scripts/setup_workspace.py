#!/usr/bin/env python3
"""Restore pinned upstream sources, or check them without making changes."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(*args, capture=False):
    return subprocess.check_output(args, text=True).strip() if capture else subprocess.run(args, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Read-only commit and submodule checks')
    args = parser.parse_args()
    lock = json.loads((ROOT/'upstream.lock.json').read_text())
    for repo in lock['repositories']:
        path = ROOT/repo['directory']
        if not path.exists():
            if args.check:
                raise SystemExit(f'Missing: {path}')
            run('git', 'clone', '--no-checkout', repo['url'], str(path))
            run('git', '-C', str(path), 'checkout', '--detach', repo['commit'])
        actual = run('git', '-C', str(path), 'rev-parse', 'HEAD', capture=True)
        if actual != repo['commit']:
            raise SystemExit(f'{path.name}: commit differs; existing checkout left untouched')
        dirty = run('git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no', capture=True)
        if dirty:
            raise SystemExit(f'{path.name}: tracked changes exist; checkout left untouched')
        if repo.get('recursive_submodules'):
            if not args.check:
                run('git', '-C', str(path), 'submodule', 'update', '--init', '--recursive')
            status = run('git', '-C', str(path), 'submodule', 'status', '--recursive', capture=True)
            # check_output strips the first line's leading status space.
            if any(line.startswith(('-', '+', 'U')) for line in status.splitlines()):
                raise SystemExit(f'{path.name}: submodules missing or mismatched')
        print(f'{path.name}: {actual}', flush=True)


if __name__ == '__main__':
    main()
