#!/usr/bin/env python3
"""Copy the explicit GitHub allowlist into dist/github; no GitHub API calls."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'dist/github')
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest == ROOT or ROOT.is_relative_to(dest):
        parser.error('Output cannot be workspace or an ancestor')
    if dest.exists() and any(dest.iterdir()):
        parser.error('Output must be empty; existing files are never removed')
    files = [Path(line.strip()) for line in (ROOT/'github-files.txt').read_text().splitlines()
             if line.strip() and not line.startswith('#')]
    for relative in files:
        source = (ROOT/relative).resolve()
        if relative.is_absolute() or not source.is_relative_to(ROOT) or not source.is_file():
            parser.error(f'Invalid or missing file: {relative}')
    for relative in files:
        target = dest/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    print(f'Exported {len(files)} files: {dest}')


if __name__ == '__main__':
    main()
