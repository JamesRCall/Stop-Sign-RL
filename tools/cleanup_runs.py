"""Preview/remove disposable caches; research runs are never default targets.

The historical helper defaulted to deleting ``_runs``. That directory contains
evidence and checkpoint references and must be retained. Only named, top-level
cache folders/files are accepted by this CLI.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import stat
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = ('.pytest_cache', '.mypy_cache', '.ruff_cache', '__pycache__')


def cache_targets(root: Path, names: Sequence[str]) -> list[Path]:
    """Validate the full deletion plan, refusing research paths and links.

    A --yes flag is not permission to erase arbitrary data. Check every target
    before returning any of them, so an invalid later entry cannot partly apply.
    """
    root = root.resolve()
    targets = []
    for name in names:
        if name not in DEFAULT_TARGETS and not re.fullmatch(r'\.pytest_tmp_[A-Za-z0-9_.-]+', name):
            raise ValueError(f'Not a disposable cache name: {name!r}; research folders are protected')
        target = root / name
        attrs = getattr(target.lstat(), 'st_file_attributes', 0) if target.exists() or target.is_symlink() else 0
        if target.is_symlink() or attrs & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0):
            raise ValueError(f'Refusing a cache link/junction: {target}')
        resolved = target.resolve()
        if resolved.parent != root or resolved == root:
            raise ValueError(f'Target is not a top-level workspace cache: {target}')
        if target.exists():
            targets.append(target)
    return list(dict.fromkeys(targets))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yes', action='store_true', help='Remove only the validated caches shown in the plan')
    parser.add_argument('--targets', nargs='+', default=DEFAULT_TARGETS, help='Named top-level caches; research folders are refused')
    args = parser.parse_args(argv)
    try:
        targets = cache_targets(ROOT, args.targets)
    except ValueError as exc:
        parser.error(str(exc))
    for path in targets:
        print(('REMOVE' if args.yes else 'PREVIEW'), path)
    if not args.yes:
        print('Preview only. Re-run with --yes to remove these regenerable caches.')
        return 0
    for path in targets:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    print(f'Removed {len(targets)} disposable caches. No research evidence was targeted.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
