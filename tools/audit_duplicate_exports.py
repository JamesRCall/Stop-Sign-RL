"""Read-only byte comparison of known ZIP exports against retained extractions.

This tool never removes files. Its JSON report is a reviewable basis for
discarding redundant distribution archives while preserving every payload byte.
Only explicit archive/extraction pairs are considered; historical manuscript
and code bundles are deliberately excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {
    'physical_experiment.zip': '.',
    'Labeled_Data.zip': 'physical_experiment',
    'stop_clean_COMPLETE.zip': 'physical_experiment',
    'stop_spray_COMPLETE.zip': 'physical_experiment',
    'Clean_Day_Images_for_Peer.zip': 'artifacts/peer_exports',
    'Night_Attack_Images.zip': 'artifacts/peer_exports',
    'modern_baselines_results.zip': 'results/imported/modern_baselines_results',
    'modern_baselines_v3_results.zip': 'results/imported/modern_baselines_v3_results',
    'modern_angles_yolo_v3_results.zip': 'results/imported/modern_angles_yolo_v3_results',
    'impact_v4_all_results.zip': 'results/imported/impact_v4_all_results',
}


def compare_export(archive: Path, extraction: Path) -> dict:
    """Require every regular ZIP entry to exist at the same relative path/bytes."""
    extraction = extraction.resolve()
    result = {'archive':str(archive), 'extraction_root':str(extraction),
              'status':'not_verified', 'verified_files':[], 'reason':None}
    stat_before = archive.stat()
    with zipfile.ZipFile(archive) as z:
        seen = set()
        for info in z.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename)
            if name.is_absolute() or '..' in name.parts or '\\' in info.filename or ':' in info.filename:
                result['reason'] = f'Unsafe archive path: {info.filename}'
                return result
            if info.filename in seen or info.external_attr >> 28 == 0xA:
                result['reason'] = f'Duplicate name or symlink entry: {info.filename}'
                return result
            seen.add(info.filename)
            target = extraction.joinpath(*name.parts)
            if target.is_symlink() or not target.resolve().is_relative_to(extraction):
                result['reason'] = f'Extraction path is a link/outside root: {target}'
                return result
            if not target.is_file() or target.stat().st_size != info.file_size:
                result['reason'] = f'Missing or different-sized retained file: {target}'
                return result
            original_stat = target.stat()
            sha = hashlib.sha256()
            with z.open(info) as compressed, target.open('rb') as retained:
                while True:
                    left, right = compressed.read(1024*1024), retained.read(1024*1024)
                    if left != right:
                        result['reason'] = f'Different retained bytes: {target}'
                        return result
                    if not left:
                        break
                    sha.update(right)
            if target.stat().st_mtime_ns != original_stat.st_mtime_ns:
                result['reason'] = f'Retained file changed during comparison: {target}'
                return result
            result['verified_files'].append({'zip_member':info.filename,
                'retained_file':str(target.resolve()), 'size':info.file_size, 'sha256':sha.hexdigest()})
    if not result['verified_files']:
        result['reason'] = 'Empty archive is not treated as verified research redundancy'
        return result
    if archive.stat().st_mtime_ns != stat_before.st_mtime_ns:
        result['reason'] = 'Archive changed during comparison'
        return result
    result.update(status='verified_duplicate', archive_bytes=stat_before.st_size)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=ROOT/'_archive/cleanup_20261202/duplicate_export_audit.json')
    args = p.parse_args()
    rows = []
    for name,relative in PAIRS.items():
        archive = ROOT/'artifacts/exports'/name
        if not archive.exists():
            continue
        row = compare_export(archive,ROOT/relative)
        rows.append(row)
        print(f'{row["status"]}: {name} ({len(row["verified_files"])} verified files)',flush=True)
        if row['reason']:
            print('  '+row['reason'],flush=True)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps({'comparisons':rows},indent=2)+'\n',encoding='utf-8')
    print('Report:',args.report)


if __name__ == '__main__':
    main()
