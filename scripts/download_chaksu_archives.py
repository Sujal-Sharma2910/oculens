#!/usr/bin/env python3
"""Download or verify the official Chákṣu Train.zip and Test.zip from Figshare.

Pinned to Figshare article 20123135 v2. Files are downloaded into persistent storage,
streamed in chunks, resumable where the server supports HTTP Range, and verified by
exact byte count plus MD5. Archives are intentionally NOT extracted.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

FILES = {
    'Train.zip': {
        'file_id': 37875672,
        'size_bytes': 8629271653,
        'md5': '116970c47a89d435523f5c371b8d74a6',
    },
    'Test.zip': {
        'file_id': 37875687,
        'size_bytes': 2704908552,
        'md5': '9fdac2596e1e884c7a19dabce1ee7339',
    },
}
ARTICLE = 'https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135'
CHUNK = 8 * 1024 * 1024


def digest(path: Path) -> str:
    h = hashlib.md5()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def valid(path: Path, meta: dict) -> tuple[bool, str]:
    if not path.is_file():
        return False, 'missing'
    size = path.stat().st_size
    if size != meta['size_bytes']:
        return False, f'size mismatch ({size} != {meta["size_bytes"]})'
    actual = digest(path)
    if actual.lower() != meta['md5']:
        return False, f'MD5 mismatch ({actual})'
    return True, 'verified'


def download_one(name: str, target: Path, meta: dict) -> None:
    part = target.with_suffix(target.suffix + '.part')
    url = f'https://ndownloader.figshare.com/files/{meta["file_id"]}'
    offset = part.stat().st_size if part.exists() else 0
    if offset > meta['size_bytes']:
        part.unlink()
        offset = 0
    elif offset == meta['size_bytes']:
        # A job may have been interrupted after the final byte but before rename.
        if digest(part).lower() == meta['md5']:
            part.replace(target)
            return
        part.unlink()
        offset = 0
    headers = {'User-Agent': 'OcuLens-AI-dataset-fetcher/3.3.10'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=90)
    except urllib.error.URLError as exc:
        raise RuntimeError(f'Could not download {name}: {exc}') from exc
    status = getattr(response, 'status', response.getcode())
    append = bool(offset and status == 206)
    if offset and not append:
        # Server ignored Range: restart from byte zero rather than corrupting the file.
        offset = 0
    mode = 'ab' if append else 'wb'
    target.parent.mkdir(parents=True, exist_ok=True)
    with response, part.open(mode) as out:
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)
            out.flush()
            if out.tell() > meta['size_bytes']:
                raise RuntimeError(f'{name} exceeded expected size; partial file retained at {part}')
    if part.stat().st_size != meta['size_bytes']:
        raise RuntimeError(
            f'{name} download incomplete: {part.stat().st_size} / {meta["size_bytes"]} bytes. '
            f'Re-run to resume from the .part file.'
        )
    actual = digest(part)
    if actual.lower() != meta['md5']:
        raise RuntimeError(f'{name} MD5 mismatch: got {actual}; refusing to rename partial file.')
    part.replace(target)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Download/verify official Chákṣu archives without extraction.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true', help='Only verify existing archives; never download.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total = sum(x['size_bytes'] for x in FILES.values())
    free = shutil.disk_usage(args.output_dir).free
    required = 0
    for filename, meta in FILES.items():
        target = args.output_dir / filename
        ok, _ = valid(target, meta)
        if not ok:
            part = target.with_suffix(target.suffix + '.part')
            have = part.stat().st_size if part.exists() else 0
            required += max(0, meta['size_bytes'] - have)
    print(f'Chákṣu archive set: {total / (1024**3):.2f} GiB compressed; remaining download: {required / (1024**3):.2f} GiB; free space: {free / (1024**3):.2f} GiB')
    if not args.verify_only and not args.dry_run and required and free < required + 2 * (1024**3):
        raise SystemExit('Insufficient free space; require remaining download size plus 2 GiB safety margin.')
    report = {
        'dataset': 'Chákṣu', 'figshare_article': ARTICLE,
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'license': 'CC BY 4.0 (verify attribution and institutional data policy)',
        'archives': {},
    }
    for name, meta in FILES.items():
        target = args.output_dir / name
        ok, msg = valid(target, meta)
        if ok:
            print(f'[OK] {name}: {msg}')
        elif args.verify_only:
            print(f'[MISSING/INVALID] {name}: {msg}')
            report['archives'][name] = {'status': 'INVALID', 'detail': msg, **meta}
            continue
        elif args.dry_run:
            print(f'[DRY RUN] Would fetch {name} from file ID {meta["file_id"]} ({meta["size_bytes"]} bytes)')
            report['archives'][name] = {'status': 'WOULD_DOWNLOAD', **meta}
            continue
        else:
            print(f'[DOWNLOAD] {name} from Figshare file ID {meta["file_id"]}')
            download_one(name, target, meta)
            print(f'[VERIFIED] {name}: {target.stat().st_size} bytes; MD5={digest(target)}')
        report['archives'][name] = {'status': 'VERIFIED', 'path': str(target), **meta}
    manifest = args.output_dir / 'chaksu_download_manifest.json'
    manifest.write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.verify_only and any(v['status'] != 'VERIFIED' for v in report['archives'].values()):
        return 2
    if args.dry_run:
        print('[DRY RUN] No files downloaded.')
    print(f'Metadata report: {manifest}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
