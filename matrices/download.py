"""Download of the 24 public data sets (401 MB) to data/raw.

    python -m matrices.download                     all data sets
    python -m matrices.download ijcnn1 cod-rna      only these
    python -m matrices.download --check             checks the files that are there

The addresses, sizes and SHA-256 values are in data/sources.json. A file that is complete is not downloaded again.
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

from matrices.sources import RAW, SOURCES, file_name


def complete(file, source):
    """True if the file has the right size and the right content"""
    if not file.exists() or file.stat().st_size != source['bytes']:
        return False
    with open(file, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() == source['sha256']


def download(url, file):
    """Writes to a temporary name first, so that an interrupted download is not taken for the file"""
    partial = file.with_name(file.name + '.part')
    with urllib.request.urlopen(url, timeout=60) as answer, open(partial, 'wb') as f:
        shutil.copyfileobj(answer, f, 1 << 20)
    partial.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', metavar='name', help='one of ' + ', '.join(SOURCES))
    parser.add_argument('--check', action='store_true', help='only check the files')
    parser.add_argument('--raw', type=Path, default=RAW, help='folder of the files (default: data/raw)')
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in args.names or SOURCES:
        source, file = SOURCES[name], args.raw / file_name(name)
        if not complete(file, source) and not args.check:
            print(f'{name}: {source["bytes"] / 1e6:.1f} MB from {source["url"]}', flush=True)
            download(source['url'], file)
        good = complete(file, source)
        print(f'{name}: ' + ('complete' if good else 'missing or not the file of the paper'), flush=True)
        missing += [] if good else [name]
    raise SystemExit(1 if missing else 0)


if __name__ == '__main__':
    main()
