"""Eigenvalues of the 216 kernel matrices of the panels A, B, C and E, from the data sets in data/raw.

    python -m matrices.kernels A B C E              writes output/data/kernels_A.npz, ..., and compares them with data/

Rows. Panel A has 5,000 random rows of each of its data sets, and panel B has up to 5,000 of the remaining rows. Panel C uses
other data sets. Its rows are drawn from those that remain after a first draw of 5,000 rows, which is not used. Panel E has 5,000
random rows of each of six further data sets.
Features. Constant features are left out and the others standardized. Text data are scaled to unit rows.
Kernels. With the distance d of two rows and the medians b1 of d and b2 of d^2 over all pairs of rows:
    exp(-c d^2 / b2) for c = 2, 8, 32, 128,    exp(-d / b1),    and the inner product for text data (cosine).
A row that occurs k times is kept once with weight k^(1/2) on both sides. This removes only zero eigenvalues, which are added again.
About six minutes per panel with four threads.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy import linalg, sparse
from threadpoolctl import threadpool_limits

from experiments.common import DATA, PANELS, ROOT
from matrices.sources import RAW, SOURCES, TEXT, load, standardize, unit_rows

SAMPLE = 5000
SEEDS = {'A': (20261701, 638731), 'B': (20261701, 638731), 'C': (20261401, 81456791)}        # first and second draw
SEED_E = 20261238                                                                           # with the number of the data set


def samples(panel):
    """(name, row numbers) for every data set of a panel"""
    if panel == 'E':
        for number, name in enumerate(name for name, source in SOURCES.items() if panel in source['panels']):
            yield name, np.random.default_rng([SEED_E, number]).choice(SOURCES[name]['rows'], SAMPLE, replace=False)
        return
    first, second = (np.random.default_rng(seed) for seed in SEEDS[panel])
    for name, source in SOURCES.items():
        if panel in source['panels']:
            n = source['rows'] - source['empty_rows']
            rows = first.choice(n, SAMPLE, replace=False)
            others = np.setdiff1d(np.arange(n), rows, assume_unique=True)
            other_rows = second.choice(others, min(SAMPLE, len(others)), replace=False)
            yield name, rows if panel == 'A' else other_rows


def distinct_rows(X):
    """Numbers of the distinct rows, and how often each of them occurs"""
    if sparse.issparse(X):
        X = sparse.csr_matrix(X, copy=True)
        X.sort_indices()
        keys = [(X.indices[a:b].tobytes(), X.data[a:b].tobytes()) for a, b in zip(X.indptr[:-1], X.indptr[1:])]
        first, count = {}, {}
        for number, key in enumerate(keys):
            first.setdefault(key, number)
            count[key] = count.get(key, 0) + 1
        return np.array(list(first.values())), np.array(list(count.values()))
    _, first, count = np.unique(X, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first)
    return first[order], count[order]


def kernels(X, name):
    """(name, matrix) of all kernels for the rows of X"""
    rows, count = distinct_rows(X)
    weight = np.sqrt(count)
    G = X @ X.T
    G = G.toarray() if sparse.issparse(G) else G
    squares = np.diag(G).copy()
    D = np.maximum(squares[:, None] + squares - 2 * G, 0.)
    pairs = D[np.triu_indices(len(G), k=1)]
    b1, b2 = np.median(np.sqrt(pairs)), np.median(pairs)
    D, G = D[np.ix_(rows, rows)], G[np.ix_(rows, rows)]
    for c in (2, 8, 32, 128):
        yield f'{name}_RBF_median_{c}', weight[:, None] * np.exp(D * (-c / b2)) * weight
    yield f'{name}_Laplacian', weight[:, None] * np.exp(-np.sqrt(D) / b1) * weight
    if sparse.issparse(X):
        yield f'{name}_cosine', weight[:, None] * ((G + G.T) / 2) * weight


def panel_spectra(panel, raw):
    for name, rows in samples(panel):
        X = load(name, raw)[rows]
        if name in TEXT:
            X = unit_rows(X)
        else:
            X = standardize(X.toarray() if sparse.issparse(X) else X.astype(float))
        for kernel, K in kernels(X, name):
            values = linalg.eigvalsh(K, check_finite=False)[::-1]
            yield kernel, np.append(values, np.zeros(len(rows) - len(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('panels', nargs='+', choices=('A', 'B', 'C', 'E'))
    parser.add_argument('--raw', type=Path, default=RAW, help='folder of the data sets (default: data/raw)')
    parser.add_argument('--out', type=Path, default=ROOT / 'output' / 'data')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for panel in args.panels:
        tic, spectra, stored, worst = time.time(), {}, np.load(DATA / PANELS[panel]), 0.
        with threadpool_limits(args.threads):
            for name, values in panel_spectra(panel, args.raw):
                spectra[name] = values
                difference = np.abs(values - stored[name]).max() / stored[name][0]
                worst = max(worst, difference)
                print(f'{panel} {name}: order {len(values)}, difference from data/ relative to the largest eigenvalue '
                      f'{difference:.1e}, {time.time() - tic:.0f} s', flush=True)
        np.savez_compressed(args.out / PANELS[panel], **spectra)
        print(f'panel {panel}: {len(spectra)} matrices, same names and order as in data/: {list(spectra) == stored.files}, '
              f'largest relative difference {worst:.1e}', flush=True)


if __name__ == '__main__':
    main()
