"""Parts shared by the experiments: test matrices, Gaussian starts, and the command line."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hidden_row import Sketch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
STORED = ROOT / 'results'                  # the estimates behind the paper
OUTPUT = ROOT / 'output' / 'results'       # default folder of new runs

PANELS = {'A': 'kernels_A.npz', 'B': 'kernels_B.npz', 'C': 'kernels_C.npz', 'D': 'matrices_D.npz',
          'E': 'kernels_E.npz', 'F': 'matrices_F.npz'}
THIRD_GROUP = 'EF'                         # run after the cutoff i_1 = i + 1 was fixed
WIDTH = {1: 48, 2: 48, 3: 32, 4: 24}       # columns of the sketch for one to four passes
TARGETS = 20                               # number of leading eigenvalues that are estimated
SEED, SEED_THIRD_GROUP = 20261229, 20261238


def test_matrices(panels='ABCD'):
    """(panel, number in the panel, name) of the test matrices: by default the 214 matrices of the first two groups.

    Panels A, B, C are kernel matrices, and D has the other matrices. The third group has 30 kernel matrices (E) and 23 others (F)."""
    return [(panel, number, name) for panel in panels for number, name in enumerate(np.load(DATA / PANELS[panel]).files)]


test_matrices.__test__ = False             # not a test, although pytest would read the name that way


def spectrum(panel, name):
    """Eigenvalues of a test matrix. Negative rounding errors are set to zero."""
    return np.maximum(np.load(DATA / PANELS[panel])[name], 0.0)


def gaussian_start(n, m, panel, number, *seed):
    """The n x m Gaussian matrix of one start. The seed has the number of passes and the number of the start."""
    if panel in THIRD_GROUP:                # E has five kernels for each of six data sets
        matrix = SEED_THIRD_GROUP, *(divmod(number, 5) if panel == 'E' else (6, number))
    else:
        matrix = SEED, 'ABCD'.index(panel), number
    return np.random.default_rng([*matrix, *seed]).standard_normal((n, m))


def diagonal_sketch(a, Omega, q, nu=None):
    """Sketch of the matrix diag(a), with the shift of the paper by default.

    A Gaussian matrix has the same law in every orthonormal basis, so the experiments use the eigenbasis of each matrix."""
    nu = np.finfo(float).eps * a.sum() if nu is None else nu
    return Sketch(lambda V: a[:, None] * V, Omega, q, nu)


def parallel(function, jobs, workers, chunksize=1):
    """Results of function(job) for all jobs, in their order, from several processes."""
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs, chunksize=chunksize))


def command_line(description):
    """Parser with the two options that all experiments have."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help='number of processes (default: half of the cores)')
    parser.add_argument('--out', type=Path, default=OUTPUT, help='folder of the new files (default: output/results)')
    return parser


def save(folder, name, /, **arrays):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / name, **arrays)
    print(f'wrote {folder / name}', flush=True)
