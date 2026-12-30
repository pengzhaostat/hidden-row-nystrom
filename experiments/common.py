"""Parts shared by the experiments: test matrices, Gaussian starts, the spread, and the command line."""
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

PANELS = {'A': 'kernels_A.npz', 'B': 'kernels_B.npz', 'C': 'kernels_C.npz', 'D': 'matrices_D.npz'}
WIDTH = {1: 48, 2: 48, 3: 32, 4: 24}       # columns of the sketch for one to four passes
TARGETS = 20                               # number of leading eigenvalues that are estimated
SEED = 20261229


def test_matrices():
    """(panel, number in the panel, name) of the 214 test matrices. Panels A, B, C are kernel matrices, D has the others."""
    return [(panel, number, name) for panel, file in PANELS.items()
            for number, name in enumerate(np.load(DATA / file).files)]


test_matrices.__test__ = False             # not a test, although pytest would read the name that way


def spectrum(panel, name):
    """Eigenvalues of a test matrix. Negative rounding errors are set to zero."""
    return np.maximum(np.load(DATA / PANELS[panel])[name], 0.0)


def gaussian_start(n, m, panel, number, *seed):
    """The n x m Gaussian matrix of one start. The seed has the number of passes and the number of the start."""
    return np.random.default_rng([SEED, 'ABCD'.index(panel), number, *seed]).standard_normal((n, m))


def diagonal_sketch(a, Omega, q, nu=None):
    """Sketch of the matrix diag(a), with the shift of the paper by default.

    A Gaussian matrix has the same law in every orthonormal basis, so the experiments use the eigenbasis of each matrix."""
    nu = np.finfo(float).eps * a.sum() if nu is None else nu
    return Sketch(lambda V: a[:, None] * V, Omega, q, nu)


def spread(a, Omega, q, i=0, nu=0.0):
    """Spread kappa_i, first-order missing amount 1 / (theta_i tr A_i), and size-matched spread, from the known spectrum.

    The matrix is diag(a) with a in decreasing order. The rows below i are the sketch of diag(a[i+1:]) with pairs (l_k, c_k).
    With t = theta_i and G = [c_k(t) / (t - l_k)] the matrices of the paper are
        A_i = G diag(t - l) G',    D_i = G {t^2 N - 2 t I + diag(l)} G',    N = Gram matrix of the trial vectors,
    and the size-matched spread is m |D_i / tr D_i - A_i / tr A_i|^2 in the Frobenius norm."""
    below = diagonal_sketch(a[i + 1:], Omega[i + 1:], q, nu)
    t = a[i] + nu
    G = below.polynomials(t) @ below.C / (t - below.ell)
    A = (G * (t - below.ell)) @ G.T
    D = t * t * (G @ below.gram @ G.T) + (G * (below.ell - 2 * t)) @ G.T
    A_share = A / np.trace(A)
    difference = D / np.trace(D) - A_share
    return below.m * np.sum(A_share ** 2), 1 / (t * np.trace(A)), below.m * np.sum(difference ** 2)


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
