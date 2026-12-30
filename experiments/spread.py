"""Spread and size-matched spread of the separated eigenvalues of the test matrices, from the known spectra.

    python -m experiments.spread 1 2 3 4            writes spread_q1.npz, ..., spread_q4.npz

An eigenvalue is separated if the observed gap is at least ten times the unit correction, in the median over the starts. The
script reads this from comparison_q*.npz, first in the folder of the new files and then in results/. The starts are those of
experiments/comparison.py. Each file has the arrays
    spread, matched_spread    matrices x starts x 20, nan for eigenvalues that are not separated
    separated                 matrices x 20
"""
import time

import numpy as np
from scipy import linalg

from analysis import estimates
from experiments.common import (TARGETS, WIDTH, command_line, gaussian_start, parallel, save, spectrum, spread, test_matrices)
from hidden_row import block_lanczos

CHUNK = 8              # starts per job


def compress(a, Omega, q, r):
    """A smaller spectrum and start with the same Gram matrices and the same r leading rows.

    The rows j > r enter all Gram matrices only through the moments sum_j theta_j^p w_j w_j' with p <= 2q. The block Jacobi
    matrix of q + 1 Lanczos steps has the same moments, so (q + 1) m rows replace the rows j > r."""
    b, m = a[r:], Omega.shape[1]
    _, _, R0, T, B = block_lanczos(lambda V: b[:, None] * V, Omega[r:], q + 1)
    J = linalg.block_diag(*T)
    for k, block in enumerate(B):
        this, following = slice(k * m, (k + 1) * m), slice((k + 1) * m, (k + 2) * m)
        J[following, this] = block
        J[this, following] = block.T
    w, V = linalg.eigh(J)
    return np.r_[a[:r], np.maximum(w[::-1], 0)], np.vstack([Omega[:r], V[:m, ::-1].T @ R0])


def some_starts(job):
    """starts x targets x 2: spread and size-matched spread"""
    panel, number, name, q, starts, targets = job
    a = spectrum(panel, name)
    nu = np.finfo(float).eps * a.sum()
    out = np.empty((len(starts), len(targets), 2))
    for row, s in enumerate(starts):
        smaller = compress(a, gaussian_start(len(a), WIDTH[q], panel, number, q, s), q, TARGETS)
        out[row] = [spread(*smaller, q, i, nu)[::2] for i in targets]
    return out


def main():
    parser = command_line(__doc__)
    parser.add_argument('passes', type=int, nargs='+', choices=(1, 2, 3, 4))
    args = parser.parse_args()
    estimates.RESULTS.insert(0, args.out)
    names = test_matrices()
    for q in args.passes:
        tic = time.time()
        separated, starts = estimates.single(q).separated, len(estimates.read(f'comparison_q{q}.npz')['gap'][0])
        jobs = [(*names[k], q, range(s, min(s + CHUNK, starts)), np.flatnonzero(separated[k]))
                for k in np.flatnonzero(separated.any(1)) for s in range(0, starts, CHUNK)]
        out = np.full((2, len(names), starts, TARGETS), np.nan)
        rows = [k for k in np.flatnonzero(separated.any(1)) for _ in range(0, starts, CHUNK)]
        for k, (*_, block, targets), values in zip(rows, jobs, parallel(some_starts, jobs, args.workers)):
            for part in (0, 1):
                out[part, k, block.start:block.stop][:, targets] = values[..., part]
        save(args.out, f'spread_q{q}.npz', spread=out[0], matched_spread=out[1], separated=separated, passes=q, width=WIDTH[q])
        print(f'q={q}: {separated.sum()} separated eigenvalues, {starts} starts, {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
