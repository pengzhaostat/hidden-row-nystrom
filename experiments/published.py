"""Three published estimates from the eigenvalues k_1 >= ... >= k_m of Omega'A Omega / m, one pass with 48 columns.

    python -m experiments.published                 writes published_q1.npz

trace shift       Swartworth and Woodruff (2023), Algorithm 1: the differences k_i - (k_1 + ... + k_m) / m together with n - m
                  zeros, in decreasing order
noise reduction   Yata and Aoshima (2012), equation (15), for data with mean zero: k_i - (k_(i+1) + ... + k_m) / (m - i)
spiked            Bai and Ding (2012), equation (3.6), for a simple spike: 1 / {(1/m) sum_(j != i) 1 / (k_i - k_j)}. For n > m
                  the first term of their formula cancels with the terms of the n - m zero eigenvalues.

The starts are those of experiments/comparison.py. The file has the array
    estimates    matrices x starts x methods x 20
"""
import time

import numpy as np
from scipy import linalg

from experiments.common import TARGETS, WIDTH, command_line, gaussian_start, parallel, save, spectrum, test_matrices

METHODS = ('trace shift', 'noise reduction', 'spiked')


def published_estimates(k, n, r=TARGETS):
    """The three estimates of the r leading eigenvalues of a matrix of order n, from the eigenvalues k in decreasing order"""
    m = len(k)
    trace_shift = np.sort(np.append(k - k.mean(), np.zeros(n - m)))[::-1][:r]
    noise_reduction = [k[i] - k[i + 1:].sum() / (m - i - 1) for i in range(r)]
    spiked = [m / (1 / (k[i] - np.delete(k, i))).sum() for i in range(r)]
    return np.array([trace_shift, noise_reduction, spiked])


def one_matrix(job):
    panel, number, name, starts = job
    a, m = spectrum(panel, name), WIDTH[1]
    out = np.empty((starts, len(METHODS), TARGETS))
    for s in range(starts):
        Omega = gaussian_start(len(a), m, panel, number, 1, s)
        k = linalg.eigvalsh(Omega.T @ (a[:, None] * Omega) / m)[::-1]
        out[s] = published_estimates(k, len(a))
    return out


def main():
    parser = command_line(__doc__)
    parser.add_argument('--starts', type=int, default=64)
    args = parser.parse_args()
    names, tic = test_matrices(), time.time()
    estimates = np.array(parallel(one_matrix, [(*matrix, args.starts) for matrix in names], args.workers, chunksize=2))
    save(args.out, 'published_q1.npz', group=[x[0] for x in names], name=[x[2] for x in names],
         estimates=estimates.astype(np.float32), methods=METHODS, passes=1, width=WIDTH[1])
    print(f'{len(names)} matrices, {args.starts} starts, {time.time() - tic:.0f} s')


if __name__ == '__main__':
    main()
