"""Main comparison: 214 test matrices, one to four passes, 64 starts, all methods on the same starts.

    python -m experiments.comparison 1 2 3 4          writes comparison_q1.npz, ..., comparison_q4.npz

Each file has
    theta        matrices x 21: leading eigenvalues
    estimates    matrices x starts x methods x 20: estimates in the order of the ordinary values
    multiplier   matrices x starts x 20: the multiplier rho that belongs to the size-matched value (nan if there is no correction)
    gap          matrices x starts x 20: observed gap ell_i - ell_(i+1)
"""
import time

import numpy as np

from experiments.common import (TARGETS, WIDTH, command_line, diagonal_sketch, gaussian_start, parallel, save, spectrum,
                                test_matrices)

METHODS = ('ordinary', 'jackknife', 'unit', 'matched')


def one_start(a, Omega, q):
    """Estimates of all methods, fitted multipliers and observed gaps for one start"""
    sketch = diagonal_sketch(a, Omega, q)
    unit = [sketch.unit(i) for i in range(TARGETS)]
    matched = [sketch.matched(i) for i in range(TARGETS)]
    multiplier = np.full(TARGETS, np.nan)
    for i, value in enumerate(matched):
        if not sketch.tied(i) and value + sketch.nu > sketch.ell[i]:
            multiplier[i] = sketch.multiplier(i, value + sketch.nu)
    estimates = np.array([sketch.ordinary(TARGETS), sketch.jackknife(TARGETS), unit, matched])
    return estimates, multiplier, sketch.ell[:TARGETS] - sketch.ell[1:TARGETS + 1]


def one_matrix(job):
    panel, number, name, q, starts = job
    a = spectrum(panel, name)
    runs = [one_start(a, gaussian_start(len(a), WIDTH[q], panel, number, q, s), q) for s in range(starts)]
    return a[:TARGETS + 1], *map(np.array, zip(*runs))


def main():
    parser = command_line(__doc__)
    parser.add_argument('passes', type=int, nargs='+', choices=(1, 2, 3, 4))
    parser.add_argument('--starts', type=int, default=64)
    args = parser.parse_args()
    names = test_matrices()
    for q in args.passes:
        tic = time.time()
        jobs = [(*matrix, q, args.starts) for matrix in names]
        theta, estimates, multiplier, gap = map(np.array, zip(*parallel(one_matrix, jobs, args.workers, chunksize=2)))
        save(args.out, f'comparison_q{q}.npz', group=[x[0] for x in names], name=[x[2] for x in names], theta=theta,
             estimates=estimates, multiplier=multiplier, gap=gap, methods=METHODS, passes=q, width=WIDTH[q])
        print(f'q={q}: {len(names)} matrices, {args.starts} starts, {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
