"""Size-matched equation with other brackets: the root is sought between t_c and t_(1/c). The paper uses c = 2.

    python -m experiments.brackets 1 2 3 4          writes brackets_q1.npz, ..., brackets_q4.npz

The starts are the first 16 of experiments/comparison.py. Each file has the arrays
    ordinary    matrices x starts x 20
    matched     matrices x starts x brackets x 20, for the values c in the array `bracket`
"""
import time

import numpy as np

from experiments.common import (TARGETS, WIDTH, command_line, diagonal_sketch, gaussian_start, parallel, save, spectrum,
                                test_matrices)

BRACKETS = (1.5, 2.0, 3.0)


def one_matrix(job):
    panel, number, name, q, starts = job
    a = spectrum(panel, name)
    ordinary, matched = np.empty((starts, TARGETS)), np.empty((starts, len(BRACKETS), TARGETS))
    for s in range(starts):
        sketch = diagonal_sketch(a, gaussian_start(len(a), WIDTH[q], panel, number, q, s), q)
        ordinary[s] = sketch.ordinary(TARGETS)
        matched[s] = [[sketch.matched(i, lower=1 / c, upper=c) for i in range(TARGETS)] for c in BRACKETS]
    return a[:TARGETS + 1], ordinary, matched


def main():
    parser = command_line(__doc__)
    parser.add_argument('passes', type=int, nargs='+', choices=(1, 2, 3, 4))
    parser.add_argument('--starts', type=int, default=16)
    args = parser.parse_args()
    names = test_matrices()
    for q in args.passes:
        tic = time.time()
        jobs = [(*matrix, q, args.starts) for matrix in names]
        theta, ordinary, matched = map(np.array, zip(*parallel(one_matrix, jobs, args.workers, chunksize=2)))
        save(args.out, f'brackets_q{q}.npz', group=[x[0] for x in names], name=[x[2] for x in names], theta=theta,
             ordinary=ordinary, matched=matched, bracket=BRACKETS, passes=q, width=WIDTH[q])
        print(f'q={q}: {len(names)} matrices, {args.starts} starts, {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
