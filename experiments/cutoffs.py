"""Both equations with other cutoffs i_1: only the pairs below i_1 enter the sums. The paper uses i_1 = i + 1.

    python -m experiments.cutoffs 1 2 3 4           writes cutoffs_q1.npz, ..., cutoffs_q4.npz

The matrices are those of all three groups, and the starts are those of experiments/comparison.py. Each file has the array
    loss       matrices x list lengths x starts x 7
Its last axis has the ordinary value, and then the unit and the size-matched equation for i_1 = i, for i_1 = i + 1 and for
i_1 = i + 2.
"""
import time

import numpy as np

from analysis.estimates import LENGTHS, losses
from experiments.common import (TARGETS, THIRD_GROUP, WIDTH, command_line, diagonal_sketch, gaussian_start, parallel, save, spectrum,
                                test_matrices)

LEFT_OUT = (0, 1, 2)                        # i_1 - i, the number of lower pairs that are left out
METHODS = ('ordinary', *(f'{equation}, i_1 = i + {k}' for k in LEFT_OUT for equation in ('unit', 'matched')))


def one_matrix(job):
    """list lengths x starts x methods"""
    panel, number, name, q, starts = job
    a = spectrum(panel, name)
    estimates = np.empty((starts, len(METHODS), TARGETS))
    for s in range(starts):
        sketch = diagonal_sketch(a, gaussian_start(len(a), WIDTH[q], panel, number, q, s), q)
        estimates[s] = [sketch.ordinary(TARGETS), *([equation(i, i + k) for i in range(TARGETS)] for k in LEFT_OUT
                                                    for equation in (sketch.unit, sketch.matched))]
    return losses(estimates[None], a[None])[0]


def main():
    parser = command_line(__doc__)
    parser.add_argument('passes', type=int, nargs='+', choices=(1, 2, 3, 4))
    parser.add_argument('--starts', type=int, default=64)
    args = parser.parse_args()
    names = test_matrices() + test_matrices(THIRD_GROUP)
    for q in args.passes:
        tic = time.time()
        loss = np.array(parallel(one_matrix, [(*matrix, q, args.starts) for matrix in names], args.workers, chunksize=2))
        save(args.out, f'cutoffs_q{q}.npz', group=[x[0] for x in names], name=[x[2] for x in names], loss=loss, lengths=LENGTHS,
             methods=METHODS, passes=q, width=WIDTH[q])
        print(f'q={q}: {len(names)} matrices, {args.starts} starts, {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
