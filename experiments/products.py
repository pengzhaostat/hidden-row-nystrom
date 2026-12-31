"""More columns and more passes: losses for the figure of the error against the number of products with A.

    python -m experiments.products                  writes products_q1_m96.npz, _q1_m144, _q1_m192, _q3_m48 and _q4_m48

The settings with 48 columns and one or two passes are those of experiments/comparison.py. Each file has the array
    loss    matrices x list lengths x starts x methods (ordinary, unit, size-matched)
The jackknife is not computed here.
"""
import time

import numpy as np

from analysis.estimates import LENGTHS, losses
from experiments.common import TARGETS, command_line, diagonal_sketch, gaussian_start, parallel, save, spectrum, test_matrices

SETTINGS = ((1, 96), (1, 144), (1, 192), (3, 48), (4, 48))          # passes, columns
METHODS = ('ordinary', 'unit', 'matched')


def one_matrix(job):
    """list lengths x starts x methods"""
    panel, number, name, q, m, starts = job
    a = spectrum(panel, name)
    estimates = np.empty((starts, len(METHODS), TARGETS))
    for s in range(starts):
        sketch = diagonal_sketch(a, gaussian_start(len(a), m, panel, number, q, s, m), q)
        estimates[s] = (sketch.ordinary(TARGETS), [sketch.unit(i) for i in range(TARGETS)],
                        [sketch.matched(i) for i in range(TARGETS)])
    return losses(estimates[None], a[None])[0]


def main():
    parser = command_line(__doc__)
    parser.add_argument('--starts', type=int, default=64)
    args = parser.parse_args()
    names = test_matrices()
    for q, m in SETTINGS:
        tic = time.time()
        loss = np.array(parallel(one_matrix, [(*matrix, q, m, args.starts) for matrix in names], args.workers, chunksize=2))
        save(args.out, f'products_q{q}_m{m}.npz', group=[x[0] for x in names], name=[x[2] for x in names], loss=loss,
             lengths=LENGTHS, methods=METHODS, passes=q, width=m)
        print(f'q={q}, {m} columns: {len(names)} matrices, {args.starts} starts, {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
