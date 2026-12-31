"""Three equal leading eigenvalues, theta_1 = theta_2 = theta_3 = 1, above the background 0.7 j^(-1.5), j <= 8 m, for one pass.

    python -m experiments.ties                      writes ties_m32.npz, ..., ties_m512.npz
    python -m experiments.ties 32 64                only these widths

Each file has the array
    errors    sketches x draws x methods: estimate of the largest eigenvalue minus one
The rows of the background are drawn once for each sketch, and the three leading rows ten times.
"""
import time

import numpy as np

from experiments.common import command_line, parallel, save
from hidden_row import Sketch

SKETCHES = {32: 2800, 64: 2800, 128: 1400, 256: 700, 512: 196}          # width: number of background sketches
EQUAL, DRAWS = 3, 10
COLUMNS = ('ordinary', 'unit', 'matched')


def one_sketch(job):
    """draws x methods"""
    m, number, draws = job
    rng = np.random.default_rng([20270102, m, number])
    b = .7 * np.arange(1, 8 * m + 1.) ** -1.5
    W, out = rng.standard_normal((8 * m, m)), []
    background = [(W * w[:, None]).T @ W for w in (b, b * b, np.ones_like(b))]
    for _ in range(draws):
        X = rng.standard_normal((EQUAL, m))
        sketch = Sketch.from_gram_matrices(*(M + X.T @ X for M in background))
        out.append([sketch.ordinary(1)[0], sketch.unit(0), sketch.matched(0)])
    return np.array(out) - 1


def main():
    parser = command_line(__doc__)
    parser.add_argument('widths', type=int, nargs='*', metavar='width', help='one of ' + ', '.join(map(str, SKETCHES)))
    args = parser.parse_args()
    for m in args.widths or SKETCHES:
        tic = time.time()
        errors = np.array(parallel(one_sketch, [(m, k, DRAWS) for k in range(SKETCHES[m])], args.workers, chunksize=4))
        save(args.out, f'ties_m{m}.npz', errors=errors, columns=COLUMNS, passes=1, width=m)
        print(f'm={m}: {errors.shape[0] * errors.shape[1]} starts, {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
