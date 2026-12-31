"""Known spectra: errors of the largest eigenvalue against the width m.

    python -m experiments.rates                     writes rates_{design}.npz for the three designs
    python -m experiments.rates q1_exp              only this design

The designs are polynomial decay j^(-a) and exponential decay (see DESIGNS). For every width m a file has
    m{m}        starts x methods: estimates of theta_1
    theta_m{m}  the largest eigenvalue
"""
import time

import numpy as np

from experiments.common import command_line, diagonal_sketch, parallel, save

COLUMNS = ('ordinary', 'jackknife', 'unit', 'matched')
WIDTHS = (16, 24, 32, 48, 64, 96, 128)
STARTS = 1000
DESIGNS = {                                 # passes, eigenvalues, widths, seed
    'q1_a1.5': (1, np.arange(1, 2001.) ** -1.5, WIDTHS, 0),
    'q2_a1.2': (2, np.arange(1, 2001.) ** -1.2, WIDTHS, 4),
    'q1_exp': (1, np.exp(-.3 * np.arange(400)), (16, 32, 64), 8),
}


def one_start(job):
    design, m, s = job
    q, a, _, seed = DESIGNS[design]
    Omega = np.random.default_rng([20261230, seed, m, s]).standard_normal((len(a), m))
    sketch = diagonal_sketch(a, Omega, q, nu=0.0)
    return [sketch.ordinary(1)[0], sketch.jackknife(1)[0], sketch.unit(0), sketch.matched(0)]


def main():
    parser = command_line(__doc__)
    parser.add_argument('designs', nargs='*', metavar='design', help='one of ' + ', '.join(DESIGNS))
    args = parser.parse_args()
    for design in args.designs or DESIGNS:
        q, a, widths, _ = DESIGNS[design]
        out, tic = {}, time.time()
        for m in widths[::-1]:
            jobs = [(design, m, s) for s in range(STARTS)]
            out[f'm{m}'] = np.array(parallel(one_start, jobs, args.workers, chunksize=max(1, STARTS // (8 * args.workers))))
            out[f'theta_m{m}'] = a[0]
            error = ((out[f'm{m}'] - a[0]) ** 2).mean(0)
            print(f'{design}, m={m}: mean squared error divided by the ordinary one: '
                  + ', '.join(f'{name} {x:.4f}' for name, x in zip(COLUMNS[1:], error[1:] / error[0])), flush=True)
        save(args.out, f'rates_{design}.npz', widths=widths, passes=q, columns=COLUMNS, **out)
        print(f'{design}: {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
