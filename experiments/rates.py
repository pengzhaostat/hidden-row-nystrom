"""Known spectra: errors of the largest eigenvalue against the width m.

    python -m experiments.rates                     writes rates_{design}.npz for all designs
    python -m experiments.rates q1_flat q1_exp      only these designs

The designs are power laws j^(-a), exponential decay, a broad background and a flat background (see DESIGNS). For every width m
a file has
    m{m}        starts x columns: four estimates of theta_1, the spread, the first-order missing amount divided by theta_1, and
                the size-matched spread
    theta_m{m}  the largest eigenvalue

A level with k >= m equal eigenvalues enters the trial inner products only through the m x m Gram matrix of its rows. So its k
rows are replaced by the triangular (Bartlett) factor of that Gram matrix. This does not change the law of the estimates.
"""
import time

import numpy as np

from experiments.common import command_line, diagonal_sketch, parallel, save, spread

COLUMNS = ('ordinary', 'jackknife', 'unit', 'matched', 'spread', 'first-order missing amount', 'matched spread')


def power_law(alpha, n=2000):
    return lambda m: (np.arange(1, n + 1.) ** -alpha, [])


def exponential(rate, n):
    return lambda m: (np.exp(-rate * np.arange(n)), [])


def broad(m):
    """Two leading eigenvalues over m^2 copies of each of four levels"""
    unit = 2 * np.sqrt(m)
    return np.array([1.6 * unit, unit]), [(level, m * m) for level in (1., .37, .11, 0.)]


def flat(m):
    """One leading eigenvalue over m^2 equal eigenvalues"""
    return np.array([1.]), [(4. / m, m * m)]


ALL = (16, 24, 32, 48, 64, 96, 128)
DESIGNS = {                                 # passes, spectrum for a given width, widths, starts, seed
    'q1_a1.5': (1, power_law(1.5), ALL, 1000, 0),
    'q1_a2.0': (1, power_law(2.0), ALL, 1000, 1),
    'q1_flat': (1, flat, ALL[:6], 1000, 2),
    'q2_a0.6': (2, power_law(0.6), ALL[:5], 1000, 3),
    'q2_a1.2': (2, power_law(1.2), ALL, 1000, 4),
    'q2_broad': (2, broad, ALL, 1000, 5),
    'q3_a0.6': (3, power_law(0.6), ALL[:4], 600, 6),
    'q3_a1.2': (3, power_law(1.2), ALL[:3], 600, 7),
    'q1_exp': (1, exponential(.3, 400), (16, 32, 64), 1000, 8),
}


def bartlett(rng, k, m):
    """Upper triangular factor with the same law of the Gram matrix as k rows of m standard normal numbers"""
    R = np.triu(rng.standard_normal((m, m)), 1)
    R[np.arange(m), np.arange(m)] = np.sqrt(rng.chisquare(k - np.arange(m)))
    return R


def one_start(job):
    design, m, s = job
    q, spectrum, _, _, seed = DESIGNS[design]
    rng = np.random.default_rng([20261230, seed, m, s])
    a, levels = spectrum(m)
    Omega = rng.standard_normal((len(a), m))
    if levels:
        a = np.r_[a, np.repeat([level for level, _ in levels], m)]
        Omega = np.vstack([Omega] + [bartlett(rng, k, m) for _, k in levels])
    sketch = diagonal_sketch(a, Omega, q, nu=0.0)
    return [sketch.ordinary(1)[0], sketch.jackknife(1)[0], sketch.unit(0), sketch.matched(0), *spread(a, Omega, q)]


def main():
    parser = command_line(__doc__)
    parser.add_argument('designs', nargs='*', metavar='design', help='one of ' + ', '.join(DESIGNS))
    args = parser.parse_args()
    for design in args.designs or DESIGNS:
        q, spectrum, widths, starts, _ = DESIGNS[design]
        out, tic = {}, time.time()
        for m in widths[::-1]:
            jobs = [(design, m, s) for s in range(starts)]
            out[f'm{m}'] = np.array(parallel(one_start, jobs, args.workers, chunksize=max(1, starts // (8 * args.workers))))
            out[f'theta_m{m}'] = theta = spectrum(m)[0][0]
            error = ((out[f'm{m}'][:, :4] - theta) ** 2).mean(0)
            print(f'{design}, m={m}: mean squared error divided by the ordinary one: '
                  + ', '.join(f'{name} {x:.4f}' for name, x in zip(COLUMNS[1:4], error[1:] / error[0])), flush=True)
        save(args.out, f'rates_{design}.npz', widths=widths, passes=q, columns=COLUMNS, **out)
        print(f'{design}: {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
