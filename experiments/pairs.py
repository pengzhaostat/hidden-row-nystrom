"""Two leading eigenvalues 1 and 1 - x s above three fixed backgrounds, 25,600 starts.

    python -m experiments.pairs                     writes pairs_{design}_x{x}.npz for all designs and distances
    python -m experiments.pairs power1              only this design

The unit of distance s is the root mean squared error of the unit equation, to first order, for a single eigenvalue equal to one
above the same background. It comes from 400 separate starts. Each file has
    errors    starts x columns: estimate minus eigenvalue, for each eigenvalue and for the mean of the pair
The entries marked with "group" use the sums over the pairs below both eigenvalues.
"""
import time

import numpy as np

from experiments.common import command_line, diagonal_sketch, parallel, save, spread

DESIGNS = {                                 # passes, width, background, distances x, seed
    'power1': (1, 64, .7 * np.arange(1, 513.) ** -1.5, (0, .5, 1, 1.5, 2, 3, 4, 6, 8), 0),
    'power2': (2, 32, .7 * np.arange(1, 257.) ** -1.2, (0, 1, 2, 4, 8), 1),
    'broad2': (2, 32, np.repeat([1., .37, .11], 192) / (2 * 32 ** (1 / 3)), (0, 1, 2, 4, 8), 2),
}
COLUMNS = ('ordinary 1', 'ordinary 2', 'ordinary mean', 'unit 1', 'unit 2', 'unit mean, group', 'matched 1', 'matched 2',
           'matched mean, group', 'unit 1, group', 'matched 1, group')


def single_eigenvalue(job):
    """Spread and first-order missing amount for one eigenvalue equal to one above the background"""
    design, s = job
    q, m, background, _, seed = DESIGNS[design]
    a = np.r_[1., background]
    return spread(a, np.random.default_rng([20261231, seed, s]).standard_normal((len(a), m)), q)[:2]


def distance_unit(design, workers, starts=400):
    """The distance s, and the average of the spread with the squared missing amount as weight"""
    kappa, missing = np.array(parallel(single_eigenvalue, [(design, s) for s in range(starts)], workers, chunksize=20)).T
    weight = missing ** 2
    return np.sqrt(2 * (kappa * weight).mean() / DESIGNS[design][1]), (kappa * weight).sum() / weight.sum()


def one_start(job):
    design, x, s, unit_of_distance = job
    q, m, background, _, seed = DESIGNS[design]
    theta = np.array([1., 1 - x * unit_of_distance])
    a = np.r_[theta, background]
    rng = np.random.default_rng([20270101, seed, int(round(1000 * x)), s])
    sketch = diagonal_sketch(a, rng.standard_normal((len(a), m)), q, nu=0.0)
    ordinary = sketch.ordinary(2)
    row = [*(ordinary - theta), ordinary.mean() - theta.mean()]
    first_in_group = []
    for equation in (sketch.unit, sketch.matched):
        first, second, grouped = equation(0), equation(1), equation(0, last=1)
        row += [first - theta[0], second - theta[1], (grouped + second) / 2 - theta.mean()]
        first_in_group.append(grouped - theta[0])
    return row + first_in_group


def main():
    parser = command_line(__doc__)
    parser.add_argument('designs', nargs='*', metavar='design', help='one of ' + ', '.join(DESIGNS))
    parser.add_argument('--starts', type=int, default=25600)
    args = parser.parse_args()
    for design in args.designs or DESIGNS:
        q, m, _, distances, _ = DESIGNS[design]
        unit_of_distance, kappa = distance_unit(design, args.workers)
        for x in distances:
            tic = time.time()
            jobs = [(design, x, s, unit_of_distance) for s in range(args.starts)]
            errors = np.array(parallel(one_start, jobs, args.workers, chunksize=max(1, args.starts // (16 * args.workers))))
            save(args.out, f'pairs_{design}_x{x:g}.npz', errors=errors, columns=COLUMNS, passes=q, width=m, x=float(x),
                 distance_unit=unit_of_distance, spread=kappa)
            print(f'{design}, x={x:g}: {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
