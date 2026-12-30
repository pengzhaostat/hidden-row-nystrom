"""One pass and the largest eigenvalue theta_1 = 1: the constant of the unit equation against simulation.

    python -m experiments.onepass                   writes onepass.npz

Backgrounds: 105 m eigenvalues on 21 equally spaced levels of [0.7 - h, 0.7 + h] with h = 0, 0.02, 0.05, 0.2 (designs h...), and
the power laws j^(-a), 2 <= j <= 50,000, with a = 0.6, 0.8 (designs a...). For every design and width m the file has
    {design}_m{m}               starts x 3: errors of the ordinary, the unit and the size-matched value
    {design}_m{m}_population    nominal error, m / d_eff and v_tail / m, from the spectrum
The rows of one level enter only through a Wishart matrix, which is sampled directly.
"""
import time
import zlib

import numpy as np

from experiments.common import SEED, command_line, parallel, save
from hidden_row import Sketch

DESIGNS = ('h0', 'h0.02', 'h0.05', 'h0.2', 'a0.6', 'a0.8')
WIDTHS = (32, 96)
BLOCKS = 7                                  # every block has its own random numbers


def starts_per_block(design, m):
    return 100 if design[0] == 'a' and m == 96 else 280


def background(design, m):
    """Eigenvalues below the target and their multiplicities"""
    x = float(design[1:])
    if design[0] == 'a':
        levels = np.arange(2, 50001.) ** -x
        return levels, np.ones(len(levels), int)
    if x == 0:
        return np.array([.7]), np.array([105 * m])
    return np.linspace(.7 - x, .7 + x, 21), np.full(21, 5 * m)


def population(design, m):
    """Nominal error, m / d_eff and v_tail / m for theta_1 = 1"""
    levels, count = background(design, m)
    s1, s2 = count @ levels, count @ levels ** 2
    return (1 - s2 / s1) / (1 + m / s1), m * s2 / s1 ** 2, count @ (levels - s1 / count.sum()) ** 2 / m


def wishart(rng, k, m):
    """Sum of k >= m outer products of standard normal vectors in R^m"""
    L = np.tril(rng.standard_normal((m, m)), -1)
    L[np.diag_indices(m)] = np.sqrt(rng.chisquare(k - np.arange(m)))
    return L @ L.T


def gram_matrices(rng, design, m):
    """The matrices C = Omega'A Omega, T = (A Omega)'(A Omega) and S = Omega'Omega of one start"""
    first = rng.standard_normal(m)
    C, T, S = (np.outer(first, first) for _ in range(3))
    levels, count = background(design, m)
    if design[0] == 'a':
        for t in np.array_split(levels, 10):
            X = rng.standard_normal((len(t), m))
            for power, H in ((1, C), (2, T), (0, S)):
                H += (X.T * t ** power) @ X
    else:
        for t, k in zip(levels, count):
            W = wishart(rng, k, m)
            for power, H in ((1, C), (2, T), (0, S)):
                H += t ** power * W
    return C, T, S


def one_block(job):
    design, m, block, starts = job
    rng = np.random.default_rng([SEED, zlib.crc32(design.encode()), m, block])
    out = np.empty((starts, 3))
    for row in out:
        sketch = Sketch.from_gram_matrices(*gram_matrices(rng, design, m))
        row[:] = sketch.ell[0] - 1, sketch.unit(0) - 1, sketch.matched(0) - 1
    return out


def main():
    args = command_line(__doc__).parse_args()
    tic, out = time.time(), {}
    jobs = [(design, m, block, starts_per_block(design, m)) for m in WIDTHS[::-1] for design in DESIGNS[::-1]
            for block in range(BLOCKS)]
    blocks = dict(zip([job[:3] for job in jobs], parallel(one_block, jobs, args.workers)))
    for design in DESIGNS:
        for m in WIDTHS:
            out[f'{design}_m{m}'] = np.concatenate([blocks[design, m, block] for block in range(BLOCKS)])
            out[f'{design}_m{m}_population'] = population(design, m)
    save(args.out, 'onepass.npz', columns=('ordinary', 'unit', 'matched'),
         population=('nominal error', 'm / d_eff', 'v_tail / m'), **out)
    print(f'{time.time() - tic:.0f} s')


if __name__ == '__main__':
    main()
