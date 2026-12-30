"""Two equal leading eigenvalues, theta_1 = theta_2 = 1, above the background 0.7 j^(-1.5), j <= 8 m, for one pass.

    python -m experiments.ties                      writes ties_m16.npz, ..., ties_m1024.npz
    python -m experiments.ties 16 32                only these widths

Each file has the array
    values    sketches x draws x columns: the number of the sketch, tr A, the spread, and the errors of the estimates

Method. One Gaussian matrix for the background gives the matrices C0, T0, S0. They are transformed once, with a basis V such that
V'C0 V = I and V'T0 V = diag(h). Then several draws of the two leading rows are added. With X = V'[w_1, w_2] and J = V'S0 V the
matrices of a draw are
    C = I + X X',    T = diag(h) + X X',    S = J + X X',
so a draw changes the background by rank two and costs O(m^2) operations:

1. T y = l C y holds for y = (1 - l) (l - h)^(-1) X a, where a is an eigenvector of X' diag(1 / (l - h)) X with eigenvalue
   1 / (1 - l). This gives the two leading pairs.
2. The sums need L = sum_k y_k y_k' / (l - l_k) over the lower pairs. The projection that removes the leading pairs and the
   Woodbury formula give L = diag(1 / (l - h)) + A B' with at most seven columns in A and B.
3. With Q = V'V the sums are S1 = tr(Q L), S2 = tr(Q L C L) and S3 = tr(Q L S L).
"""
import time

import numpy as np
from scipy import linalg
from scipy.optimize import brentq

from experiments.common import command_line, parallel, save

DRAWS = {16: (400, 100), 32: (400, 100), 64: (300, 100), 128: (150, 200), 256: (100, 300), 512: (80, 400),
         1024: (60, 600)}                   # width: sketches of the background, draws of the leading rows for each of them
COLUMNS = ('sketch', 'tr A', 'spread', 'ordinary 1', 'ordinary 2', 'ordinary mean',
           *(f'{equation} {target}, {group}' for group in ('no group', 'group') for target in ('1', '2', 'mean')
             for equation in ('unit', 'matched')))


class Background:
    """The matrices of one background sketch in the basis V"""

    def __init__(self, m, k):
        self.rng = np.random.default_rng([20270102, m, k])
        b = .7 * np.arange(1, 8 * m + 1.) ** -1.5
        W = self.rng.standard_normal((8 * m, m))
        C0, T0, S0 = ((W * w[:, None]).T @ W for w in (b, b * b, np.ones_like(b)))
        self.m = m
        self.h, self.V = linalg.eigh(T0, C0)
        self.Q, self.J = self.V.T @ self.V, self.V.T @ S0 @ self.V
        self.QJ, self.diagonal = self.Q * self.J, np.diag(self.Q).copy()
        g = 1 / (1 - self.h)
        self.trace = self.diagonal @ g                                              # tr A and the spread at t = 1
        self.spread = m * (g @ (self.Q * self.Q) @ g) / self.trace ** 2

    def draw(self):
        return self.V.T @ self.rng.standard_normal((self.m, 2))


def leading_pairs(X, h):
    """The two leading eigenvalues, and the matrix of their vectors y with y'C y = 1"""
    def inner(s):
        return (X / (s - h)[:, None]).T @ X

    values, vectors = [], []
    for j in (0, 1):
        l = brentq(lambda s: 1 - 1 / np.linalg.eigvalsh(inner(s))[1 - j] - s, max(h.max() + 1e-9, .5), 1 - 1e-13,
                   xtol=1e-15, rtol=1e-15)
        y = (X @ np.linalg.eigh(inner(l))[1][:, 1 - j]) * (1 - l) / (l - h)
        values.append(l)
        vectors.append(y / np.sqrt(1 + y @ y))
    return values, np.stack(vectors, 1)


def lower_sums(sketch, X, l, R, extra=None):
    """S1, S2, S3 for the ordinary value l. The sums run over the pairs below both leading ones, whose vectors are the columns of
    R. If extra = (y, d) is given, the pair with vector y and difference d of the ordinary values is added."""
    g = 1 / (l - sketch.h)
    P = R + X @ (X.T @ R)
    GP, GX = g[:, None] * P, g[:, None] * X
    projected = GX - R @ (P.T @ GX)
    right = g[:, None] * (X - P @ (R.T @ X))
    right = right - R @ (P.T @ right)
    woodbury = np.eye(2) - (1 - l) * X.T @ projected
    A = [-R, -GP + R @ (P.T @ GP), (1 - l) * projected @ np.linalg.inv(woodbury)]
    B = [GP, R, right]
    if extra:
        y, difference = extra
        A.append(y[:, None] / difference)
        B.append(y[:, None])
    A, B = np.concatenate(A, 1), np.concatenate(B, 1)
    QA, XB, GG = sketch.Q @ A, X.T @ B, np.sum((sketch.Q @ GX) * GX)

    def quadratic(diagonal_part, MB):
        """tr(Q L M L) from the part without A and B, and the product M B"""
        return diagonal_part + 2 * np.sum((g[:, None] * MB) * QA) + np.trace((B.T @ MB) @ (A.T @ QA))

    S1 = sketch.diagonal @ g + np.sum(QA * B)
    S2 = quadratic(sketch.diagonal @ (g * g) + GG, B + X @ XB)
    S3 = quadratic(g @ sketch.QJ @ g + GG, sketch.J @ B + X @ XB)
    return S1, S2, S3


def solve(l, R_i, S1, S2, S3):
    """The unit and the size-matched value for one pass"""
    def unit_root(rho):
        return (l + np.sqrt(l * l + 4 / (rho * S1))) / 2

    def F(t):
        return t * (t - l) * (R_i * S3 - S2) - (t - R_i) * S1

    low, high = unit_root(2.), unit_root(.5)
    if F(low) >= 0:
        matched = low
    elif F(high) <= 0:
        matched = high
    else:
        matched = brentq(F, low, high, xtol=1e-15, rtol=1e-15)
    return unit_root(1.), matched


def one_draw(sketch):
    """Errors of the ordinary values and of both equations, without a group and with the group {1, 2}"""
    X = sketch.draw()
    ell, R = leading_pairs(X, sketch.h)
    rayleigh = [1 / (y @ (sketch.J @ y) + np.sum((X.T @ y) ** 2)) for y in R.T]
    grouped = [solve(ell[i], rayleigh[i], *lower_sums(sketch, X, ell[i], R)) for i in (0, 1)]
    first = solve(ell[0], rayleigh[0], *lower_sums(sketch, X, ell[0], R, extra=(R[:, 1], ell[0] - ell[1])))
    row = [ell[0] - 1, ell[1] - 1, np.mean(ell) - 1]
    for one, two in ((first, grouped[1]), grouped):
        row += [one[0] - 1, one[1] - 1, two[0] - 1, two[1] - 1, (one[0] + two[0]) / 2 - 1, (one[1] + two[1]) / 2 - 1]
    return row


def one_sketch(job):
    m, k, draws = job
    sketch = Background(m, k)
    return [[k, sketch.trace, sketch.spread, *one_draw(sketch)] for _ in range(draws)]


def main():
    parser = command_line(__doc__)
    parser.add_argument('widths', type=int, nargs='*', metavar='width', help='one of ' + ', '.join(map(str, DRAWS)))
    args = parser.parse_args()
    for m in args.widths or DRAWS:
        tic, (sketches, draws) = time.time(), DRAWS[m]
        values = np.array(parallel(one_sketch, [(m, k, draws) for k in range(sketches)], args.workers))
        save(args.out, f'ties_m{m}.npz', values=values, columns=COLUMNS, passes=1, width=m)
        print(f'm={m}: {sketches * draws} starts, {time.time() - tic:.0f} s', flush=True)


if __name__ == '__main__':
    main()
