"""Accuracy of the implementation: double precision against 250 digits for 14 test matrices and one to four passes.

    python -m experiments.precision                 writes precision.npz

For one start of each case, the ten leading ordinary, unit and size-matched values are computed twice: with hidden_row.py, and from
the definitions of the paper with the columns of K = [Omega, A Omega, ...] and 250 digits. The file has for every case
    relative_gap      10 x 2: (ell_i - ell_(i+1)) / ell_i and (ell_i - ell_(i+2)) / ell_i for the ten values
    missing           relative error of the ordinary value
    difference        10 x 3: difference of the two computations divided by the eigenvalue
    smallest_block    smallest singular value of the blocks B_l of the Lanczos recurrence, divided by the largest eigenvalue
Needs mpmath and gmpy2. About six minutes with seven processes.
"""
import time

import gmpy2
import mpmath as mp
import numpy as np

from experiments.common import WIDTH, command_line, diagonal_sketch, gaussian_start, parallel, save, spectrum, test_matrices
from hidden_row import TIE

DIGITS, TARGETS = 250, 10
gmpy2.get_context().precision = 1000
mp.mp.dps = DIGITS

CASES = [
    # a block of the Lanczos recurrence is singular to rounding error, or nearly so
    ('D', 'periodic kernel'), ('A', 'gisette_RBF_median_128'), ('B', 'gisette_RBF_median_128'), ('C', 'protein_RBF_median_128'),
    # nearly equal Nyström values
    ('A', 'gisette_RBF_median_32'), ('A', 'connect-4_RBF_median_128'), ('B', 'connect-4_RBF_median_128'), ('D', 'near identity'),
    # drawn at random from the four panels
    ('A', 'E2006-tfidf_RBF_median_2'), ('B', 'mushrooms_RBF_median_2'), ('C', 'letter_RBF_median_2'), ('D', 'hastie rbf'),
    ('D', 'factor sample cov'), ('D', 's-curve laplace')]


def as_integers(x, bits):
    """x 2^bits as integers. This is exact for double precision numbers of at least 2^(53 - bits) in absolute value."""
    return [gmpy2.mpz(gmpy2.mpfr(float(v)) * gmpy2.mpfr(2) ** bits) for v in x]


def moments(a, Omega, highest):
    """The m x m matrices Omega' diag(a)^p Omega for p = 0, ..., highest, from exact integers"""
    m = Omega.shape[1]
    weights, columns = as_integers(a, 200), [as_integers(Omega[:, j], 100) for j in range(m)]
    out, weighted = [], columns
    for p in range(highest + 1):
        scale, M = mp.mpf(2) ** (200 + 200 * p), [[None] * m for _ in range(m)]
        for i in range(m):
            for j in range(i, m):
                M[i][j] = M[j][i] = mp.mpf(int(sum(map(gmpy2.mul, columns[i], weighted[j])))) / scale
        out.append(M)
        weighted = [list(map(gmpy2.mul, column, weights)) for column in weighted]
    return out


def nystrom_pairs(C, T):
    """Eigenvalues in decreasing order and coefficient vectors c_k of T c = ell C c with c_k'C c_k = 1"""
    N = C.rows
    L, inverse = mp.cholesky(C), mp.matrix(N, N)
    for j in range(N):
        for i in range(j, N):
            inverse[i, j] = (mp.mpf(i == j) - mp.fsum(L[i, k] * inverse[k, j] for k in range(j, i))) / L[i, i]
    H = inverse * T * inverse.T
    values, V = mp.eigsy((H + H.T) / 2)
    order = sorted(range(N), key=lambda k: -values[k])
    vectors = inverse.T * V
    return [values[k] for k in order], [[vectors[r, k] for r in range(N)] for k in order]


def bisection(f, low, high):
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if f(middle) < 0 else (low, middle)
    return (low + high) / 2


def exact_values(a, Omega, q):
    """Ordinary, unit and size-matched values of diag(a) from the definitions"""
    m, N = Omega.shape[1], q * Omega.shape[1]
    M = moments(a, Omega, 2 * q)
    C, T, S = (mp.matrix(N, N) for _ in range(3))
    for matrix, power in ((C, 1), (T, 2), (S, 0)):
        for r in range(N):
            for s in range(N):
                matrix[r, s] = M[r // m + s // m + power][r % m][s % m]
    ell, c = nystrom_pairs(C, T)
    tolerance = TIE * np.finfo(float).eps * a.sum()         # for equal values, as in diagonal_sketch
    Sc = [[mp.fsum(S[r, s] * vector[s] for s in range(N)) for r in range(N)] for vector in c]

    def equal(k):
        return ell[k] - ell[k + 1] <= tolerance

    out = []
    for i in range(TARGETS):
        if equal(i) or (i > 0 and equal(i - 1)):            # a repeated value is not corrected
            out.append([ell[i]] * 3)
            continue
        lower = range(i + 1 if equal(i + 1) else i + 2, N)  # the next lower pair is left out if it is unique
        d = {k: 1 / (ell[i] - ell[k]) for k in lower}
        # coefficients of S1, S2, S3 in powers of t. S3 = tr P(t) W S W P(t)' with W = sum_k d_k c_k c_k'
        s1, s2, s3 = ([mp.mpf(0)] * (2 * q - 1) for _ in range(3))
        W = [[mp.fsum(d[k] * c[k][r] * c[k][s] for k in lower) for s in range(N)] for r in range(N)]
        WS = [[mp.fsum(d[k] * c[k][r] * Sc[k][s] for k in lower) for s in range(N)] for r in range(N)]
        for x in range(q):
            for y in range(q):
                for k in lower:
                    product = mp.fsum(c[k][x * m + r] * c[k][y * m + r] for r in range(m))
                    s1[x + y] += product * d[k]
                    s2[x + y] += product * d[k] ** 2
                s3[x + y] += mp.fsum(WS[x * m + r][s] * W[s][y * m + r] for r in range(m) for s in range(N))
        R = 1 / mp.fsum(c[i][r] * Sc[i][r] for r in range(N))

        def polynomial(coefficients, t):
            return mp.polyval(coefficients[::-1], t)

        def unit_root(rho):
            def f(t):
                return rho * t * (t - ell[i]) * polynomial(s1, t) - 1
            h = 1 / (rho * ell[i] * polynomial(s1, ell[i]))
            while f(ell[i] + h) < 0:
                h *= 2
            return bisection(f, ell[i], ell[i] + h)

        def F(t):
            return t * (t - ell[i]) * (R * polynomial(s3, t) - polynomial(s2, t)) - (t - R) * polynomial(s1, t)

        low, high = unit_root(2), unit_root(mp.mpf(1) / 2)
        if high <= low or F(low) >= 0:
            matched = low
        else:
            matched = high if F(high) <= 0 else bisection(F, low, high)
        out.append([ell[i], unit_root(1), matched])
    return out


def one_case(job):
    """smallest block, relative gaps, missing amounts and differences"""
    panel, number, name, q = job
    a = spectrum(panel, name)
    Omega = gaussian_start(len(a), WIDTH[q], panel, number, q, 0)
    sketch = diagonal_sketch(a, Omega, q)
    double = np.array([sketch.ordinary(TARGETS), [sketch.unit(i) for i in range(TARGETS)],
                       [sketch.matched(i) for i in range(TARGETS)]]).T
    exact = exact_values(a, Omega, q)
    theta, ordinary = np.sort(a)[::-1][:TARGETS], sketch.ordinary(TARGETS + 2)
    gap = np.transpose([1 - ordinary[k:TARGETS + k] / ordinary[:TARGETS] for k in (1, 2)])
    block = min((np.linalg.svd(B, compute_uv=False)[-1] for B in sketch.B), default=np.nan) / a.max()
    missing = [float(mp.mpf(float(t)) - x[0]) / t for t, x in zip(theta, exact)]
    difference = [[abs(float(mp.mpf(float(y)) - x)) / t for y, x in zip(*rows)] for t, *rows in zip(theta, double, exact)]
    return block, gap, missing, difference


def main():
    args = command_line(__doc__).parse_args()
    tic, numbers = time.time(), {(panel, name): number for panel, number, name in test_matrices()}
    jobs = [(panel, numbers[panel, name], name, q) for q in (2, 3, 4, 1) for panel, name in CASES]
    block, gap, missing, difference = map(np.array, zip(*parallel(one_case, jobs, args.workers)))
    save(args.out, 'precision.npz', group=[x[0] for x in jobs], name=[x[2] for x in jobs], passes=[x[3] for x in jobs],
         smallest_block=block, relative_gap=gap, missing=missing, difference=difference,
         methods=('ordinary', 'unit', 'matched'), digits=DIGITS)
    print('largest relative difference: ' + ', '.join(f'{name} {x:.1e}' for name, x in zip(
        ('ordinary', 'unit', 'size-matched'), difference.max((0, 1)))) + f'; {time.time() - tic:.0f} s')


if __name__ == '__main__':
    main()
