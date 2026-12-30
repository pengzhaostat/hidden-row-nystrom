"""Checks of hidden_row.py on small matrices against the definitions of the paper.

The reference values use the columns of K = [Omega, A Omega, ..., A^(q-1) Omega] and powers of t. This is accurate enough for the
small matrices here. The matrices are A = diag(a) with a in decreasing order.
"""
import numpy as np
import pytest
from scipy import linalg
from scipy.optimize import brentq

from experiments.common import diagonal_sketch, spread
from hidden_row import Sketch, block_lanczos

SEVERAL_PASSES = pytest.mark.parametrize('q', (1, 2, 3, 4))


def problems(leading, n, m, number=20, seed=1):
    """Spectra with the given leading eigenvalues over a random background in (0.05, 1), and Gaussian starts"""
    rng = np.random.default_rng(seed)
    for _ in range(number):
        background = np.sort(rng.uniform(.05, 1, n - len(leading)))[::-1]
        yield np.r_[leading, background], rng.standard_normal((n, m))


def pencil(a, Omega, q):
    """C = K'AK, T = K'A^2 K, S = K'K, and the pairs of T c = ell C c with c'C c = 1 in decreasing order"""
    K = np.hstack([(a ** j)[:, None] * Omega for j in range(q)])
    C, T, S = (K.T @ ((a ** p)[:, None] * K) for p in (1, 2, 0))
    ell, c = linalg.eigh(T, C)
    return C, T, S, ell[::-1], c[:, ::-1]


def powers(t, m, q):
    """P(t) = [I, t I, ..., t^(q-1) I]"""
    return np.hstack([t ** j * np.eye(m) for j in range(q)])


def three_sums(t, i, last, ell, c, S, m, q):
    d, c = 1 / (ell[i] - ell[last + 1:]), c[:, last + 1:]
    at_t = powers(t, m, q) @ c
    products = at_t.T @ at_t
    return (np.diag(products) * d).sum(), (np.diag(products) * d ** 2).sum(), ((c.T @ S @ c) * products * np.outer(d, d)).sum()


def reference(a, Omega, q, i, last=None):
    """Roots of the unit and of the size-matched equation"""
    last, m = i if last is None else last, Omega.shape[1]
    C, _, S, ell, c = pencil(a, Omega, q)

    def sums(t):
        return three_sums(t, i, last, ell, c, S, m, q)

    def unit_root(rho):
        def f(t):
            return rho * t * (t - ell[i]) * sums(t)[0] - 1
        h = 1 / (rho * ell[i] * sums(ell[i])[0])
        while f(ell[i] + h) < 0:
            h *= 2
        return brentq(f, ell[i], ell[i] + h, xtol=1e-15 * ell[i])

    R = (c[:, i] @ C @ c[:, i]) / (c[:, i] @ S @ c[:, i])

    def F(t):
        S1, S2, S3 = sums(t)
        return t * (t - ell[i]) * (R * S3 - S2) - (t - R) * S1

    low, high = unit_root(2), unit_root(.5)
    if F(low) >= 0:
        return unit_root(1), low
    return unit_root(1), high if F(high) <= 0 else brentq(F, low, high, xtol=1e-15 * ell[i])


@SEVERAL_PASSES
def test_two_identities(q):
    """Theorem 1: both equations hold exactly with the hidden row in place of the traces"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7):
        C, T, S, ell, c = pencil(a, Omega, q)
        for i in range(3):
            theta, omega = a[i], Omega[i]
            Pt = powers(theta, 7, q)
            k = Pt.T @ omega
            C_, T_, S_ = C - theta * np.outer(k, k), T - theta ** 2 * np.outer(k, k), S - np.outer(k, k)
            G = linalg.inv(ell[i] * C_ - T_)
            R = (c[:, i] @ C @ c[:, i]) / (c[:, i] @ S @ c[:, i])
            first, second, third = (omega @ Pt @ M @ Pt.T @ omega for M in (G, G @ C_ @ G, G @ S_ @ G))
            assert theta * (theta - ell[i]) * first == pytest.approx(1, rel=1e-6)
            assert theta * (theta - ell[i]) * (R * third - second) == pytest.approx((theta - R) * first, rel=1e-5)


@SEVERAL_PASSES
def test_estimates(q):
    for a, Omega in problems((4, 2.6, 1.8), 60, 7):
        sketch, ell = diagonal_sketch(a, Omega, q, nu=0), pencil(a, Omega, q)[3]
        for i in range(3):
            unit, matched = reference(a, Omega, q, i)
            tolerance = 1e-5 * (a[i] - ell[i])
            assert sketch.ordinary(3)[i] == pytest.approx(ell[i], abs=tolerance)
            assert sketch.unit(i) == pytest.approx(unit, abs=tolerance)
            assert sketch.matched(i) == pytest.approx(matched, abs=tolerance)


@pytest.mark.parametrize('q', (1, 2, 3))
@pytest.mark.parametrize('size', (2, 3))
def test_group_of_equal_eigenvalues(q, size):
    for a, Omega in problems((4,) * size, 60, 9, number=10):
        sketch, ell = diagonal_sketch(a, Omega, q, nu=0), pencil(a, Omega, q)[3]
        for i in range(size):
            unit, matched = reference(a, Omega, q, i, last=size - 1)
            assert sketch.unit(i, last=size - 1) == pytest.approx(unit, abs=1e-5 * (4 - ell[i]))
            assert sketch.matched(i, last=size - 1) == pytest.approx(matched, abs=1e-5 * (4 - ell[i]))


@SEVERAL_PASSES
def test_sums_from_the_polynomials(q):
    """The stored coefficients give the same sums as the vectors c_k(t) = P(t) c_k"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7, number=5):
        sketch = diagonal_sketch(a, Omega, q)
        for i in range(3):
            d = 1 / (sketch.ell[i] - sketch.ell[i + 1:])
            for t in sketch.ell[i] * np.array((1, 1.01, 1.5)):
                G = sketch.polynomials(t) @ (sketch.C[:, i + 1:] * d)
                expected = (G * G / d).sum(), (G * G).sum(), ((G @ sketch.gram[i + 1:, i + 1:]) * G).sum()
                assert sketch.sums(i, t) == pytest.approx(expected, rel=1e-7)


@SEVERAL_PASSES
def test_jackknife(q):
    """The values without a column agree with those of a new sketch without this column"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7, number=5):
        ell = pencil(a, Omega, q)[3][:3]
        deleted = np.array([pencil(a, np.delete(Omega, k, 1), q)[3][:3] for k in range(7)])
        expected = ell + 6 * (ell - deleted.mean(0))
        assert np.abs(diagonal_sketch(a, Omega, q, nu=0).jackknife(3) - expected).max() < 1e-7


@SEVERAL_PASSES
def test_spread(q):
    """The spread, the first-order missing amount and the size-matched spread from sums over the rows below the target"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7, number=5):
        rows = [powers(t, 7, q).T @ omega for t, omega in zip(a, Omega)]
        for i in range(3):
            first, second = (sum(a[j] ** (2 - p) * (a[i] - a[j]) ** p * np.outer(rows[j], rows[j]) for j in range(i + 1, 60))
                             for p in (1, 2))
            Pt = powers(a[i], 7, q)
            solved = linalg.solve(first, Pt.T)
            A, D = Pt @ solved, solved.T @ second @ solved
            difference = D / np.trace(D) - A / np.trace(A)
            expected = 7 * (A * A).sum() / np.trace(A) ** 2, 1 / (a[i] * np.trace(A)), 7 * (difference ** 2).sum()
            assert spread(a, Omega, q, i) == pytest.approx(expected, rel=1e-5)


def test_one_pass_formulas():
    """After one pass S1, S2, S3 do not depend on t, and both equations are quadratic"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7):
        sketch = diagonal_sketch(a, Omega, 1, nu=0)
        gram_only = Sketch.from_gram_matrices(*(Omega.T @ ((a ** p)[:, None] * Omega) for p in (1, 2, 0)))
        for i in range(3):
            ell, (S1, S2, S3), R = sketch.ell[i], sketch.sums(i, 0.), 1 / sketch.gram[i, i]

            def unit_root(rho):
                return (ell + np.sqrt(ell ** 2 + 4 / (rho * S1))) / 2

            low, high, lead = unit_root(2), unit_root(.5), R * S3 - S2
            roots = np.roots([lead, -(lead * ell + S1), R * S1])
            inside = [t.real for t in roots if abs(t.imag) < 1e-12 and low < t.real < high]
            sign = lead * low ** 2 - (lead * ell + S1) * low + R * S1
            expected = inside[0] if inside else low if sign >= 0 else high
            assert sketch.unit(i) == pytest.approx(unit_root(1), rel=1e-12)
            assert sketch.matched(i) == pytest.approx(expected, rel=1e-10)
            assert gram_only.unit(i) == pytest.approx(sketch.unit(i), rel=1e-9)
            assert gram_only.matched(i) == pytest.approx(sketch.matched(i), rel=1e-9)


def test_flat_background():
    """The size-matched value is exact over a flat background if the multiplier at theta is inside the bracket"""
    a, rng, inside = np.r_[1., np.full(400, .02)], np.random.default_rng(1), 0
    for _ in range(100):
        sketch = diagonal_sketch(a, rng.standard_normal((401, 24)), 1, nu=0)
        if .5 <= sketch.multiplier(0, 1.) <= 2:
            inside += 1
            assert sketch.matched(0) == pytest.approx(1, abs=1e-10)
    assert inside > 50


@SEVERAL_PASSES
def test_matrix_that_is_not_diagonal(q):
    """Another orthonormal basis, a count of the products with A, and the order of the corrected values"""
    rng = np.random.default_rng(5)
    a, Omega = np.r_[4, 2.6, 1.8, np.sort(rng.uniform(.05, 1, 57))[::-1]], rng.standard_normal((60, 7))
    U = linalg.qr(rng.standard_normal((60, 60)))[0]
    A, calls = (U * a) @ U.T, []

    def matmul(V):
        calls.append(V.shape)
        return A @ V

    sketch, other = Sketch(matmul, U @ Omega, q, nu=1e-15), diagonal_sketch(a, Omega, q, nu=1e-15)
    for i in range(3):
        assert sketch.unit(i) == pytest.approx(other.unit(i), rel=1e-8)
        assert sketch.matched(i) == pytest.approx(other.matched(i), rel=1e-8)
        assert sketch.gap_quotient(i) == pytest.approx(
            (other.ell[i] - other.ell[i + 1]) / (other.unit(i) + other.nu - other.ell[i]), rel=1e-6)
    assert calls == [(60, 7)] * q
    for equation, estimate in (('unit', sketch.unit), ('matched', sketch.matched)):
        assert list(sketch.corrected(3, equation)) == sorted((estimate(i) for i in range(3)), reverse=True)


def test_basis():
    a = np.linspace(2, .1, 80)
    Omega = np.random.default_rng(3).standard_normal((80, 5))
    Q, AQ, R0, T, B = block_lanczos(lambda V: a[:, None] * V, Omega, 4)
    assert np.abs(Q.T @ Q - np.eye(20)).max() < 1e-13
    assert np.abs(Q[:, :5] @ R0 - Omega).max() < 1e-13
    H = linalg.block_diag(*T)
    for j, block in enumerate(B):
        H[5 * (j + 1):5 * (j + 2), 5 * j:5 * (j + 1)] = block
        H[5 * j:5 * (j + 1), 5 * (j + 1):5 * (j + 2)] = block.T
    assert np.abs(Q.T @ AQ - H).max() < 1e-13


def test_tie():
    """Equal ordinary values are returned without a correction"""
    a, Omega = next(problems((4, 2.6, 1.8), 60, 7))
    sketch = diagonal_sketch(a, Omega, 2)
    sketch.ell[1] = sketch.ell[0]
    assert sketch.tied(0) and not sketch.tied(0, last=1)
    assert sketch.unit(0) == sketch.matched(0) == sketch.ordinary(1)[0]


@SEVERAL_PASSES
def test_trace_from_the_sketch(q):
    """The default shift uses the estimate of the trace from the first product with A"""
    rng = np.random.default_rng(7)
    a = np.arange(1., 2001) ** -1.2
    Omega = rng.standard_normal((2000, 32))
    estimate = np.sum(Omega * (a[:, None] * Omega)) / 32
    assert estimate == pytest.approx(a.sum(), rel=.3)
    exact, other = diagonal_sketch(a, Omega, q), Sketch(lambda V: a[:, None] * V, Omega, q)
    assert other.nu == pytest.approx(np.finfo(float).eps * estimate, rel=1e-10)
    for i in range(10):
        assert other.unit(i) == pytest.approx(exact.unit(i), rel=1e-10)
        assert other.matched(i) == pytest.approx(exact.matched(i), rel=1e-10)
