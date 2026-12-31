"""Checks of hidden_row.py on small matrices against the definitions of the paper.

The reference values use the columns of K = [Omega, A Omega, ..., A^(q-1) Omega] and powers of t. This is accurate enough for the
small matrices here. The matrices are A = diag(a) with a in decreasing order.
"""
import numpy as np
import pytest
from scipy import linalg
from scipy.optimize import brentq

from experiments.common import diagonal_sketch
from hidden_row import Sketch, block_lanczos, scale_of

SEVERAL_PASSES = pytest.mark.parametrize('q', (1, 2, 3, 4))


def problems(leading, n, m, number=20, seed=1):
    """Spectra with the given leading eigenvalues over a random background in (0.05, 1), and Gaussian starts"""
    rng = np.random.default_rng(seed)
    for _ in range(number):
        background = np.sort(rng.uniform(.05, 1, n - len(leading)))[::-1]
        yield np.r_[leading, background], rng.standard_normal((n, m))


def gram_matrices(a, Omega):
    """Omega'A Omega, Omega'A^2 Omega and Omega'Omega"""
    return [Omega.T @ ((a ** p)[:, None] * Omega) for p in (1, 2, 0)]


def pencil(a, Omega, q):
    """C = K'AK, T = K'A^2 K, S = K'K, and the pairs of T c = ell C c with c'C c = 1 in decreasing order"""
    K = np.hstack([(a ** j)[:, None] * Omega for j in range(q)])
    C, T, S = (K.T @ ((a ** p)[:, None] * K) for p in (1, 2, 0))
    ell, c = linalg.eigh(T, C)
    return C, T, S, ell[::-1], c[:, ::-1]


def powers(t, m, q):
    """P(t) = [I, t I, ..., t^(q-1) I]"""
    return np.hstack([t ** j * np.eye(m) for j in range(q)])


def three_sums(t, i, cutoff, ell, c, S, m, q):
    d, c = 1 / (ell[i] - ell[cutoff + 1:]), c[:, cutoff + 1:]
    at_t = powers(t, m, q) @ c
    products = at_t.T @ at_t
    return (np.diag(products) * d).sum(), (np.diag(products) * d ** 2).sum(), ((c.T @ S @ c) * products * np.outer(d, d)).sum()


def reference(a, Omega, q, i, cutoff):
    """Roots of the unit and of the size-matched equation with the sums over the pairs below the cutoff"""
    m = Omega.shape[1]
    C, _, S, ell, c = pencil(a, Omega, q)

    def sums(t):
        return three_sums(t, i, cutoff, ell, c, S, m, q)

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
    """The default leaves out the next lower pair"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7):
        sketch, ell = diagonal_sketch(a, Omega, q, nu=0), pencil(a, Omega, q)[3]
        for i in range(3):
            unit, matched = reference(a, Omega, q, i, cutoff=i + 1)
            tolerance = 1e-5 * (a[i] - ell[i])
            assert sketch.ordinary(3)[i] == pytest.approx(ell[i], abs=tolerance)
            assert sketch.unit(i) == pytest.approx(unit, abs=tolerance)
            assert sketch.matched(i) == pytest.approx(matched, abs=tolerance)


@pytest.mark.parametrize('q', (1, 2, 3))
@pytest.mark.parametrize('size', (2, 3))
def test_cutoff_at_the_end_of_a_cluster(q, size):
    for a, Omega in problems((4,) * size, 60, 9, number=10):
        sketch, ell = diagonal_sketch(a, Omega, q, nu=0), pencil(a, Omega, q)[3]
        for i in range(size):
            unit, matched = reference(a, Omega, q, i, cutoff=size - 1)
            assert sketch.unit(i, cutoff=size - 1) == pytest.approx(unit, abs=1e-5 * (4 - ell[i]))
            assert sketch.matched(i, cutoff=size - 1) == pytest.approx(matched, abs=1e-5 * (4 - ell[i]))


@SEVERAL_PASSES
def test_sums_from_the_polynomials(q):
    """The stored coefficients give the same sums as the vectors c_k(t) = P(t) c_k"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7, number=5):
        sketch = diagonal_sketch(a, Omega, q)
        for i, cutoff in ((0, 0), (0, 1), (1, 2), (1, 3), (2, 3)):
            lower = slice(cutoff + 1, None)
            d = 1 / (sketch.ell[i] - sketch.ell[lower])
            for t in sketch.ell[i] * np.array((1, 1.01, 1.5)):
                G = sketch.polynomials(t) @ (sketch.C[:, lower] * d)
                expected = (G * G / d).sum(), (G * G).sum(), ((G @ sketch.gram[lower, lower]) * G).sum()
                assert sketch.sums(i, t, cutoff) == pytest.approx(expected, rel=1e-7)
                if cutoff == i + 1:
                    assert sketch.sums(i, t) == sketch.sums(i, t, cutoff)


@SEVERAL_PASSES
def test_jackknife(q):
    """The values without a column agree with those of a new sketch without this column"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7, number=5):
        ell = pencil(a, Omega, q)[3][:3]
        deleted = np.array([pencil(a, np.delete(Omega, k, 1), q)[3][:3] for k in range(7)])
        expected = ell + 6 * (ell - deleted.mean(0))
        assert np.abs(diagonal_sketch(a, Omega, q, nu=0).jackknife(3) - expected).max() < 1e-7


def test_one_pass_formulas():
    """After one pass S1, S2, S3 do not depend on t, and both equations are quadratic"""
    for a, Omega in problems((4, 2.6, 1.8), 60, 7):
        sketch = diagonal_sketch(a, Omega, 1, nu=0)
        gram_only = Sketch.from_gram_matrices(*gram_matrices(a, Omega))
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


def test_repeated_target():
    """The ordinary value is returned if it agrees with a neighbor"""
    a, Omega = next(problems((4, 2.6, 1.8), 60, 7))
    sketch = diagonal_sketch(a, Omega, 2)
    sketch.ell[1] = sketch.ell[0]
    for i in (0, 1):
        for cutoff in (None, 1, 2, 3):
            assert sketch.repeated(i) and sketch.unit(i, cutoff) == sketch.matched(i, cutoff) == sketch.ordinary(2)[i]
        assert sketch.gap_quotient(i) == 0
    assert not sketch.repeated(2) and sketch.ordinary(3)[2] < min(sketch.unit(2), sketch.matched(2))


def test_large_leading_eigenvalue():
    """A very large eigenvalue above the target does not make separate values equal, and equal values are still found"""
    a, rng, errors = np.r_[1e12, 1, .999, np.full(500, .1)], np.random.default_rng(11), []
    for _ in range(20):
        sketch = diagonal_sketch(a, rng.standard_normal((503, 32)), 1)
        assert not sketch.repeated(1)
        errors.append([sketch.ordinary(2)[1] - 1, sketch.unit(1) - 1, sketch.matched(1) - 1])
    ordinary, unit, matched = (np.array(errors) ** 2).mean(0)
    assert unit < .2 * ordinary and matched < 1e-4 * ordinary
    sketch = diagonal_sketch(np.r_[1e12, np.ones(300)], rng.standard_normal((301, 20)), 1)
    assert not sketch.repeated(0) and all(sketch.repeated(i) for i in range(1, 18))


def test_repeated_lower_values():
    """A cutoff does not separate equal values, so the estimates do not depend on the vectors of a repeated value.

    For A = diag(2, 1, 1, 1) and this Omega the ordinary values are 5/3, 1, 1, the size-matched value is exact, and the unit value
    solves t (t - 5/3) = 8/15."""
    a, Omega = np.array([2., 1, 1, 1]), np.array([[1., 0, 0], [0, 1, 0], [0, 0, 2], [1, 0, 0]])
    for angle in np.linspace(0, 3, 10):
        sketch = diagonal_sketch(a, Omega, 1, nu=0)
        assert sketch.ell == pytest.approx([5 / 3, 1, 1], abs=1e-14)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        sketch.C[:, 1:] = sketch.C[:, 1:] @ rotation
        sketch.gram = sketch.C.T @ sketch.C
        assert sketch.cutoff_index(0) == sketch.cutoff_index(0, 0) == 0
        assert sketch.unit(0) == pytest.approx((5 / 3 + np.sqrt(25 / 9 + 32 / 15)) / 2, abs=1e-13)
        assert sketch.matched(0) == pytest.approx(2, abs=1e-13)


def test_cutoff_index():
    a, Omega = next(problems((4, 2.6, 1.8), 60, 9))
    sketch = diagonal_sketch(a, Omega, 1)
    assert [sketch.cutoff_index(i) for i in range(7)] == list(range(1, 8))
    sketch.ell[2:5] = sketch.ell[2]                                    # three equal values
    assert [sketch.cutoff_index(0, cutoff) for cutoff in range(8)] == [0, 1, 1, 1, 4, 5, 6, 7]
    assert [sketch.cutoff_index(1, cutoff) for cutoff in range(1, 8)] == [1, 1, 1, 4, 5, 6, 7]
    assert sketch.cutoff_index(0) == sketch.cutoff_index(1) == 1


def test_no_lower_pair():
    """The sums need a pair below the cutoff"""
    a, Omega = next(problems((4, 2.6, 1.8), 60, 7))
    sketch = diagonal_sketch(a, Omega, 1)
    assert sketch.unit(4) > sketch.ordinary(5)[4]
    for i, cutoff in ((5, None), (6, None), (0, 6), (2, 1), (-1, None)):
        for estimate in (sketch.unit, sketch.matched):
            with pytest.raises(ValueError):
                estimate(i, cutoff)


def test_exact_values():
    """Three equal eigenvalues and n = m + 1: the leading value is repeated and exact, and it is not corrected"""
    rng = np.random.default_rng(2)
    for m in (3, 4, 6):
        a = np.r_[1, 1, 1, np.full(m - 2, .5)]
        sketch = diagonal_sketch(a, rng.standard_normal((m + 1, m)), 1, nu=0)
        assert sketch.unit(0) == sketch.matched(0) == sketch.ordinary(1)[0] == pytest.approx(1, abs=1e-13)


@SEVERAL_PASSES
def test_trace_from_the_sketch(q):
    """The default shift uses the estimate of the trace from the first product with A"""
    rng = np.random.default_rng(7)
    a = np.arange(1., 2001) ** -1.2
    Omega = rng.standard_normal((2000, 32))
    estimate = np.sum(Omega * (a[:, None] * Omega)) / 32
    assert estimate == pytest.approx(a.sum(), rel=.3)
    exact, other = diagonal_sketch(a, Omega, q), Sketch(lambda V: a[:, None] * V, Omega, q)
    for nu in (None, 0, 1e-9):
        used = np.finfo(float).eps * estimate if nu is None else nu
        sketch = Sketch(lambda V: a[:, None] * V, Omega, q, nu)
        assert sketch.nu == pytest.approx(used, rel=1e-10, abs=0)
        assert sketch.tolerance == pytest.approx(10 * (used or np.finfo(float).eps * estimate), rel=1e-10, abs=0)
    for i in range(10):
        assert other.unit(i) == pytest.approx(exact.unit(i), rel=1e-10)
        assert other.matched(i) == pytest.approx(exact.matched(i), rel=1e-10)


@SEVERAL_PASSES
def test_visible_shift(q):
    """The shift nu is subtracted from the estimates: a large nu gives the values of A + nu I minus nu"""
    nu = 2. ** -20
    for a, Omega in problems((4, 2.6, 1.8), 60, 7, number=5):
        sketch, shifted = diagonal_sketch(a, Omega, q, nu), diagonal_sketch(a + nu, Omega, q, nu=0)
        for i in range(3):
            assert sketch.unit(i) == pytest.approx(shifted.unit(i) - nu, rel=1e-11)
            assert sketch.matched(i) == pytest.approx(shifted.matched(i) - nu, rel=1e-11)


@SEVERAL_PASSES
def test_arrays(q):
    """The product may change its argument, reuse one array or be a view, and Omega may have another memory order or type"""
    a, Omega = next(problems((4, 2.6, 1.8), 60, 7))
    A, buffer = np.diag(a), np.empty((60, 14))

    def in_place(V):
        V *= a[:, None]
        return V

    def values(matmul, start):
        sketch = Sketch(matmul, start, q)
        return [*sketch.ordinary(3), *(f(i) for f in (sketch.unit, sketch.matched) for i in range(3))]

    expected = values(lambda V: A @ V, Omega)
    for matmul in (in_place, lambda V: np.matmul(A, V, out=buffer[:, ::2]), lambda V: (A @ V)[:, ::-1][:, ::-1]):
        for start in (Omega, np.asfortranarray(Omega)):
            assert values(matmul, start) == pytest.approx(expected, rel=1e-12)
    single = Omega.astype(np.float32)
    assert values(lambda V: A @ V, single) == values(lambda V: A @ V, single.astype(float))


def test_order_of_the_corrected_values():
    """The corrected values of close eigenvalues can change their order, and `corrected` sorts them"""
    a, rng, changed = np.r_[1.02, 1.01, 1, .5 / np.arange(1., 200)], np.random.default_rng(0), 0
    for _ in range(50):
        sketch = diagonal_sketch(a, rng.standard_normal((len(a), 12)), 1)
        values = [sketch.unit(i) for i in range(3)]
        changed += values != sorted(values, reverse=True)
        assert list(sketch.corrected(3, 'unit')) == sorted(values, reverse=True)
        for rho in (.5, 2.):
            assert sketch.multiplier(0, sketch._unit_root(0, 1, rho)) == pytest.approx(rho)
    assert changed > 0


@pytest.mark.parametrize('q', (1, 2, 3))
def test_low_rank(q):
    """The ordinary values are exact if the rank is at most q m. If it is q m, a correction can only add an error"""
    rng = np.random.default_rng(0)
    for rank in (3, 8 * q):
        a = np.r_[1 / np.arange(1., rank + 1), np.zeros(100 - rank)]
        sketch = Sketch(lambda V: a[:, None] * V, rng.standard_normal((100, 8)), q)
        assert sketch.ordinary(6) == pytest.approx(a[:6], abs=1e-12)
        if rank == 3:
            assert [sketch.matched(i) for i in range(3)] == pytest.approx(a[:3], abs=1e-10)
        else:
            assert sketch.unit(0) > 1 and sketch.matched(0) > 1


@SEVERAL_PASSES
def test_extreme_sizes(q):
    """A matrix with extremely small or large entries is rescaled, and the estimates agree with those of the usual size"""
    a, Omega = next(problems((4, 2.6, 1.8), 60, 7))

    def estimates(size, nu=None):
        sketch = Sketch(lambda V: (size * a)[:, None] * V, Omega, q, nu)
        values = [*sketch.ordinary(3), *sketch.jackknife(3), *(f(i) for f in (sketch.unit, sketch.matched) for i in range(3))]
        return sketch, np.array(values) / size, [sketch.gap_quotient(i) for i in range(3)]

    sketch, expected, quotients = estimates(1)
    assert sketch.scale == 1
    for size in 10. ** np.array((-150, -60, -20, 20, 60, 150)):
        for nu in (None, 1e-15 * size, 0):
            sketch, values, other = estimates(size, nu)
            assert sketch.scale != 1
            assert values == pytest.approx(expected, rel=1e-7) and other == pytest.approx(quotients, rel=1e-6)


def test_size_for_many_passes():
    """The sums contain powers of the size of A, so A is rescaled earlier for many passes"""
    a = np.r_[1.0005, np.sort(np.random.default_rng(0).uniform(0, 1, 799))[::-1]]
    Omega = np.random.default_rng(1).standard_normal((800, 4))

    def estimates(size):
        sketch = Sketch(lambda V: (size * a)[:, None] * V, Omega, 20)
        return [sketch.ordinary(1)[0] / size, sketch.unit(0) / size, sketch.matched(0) / size]

    expected = estimates(1)
    assert expected[0] < expected[1]
    for size in 2. ** np.array((-28, -25, -20, 20, 25, 28)):
        assert estimates(size) == pytest.approx(expected, rel=1e-6)


def krylov_values(a, Omega, q):
    """Ordinary Nyström values from an orthonormal basis of the range of K that does not use the recurrence"""
    K = np.hstack([(a ** j)[:, None] * Omega for j in range(q)])
    U, size, _ = linalg.svd(K, full_matrices=False)
    U = U[:, size > 1e-10 * size[0]]
    return linalg.eigvalsh(U.T @ ((a ** 2)[:, None] * U), U.T @ (a[:, None] * U))[::-1]


SINGULAR = {                                                            # name: a, Omega and the dimension of the trial space
    'the range of Omega is invariant': (np.r_[4, 2, 1, .5, .25, np.full(20, .125)], np.eye(25)[:, 5:10], 2, 5),
    'leading eigenvectors': (np.r_[4, 2, 1, .5, .25, np.full(20, .125)], np.eye(25)[:, :5], 2, 5),
    'several eigenvectors': (np.r_[10, 5, 2, 1, .5, np.full(55, .1)], np.eye(60)[:, :8], 3, 8),
    'one direction is invariant': (np.r_[8., 4, 2, 1, np.full(6, .5)],
                                   np.array([[1., 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0, 0, 0]]).T, 3, 4)}


@pytest.mark.parametrize('nu', (None, 0))
@pytest.mark.parametrize('case', SINGULAR)
def test_singular_block(case, nu):
    """If a block B_l is exactly singular, both equations return the ordinary values of the smaller trial space"""
    a, Omega, q, dimension = SINGULAR[case]
    sketch, expected = Sketch(lambda V: a[:, None] * V, Omega, q, nu), krylov_values(a, Omega, q)
    assert len(sketch.ell) == len(expected) == dimension
    assert sketch.ordinary(dimension) == pytest.approx(expected, rel=1e-13)
    if sketch.m > 2:                                                    # the equations need i + 1 < m - 1
        assert sketch.unit(0) == sketch.matched(0) == sketch.ordinary(1)[0] and sketch.gap_quotient(0) == 0
    with pytest.raises(ValueError):
        sketch.jackknife(1)


@pytest.mark.parametrize('q', (2, 3, 4))
def test_rotated_invariant_start(q):
    """The range of Omega is invariant, and the residuals consist of rounding errors that are not zero"""
    a, rng = np.r_[4, 2, 1, .5, .25, .125 / np.arange(1, 21)], np.random.default_rng(0)
    for _ in range(20):
        rows, Omega = rng.choice(25, 4, replace=False), np.zeros((25, 4))
        Omega[rows] = linalg.qr(rng.standard_normal((4, 4)))[0]
        Q = block_lanczos(lambda V: a[:, None] * V, Omega, q)[0]
        assert np.abs(Q.T @ Q - np.eye(Q.shape[1])).max() < 1e-12
        values = Sketch(lambda V: a[:, None] * V, Omega, q).ordinary(4)
        assert (values > np.sort(a[rows])[::-1] - 1e-13).all() and (values < a[:4] + 1e-13).all()


def test_overflow_for_many_passes():
    """The recurrence itself overflows, and the ordinary value is returned"""
    a = np.exp(-5 * np.arange(100.))
    sketch = Sketch(lambda V: a[:, None] * V, np.random.default_rng(0).standard_normal((100, 4)), 16)
    assert sketch.unit(0) == sketch.matched(0) == sketch.ordinary(1)[0] == pytest.approx(1, abs=1e-13)


@pytest.mark.parametrize('q', (4, 5, 6))
@pytest.mark.parametrize('size', (1e-8, 1))
def test_extreme_decay(q, size):
    """The sums can overflow if the lower values are extremely small. The ordinary values are then exact up to rounding"""
    a = size * np.exp(-5 * np.arange(100.))
    sketch = Sketch(lambda V: a[:, None] * V, np.random.default_rng(0).standard_normal((100, 16)), q)
    for i in range(5):
        for estimate in (sketch.unit(i), sketch.matched(i)):
            assert estimate == pytest.approx(a[i], abs=1e-13 * size)
        assert sketch.gap_quotient(i) > 1


def test_size_of_gram_matrices():
    """The estimates from the three Gram matrices scale with A"""
    a, Omega = next(problems((4, 2.6, 1.8), 60, 8))

    def estimates(size):
        sketch = Sketch.from_gram_matrices(*(size ** p * M for p, M in zip((1, 2, 0), gram_matrices(a, Omega))))
        return np.array([[f(i) / size for i in range(3)] for f in (sketch.unit, sketch.matched)])

    for size in (1e-150, 1e-80, 1e-10, 1e10, 1e100, 1e150):
        assert estimates(size) == pytest.approx(estimates(1.), rel=1e-9)
    with pytest.raises(ValueError):
        Sketch.from_gram_matrices(*gram_matrices(a, Omega)).jackknife(1)


def test_singular_gram_matrix():
    """If C is singular up to rounding error, its Cholesky factor can exist, but the values would be wrong"""
    a = np.exp(-np.arange(400.))
    for seed in range(20):
        with pytest.raises(linalg.LinAlgError):
            Sketch.from_gram_matrices(*gram_matrices(a, np.random.default_rng([seed, 12]).standard_normal((400, 35))))


def test_equal_values_from_gram_matrices():
    """The rounding errors of equal values grow with the largest eigenvalue, and the values still count as equal"""
    a, rng = np.r_[1000., np.ones(400)], np.random.default_rng(0)
    for _ in range(50):
        Omega = rng.standard_normal((401, 8))
        sketch, other = diagonal_sketch(a, Omega, 1, nu=0), Sketch.from_gram_matrices(*gram_matrices(a, Omega))
        assert other.repeated(1) and other.cutoff_index(0) == sketch.cutoff_index(0) == 0
        assert other.unit(0) == pytest.approx(sketch.unit(0), rel=1e-10)


def test_scale():
    """The largest and the smallest double precision numbers have a finite scale"""
    for size in (1.7e308, 5e-324):
        assert 0 < scale_of(np.array([[size]])) < np.inf
    assert scale_of(np.array([[-1e12, 3.]])) == 2. ** 40 and scale_of(np.zeros((2, 2))) == scale_of(np.array([[7.]])) == 1


def test_cutoff_of_the_sums():
    a, Omega = next(problems((4, 2.6, 1.8), 60, 7))
    sketch = diagonal_sketch(a, Omega, 2)
    for i, cutoff in ((3, 1), (0, 6), (-1, 2)):
        with pytest.raises(ValueError):
            sketch.sums(i, 5., cutoff)
    for i in (-1, 5, 6):
        with pytest.raises(ValueError):
            sketch.gap_quotient(i)
