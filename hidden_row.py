"""Corrected eigenvalues from a randomized Nyström sketch: the hidden-row equations.

Nyström approximation underestimates the leading eigenvalues of a positive semidefinite matrix A. This module estimates
the missing amount of each eigenvalue from the sketch, without a further product with A.

    import numpy as np
    from hidden_row import Sketch

    Omega = np.random.default_rng(0).standard_normal((n, 48))
    sketch = Sketch(lambda V: A @ V, Omega, q=2)
    sketch.ordinary(10)      # ordinary Nyström values of the ten leading eigenvalues
    sketch.corrected(10)     # size-matched values, in decreasing order
    sketch.unit(0)           # unit equation for the largest eigenvalue
    sketch.matched(0)        # size-matched equation for the largest eigenvalue

Notation. The code follows the paper, with indices that start at 0.

    q, m         number of passes and number of columns of the Gaussian matrix Omega
    nu           small shift: the computation uses A + nu I, and nu is subtracted from every estimate
    ell[i]       eigenvalues of the Nyström approximation of A + nu I, in decreasing order
    C[:, i]      coefficient vector c_i of the trial vector K c_i, in the coordinates of an orthonormal basis Q of the range
                 of K = [Omega, A Omega, ..., A^(q-1) Omega]
    c_k(t)       P(t) c_k, the block polynomial of c_k at t (a vector of length m)
    S1, S2, S3   the sums over the lower pairs k, l > i in both equations, polynomials in t of degree 2q - 2:
                     S1 = sum_k |c_k(t)|^2 / (ell_i - ell_k)
                     S2 = sum_k |c_k(t)|^2 / (ell_i - ell_k)^2
                     S3 = sum_kl (K c_k)'(K c_l) c_k(t)'c_l(t) / ((ell_i - ell_k) (ell_i - ell_l))
    R_i          Rayleigh quotient of the trial vector K c_i

    unit equation            t (t - ell_i) S1 = 1
    size-matched equation    t (t - ell_i) (R_i S3 - S2) = (t - R_i) S1

A target i can belong to a group of close eigenvalues. Then `last` is the last index of the group, and the sums run over
the pairs k > last. Without a group, last = i. The targets satisfy 0 <= i <= last < m - 1.

The trial space must have the full dimension q m. The code does not detect a smaller one.
"""
import numpy as np
from scipy import linalg
from scipy.optimize import brentq

TIE = 1e-13          # ell_i - ell_(last+1) <= TIE * ell_0 counts as a tie, and the ordinary value is returned
LONGEST_STEP = 1e6   # the search for a root stops at ell_i + h when h exceeds LONGEST_STEP * ell_i


def block_lanczos(matmul, Omega, q):
    """Orthonormal basis of the range of [Omega, A Omega, ..., A^(q-1) Omega] with full reorthogonalization.

    Returns the basis Q = [Q_1, ..., Q_q], the products A Q, the triangular factor in Omega = Q_1 R0, and the lists of blocks
    T_l and B_l of the recurrence A Q_l = Q_(l-1) B_(l-1)' + Q_l T_l + Q_(l+1) B_l. The function matmul is called q times.
    """
    Q1, R0 = linalg.qr(Omega, mode='economic')
    basis, products, T, B = [Q1], [], [], []
    for step in range(q):
        W = matmul(basis[step])
        products.append(W)
        H = basis[step].T @ W
        T.append((H + H.T) / 2)
        if step < q - 1:
            earlier = np.hstack(basis)
            V = W - earlier @ (earlier.T @ W)
            V -= earlier @ (earlier.T @ V)
            Z, first = linalg.qr(V, mode='economic')
            Z -= earlier @ (earlier.T @ Z)
            Z, second = linalg.qr(Z, mode='economic')
            basis.append(Z)
            B.append(second @ first)
    return np.hstack(basis), np.hstack(products), R0, T, B


class Sketch:
    """Nyström approximation of a positive semidefinite matrix from q passes, with corrections of its eigenvalues.

    matmul : function that returns A @ V for an n x m array V. It is called q times, and only in the constructor.
    Omega  : n x m array of independent standard normal numbers
    q      : number of passes
    nu     : shift for numerical stability. The experiments of the paper use machine precision times the trace of A. The
             default replaces the trace by its estimate trace(Omega'A Omega) / m from the first product.
    """

    def __init__(self, matmul, Omega, q=1, nu=None):
        self.m, self.q = Omega.shape[1], q
        Q, AQ, self.R0, self.T, self.B = block_lanczos(matmul, Omega, q)
        if nu is None:
            nu = np.finfo(float).eps * np.sum(self.R0 * (self.T[0] @ self.R0)) / self.m
        self.nu = nu
        H = Q.T @ AQ
        H = (H + H.T) / 2 + nu * np.eye(len(H))
        L = linalg.cholesky(H, lower=True)
        F = linalg.solve_triangular(L, (AQ + nu * Q).T, lower=True).T
        singular_values, Vt = linalg.svd(F, full_matrices=False)[1:]
        self.ell = singular_values ** 2
        self.C = linalg.solve_triangular(L.T, Vt.T)
        self.gram = self.C.T @ self.C                      # inner products (K c_k)'(K c_l)
        self.R0_inverse = linalg.solve_triangular(self.R0, np.eye(self.m))
        self.H, self.CH = H - nu * np.eye(len(H)), self.C.T @ H                      # only for the jackknife
        self._stored = None, None

    @classmethod
    def from_gram_matrices(cls, C, T, S):
        """One pass from the m x m matrices C = Omega'A Omega, T = (A Omega)'(A Omega) and S = Omega'Omega.

        This is enough for all estimates except the jackknife. It is less accurate than the constructor when C is ill
        conditioned."""
        self = object.__new__(cls)
        self.m, self.q, self.nu, self.T, self.B = len(C), 1, 0.0, [], []
        L = linalg.cholesky(C, lower=True)
        M = linalg.solve_triangular(L, linalg.solve_triangular(L, T, lower=True).T, lower=True)
        ell, V = linalg.eigh((M + M.T) / 2)
        self.ell, self.C = ell[::-1], linalg.solve_triangular(L.T, V[:, ::-1])
        self.gram = self.C.T @ S @ self.C
        self.R0_inverse = np.eye(self.m)
        self._stored = None, None
        return self

    # estimates --------------------------------------------------------------------------------------------------------

    def ordinary(self, r):
        """The r leading ordinary Nyström values."""
        return self.ell[:r] - self.nu

    def unit(self, i, last=None):
        """Unit equation for the eigenvalue i."""
        if self.tied(i, last):
            return self.ell[i] - self.nu
        return self._unit_root(i, last) - self.nu

    def matched(self, i, last=None, lower=0.5, upper=2.0):
        """Size-matched equation for the eigenvalue i.

        The root is sought between the two solutions of rho t (t - ell_i) S1(t) = 1 for the multipliers rho = upper and
        rho = lower. If the equation does not change its sign there, one of these two end points is returned."""
        if self.tied(i, last):
            return self.ell[i] - self.nu
        ell, R = self.ell[i], 1 / self.gram[i, i]
        a, b = self._unit_root(i, last, upper), self._unit_root(i, last, lower)

        def F(t):
            S1, S2, S3 = self.sums(i, t, last)
            return t * (t - ell) * (R * S3 - S2) - (t - R) * S1

        if b <= a or F(a) >= 0:
            return a - self.nu
        if F(b) <= 0:
            return b - self.nu
        return brentq(F, a, b, xtol=1e-14 * ell, rtol=8.9e-16) - self.nu

    def corrected(self, r, equation='matched'):
        """The r leading eigenvalues from the size-matched equation ('matched') or the unit equation ('unit'), sorted."""
        estimate = {'matched': self.matched, 'unit': self.unit}[equation]
        return np.sort([estimate(i) for i in range(r)])[::-1]

    def gap_quotient(self, i):
        """Observed gap ell_i - ell_(i+1) divided by the unit correction.

        In the experiments of the paper the unit equation was usually more accurate for a quotient below 1/2, and the
        size-matched equation for a quotient above 1."""
        return (self.ell[i] - self.ell[i + 1]) / (self.unit(i) + self.nu - self.ell[i])

    def jackknife(self, r):
        """Delete-column jackknife of the r leading ordinary values.

        One starting column is left out together with its Krylov images. The smaller trial spaces lie in the range of Q, so
        they are rebuilt from the small matrix Q'AQ, and no product with A is needed."""
        m, q = self.m, self.q
        start = np.zeros((q * m, m))
        start[:m] = self.R0
        deleted = np.empty((m, r))
        for k in range(m):
            basis = [linalg.qr(np.delete(start, k, 1), mode='economic', check_finite=False)[0]]
            for _ in range(q - 1):
                Y = self.H @ basis[-1]
                earlier = np.hstack(basis)
                for _ in range(2):
                    Y = Y - earlier @ (earlier.T @ Y)
                    Y = linalg.qr(Y, mode='economic', check_finite=False)[0]
                basis.append(Y)
            Z = linalg.qr(self.CH @ np.hstack(basis), mode='economic', check_finite=False)[0]
            M = Z.T @ (self.ell[:, None] * Z)
            deleted[k] = linalg.eigvalsh((M + M.T) / 2, check_finite=False)[::-1][:r]
        deleted = np.maximum(deleted - self.nu, 0)
        ordinary = self.ordinary(r)
        return ordinary + (m - 1) * (ordinary - deleted.mean(0))

    # parts of the equations; the arguments t are values of the shifted matrix A + nu I -----------------------------------

    def sums(self, i, t, last=None):
        """S1, S2 and S3 at t. Their coefficients in powers of t - ell_i are computed once for each target."""
        if self._stored[0] != (i, last):
            self._stored = (i, last), self._sum_coefficients(i, last)
        coefficients, h = self._stored[1], t - self.ell[i]
        value = coefficients[:, -1]
        for j in range(2 * self.q - 3, -1, -1):
            value = value * h + coefficients[:, j]
        return tuple(value)

    def tied(self, i, last=None):
        """True if ell_i agrees with the next value outside its group. Then the ordinary value is returned."""
        return self.ell[i] - self.ell[(i if last is None else last) + 1] <= TIE * self.ell[0]

    def multiplier(self, i, t, last=None):
        """The number rho for which t solves rho t (t - ell_i) S1(t) = 1."""
        return 1 / (t * (t - self.ell[i]) * self.sums(i, t, last)[0])

    def polynomials(self, t):
        """P(t) in the coordinates of Q: an eigenvector u of A + nu I with eigenvalue t satisfies u'Q = (u'Omega) P(t)."""
        theta, P = t - self.nu, [self.R0_inverse]
        for step in range(self.q - 1):
            Y = theta * P[step] - P[step] @ self.T[step]
            if step:
                Y = Y - P[step - 1] @ self.B[step - 1].T
            P.append(linalg.solve_triangular(self.B[step], Y.T, trans='T').T)
        return np.hstack(P)

    def _unit_root(self, i, last, rho=1.0):
        """The root t > ell_i of rho t (t - ell_i) S1(t) = 1 that doubling of the first bracket finds."""
        ell = self.ell[i]

        def f(t):
            return rho * t * (t - ell) * self.sums(i, t, last)[0] - 1

        h = 1 / (rho * ell * self.sums(i, ell, last)[0])
        high = ell + h
        while f(high) < 0:
            h *= 2
            high = ell + h
            if h > LONGEST_STEP * ell:
                return high
        return ell if high <= ell else brentq(f, ell, high, xtol=1e-14 * ell, rtol=8.9e-16)

    def _polynomial_coefficients(self, i):
        """The matrices W_0, ..., W_(q-1) with P(ell_i + h) = sum_j h^j W_j, from the recurrence of `polynomials`."""
        theta, m, q = self.ell[i] - self.nu, self.m, self.q
        P = [[self.R0_inverse]]                                              # P[l][j]: block l, power j of h
        for step in range(q - 1):
            Y = [theta * X - X @ self.T[step] for X in P[step]] + [np.zeros((m, m))]
            for j, X in enumerate(P[step]):
                Y[j + 1] = Y[j + 1] + X
            if step:
                for j, X in enumerate(P[step - 1]):
                    Y[j] = Y[j] - X @ self.B[step - 1].T
            P.append([linalg.solve_triangular(self.B[step], y.T, trans='T').T for y in Y])
        return [np.hstack([P[l][j] if j <= l else np.zeros((m, m)) for l in range(q)]) for j in range(q)]

    def _sum_coefficients(self, i, last):
        """3 x (2q - 1) array: the coefficients of S1, S2 and S3 in powers of t - ell_i."""
        first = (i if last is None else last) + 1
        d = 1 / (self.ell[i] - self.ell[first:])
        C, gram = self.C[:, first:], self.gram[first:, first:]
        G = [W @ (C * d) for W in self._polynomial_coefficients(i)]          # columns c_k(t) / (ell_i - ell_k)
        out = np.zeros((3, 2 * self.q - 1))
        for a in range(self.q):
            over_d, times_gram = G[a] / d, G[a] @ gram
            for b in range(a, self.q):
                products = np.array([(over_d * G[b]).sum(), (G[a] * G[b]).sum(), (times_gram * G[b]).sum()])
                out[:, a + b] += (1 + (a < b)) * products
        return out
