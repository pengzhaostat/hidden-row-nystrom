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
                 of K = [Omega, A Omega, ..., A^(q-1) Omega], or of Omega itself for a sketch from Gram matrices
    c_k(t)       P(t) c_k, the block polynomial of c_k at t (a vector of length m)
    S1, S2, S3   the sums over the lower pairs k, l > cutoff in both equations, polynomials in t of degree 2q - 2:
                     S1 = sum_k |c_k(t)|^2 / (ell_i - ell_k)
                     S2 = sum_k |c_k(t)|^2 / (ell_i - ell_k)^2
                     S3 = sum_kl (K c_k)'(K c_l) c_k(t)'c_l(t) / ((ell_i - ell_k) (ell_i - ell_l))
    R_i          Rayleigh quotient of the trial vector K c_i

    unit equation            t (t - ell_i) S1 = 1
    size-matched equation    t (t - ell_i) (R_i S3 - S2) = (t - R_i) S1

The sums leave out all pairs up to the index `cutoff`. The default is cutoff = i + 1: the pair right below the target is left
out, because a value ell_(i+1) close to ell_i would dominate the sums. If i belongs to a cluster of close eigenvalues with a known
last index, this index can be used for every member. The indices satisfy 0 <= i <= cutoff < m - 1.

The vectors c_k of a repeated value ell_k are not unique. Two rules make the estimates independent of their choice. If ell_i agrees
with ell_(i-1) or ell_(i+1), both equations return ell_i. If ell_(cutoff) agrees with ell_(cutoff+1), the cutoff is lowered until
the two values differ. So the default is cutoff = i if ell_(i+1) = ell_(i+2). Two computed values count as equal if they differ by at
most 10 nu. For nu = 0 this test uses the default of nu, which is machine epsilon times an estimate of the trace of A.

The trial space must have the full dimension q m. If a block B_l of the recurrence is exactly singular, the basis keeps only the
new directions, and both equations return the ordinary value of the smaller space. A block that is singular only up to rounding error
is not detected. The sums can then overflow. They can also overflow if the lower values are extremely small compared with ell_i, and
the correction is then below rounding error. In both cases the ordinary value is returned. If A has rank q m, the ordinary values are
exact and the corrected values are too large.

If the first product has extremely large or small entries, the code works with A / scale, where scale is a power of two. All
attributes and the arguments t belong to this matrix, and all estimates belong to A. Otherwise scale is 1.
"""
import numpy as np
from scipy import linalg
from scipy.optimize import brentq

TIE = 10             # two values that differ by at most TIE * nu count as equal
LONGEST_STEP = 1e6   # the search for a root stops at ell_i + h when h exceeds LONGEST_STEP * ell_i
LARGE = 1e9          # A is rescaled if the largest entry of the first product is above LARGE or below 1 / LARGE (see scale_of)


def block_lanczos(matmul, Omega, q):
    """Orthonormal basis of the range of [Omega, A Omega, ..., A^(q-1) Omega] with full reorthogonalization.

    Returns the basis Q = [Q_1, ..., Q_q], the products A Q, the triangular factor in Omega = Q_1 R0, and the lists of blocks
    T_l and B_l of the recurrence A Q_l = Q_(l-1) B_(l-1)' + Q_l T_l + Q_(l+1) B_l. The function matmul is called once per pass.

    If a residual is exactly singular, the next block Q_(l+1) has only as many columns as the residual has independent
    directions, and the recurrence stops early if there are none.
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
            block = second @ first
            if not np.diag(first).all() or np.abs(np.diag(second)).min() < 1e-8:       # some columns of Z lie in the earlier range
                Z = independent_directions(V, earlier, np.abs(W).max())
                block = Z.T @ V
                if not Z.size:
                    break
            basis.append(Z)
            B.append(block)
    return np.hstack(basis), np.hstack(products), R0, T, B


def independent_directions(V, earlier, largest):
    """Orthonormal basis of the range of V, orthogonal to the columns of `earlier`, for a V with dependent columns.

    V is the rest of a product with entries of size up to `largest`. Directions of the size of its rounding errors are left out."""
    Z, R, _ = linalg.qr(V, mode='economic', pivoting=True)
    size = np.abs(np.diag(R))
    Z = Z[:, size > max(V.shape) * np.finfo(float).eps * max(size[0], largest)]
    return linalg.qr(Z - earlier @ (earlier.T @ Z), mode='economic')[0]


def scale_of(product, q=1):
    """1 if the largest entry has a usual size, and otherwise the power of two that is closest to it.

    The sums contain products of 2 q such factors. So the range of usual sizes is smaller for more than 16 passes."""
    size, large = max(product.max(), -product.min()), min(LARGE, 1e150 ** (1 / q))
    usual = 1 / large <= size <= large or not 0 < size < np.inf
    return 1.0 if usual else 2.0 ** min(np.round(np.log2(size)), 1023)


class Sketch:
    """Nyström approximation of a positive semidefinite matrix from q passes, with corrections of its eigenvalues.

    matmul : function that returns A @ V in double precision for an array V with n rows. It is called once per pass, and only
             in the constructor.
    Omega  : n x m array of independent standard normal numbers
    q      : number of passes
    nu     : shift for numerical stability. The experiments of the paper use machine epsilon times the trace of A, and
             nu = 0 for the known spectra. The default replaces the trace by its estimate trace(Omega'A Omega) / m from the
             first product. Values that differ by at most 10 nu count as equal, with this default in place of nu = 0.
    """

    def __init__(self, matmul, Omega, q=1, nu=None):
        Omega = np.asarray(Omega, dtype=float)
        self.m, self.q, self.scale = Omega.shape[1], q, None

        def scaled(V):
            W = np.array(matmul(V.copy(order='K')), dtype=float, order='K')       # copies: matmul may change V or reuse its result
            if self.scale is None:
                self.scale = scale_of(W, q)
            return W if self.scale == 1 else W / self.scale

        Q, AQ, self.R0, self.T, self.B = block_lanczos(scaled, Omega, q)
        default = np.finfo(float).eps * np.sum(self.R0 * (self.T[0] @ self.R0)) / self.m
        self.nu = nu = default if nu is None else nu / self.scale
        self.tolerance = TIE * (nu or default)             # for equal values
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

        This is enough for all estimates except the jackknife. The rounding errors of the values are of the order of machine
        epsilon times trace(T) / c, where c is the smallest eigenvalue of C. Values that differ by at most ten times this number
        count as equal. The constructor is more accurate if C is ill conditioned."""
        self = object.__new__(cls)
        self.m, self.q, self.scale, self.nu, self.T, self.B = len(C), 1, scale_of(C), 0.0, [], []
        C, T = C / self.scale, T / self.scale / self.scale
        smallest = linalg.eigvalsh(C)[0]
        if smallest <= 1e-13 * np.trace(C):
            raise linalg.LinAlgError('C is singular up to rounding error. Sketch(matmul, Omega) does not need the inverse of C')
        self.tolerance = TIE * np.finfo(float).eps * max(np.trace(C) / self.m, np.trace(T) / smallest)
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
        return self._of_A(self.ell[:r])

    def unit(self, i, cutoff=None):
        """Unit equation for the eigenvalue i."""
        cutoff = self.cutoff_index(i, cutoff)
        return self._of_A(self._unit_root(i, cutoff) if self.corrects(i) else self.ell[i])

    def matched(self, i, cutoff=None, lower=0.5, upper=2.0):
        """Size-matched equation for the eigenvalue i.

        Let a and b be the solutions of rho t (t - ell_i) S1(t) = 1 for the multipliers rho = upper and rho = lower, and let F
        be the left side of the equation minus the right side. The result is a if F(a) >= 0 or b <= a. Otherwise it is b if
        F(b) <= 0, and a zero of F between a and b if F(b) > 0."""
        cutoff = self.cutoff_index(i, cutoff)
        if not self.corrects(i):
            return self._of_A(self.ell[i])
        ell, R = self.ell[i], 1 / self.gram[i, i]
        a, b = self._unit_root(i, cutoff, upper), self._unit_root(i, cutoff, lower)

        def F(t):
            S1, S2, S3 = self.sums(i, t, cutoff)
            with np.errstate(over='ignore', invalid='ignore'):
                return t * (t - ell) * (R * S3 - S2) - (t - R) * S1

        if b <= a or not np.isfinite([F(a), F(b)]).all() or F(a) >= 0:
            return self._of_A(a)
        if F(b) <= 0:
            return self._of_A(b)
        return self._of_A(brentq(F, a, b, xtol=1e-14 * ell, rtol=8.9e-16))

    def corrected(self, r, equation='matched'):
        """The r leading eigenvalues from the size-matched equation ('matched') or the unit equation ('unit'), sorted."""
        estimate = {'matched': self.matched, 'unit': self.unit}[equation]
        return np.sort([estimate(i) for i in range(r)])[::-1]

    def gap_quotient(self, i):
        """Observed gap ell_i - ell_(i+1) divided by the unit correction. It is 0 if ell_i is not corrected, and infinite if the
        correction is below rounding error or the sums overflow.

        In the experiments of the paper the size-matched equation had the smaller sum of squared relative errors over the
        cases with a quotient above 1, and the unit equation over those with a quotient below 1/2. The rule can fail for
        equal eigenvalues."""
        cutoff = self.cutoff_index(i)
        if not self.corrects(i):
            return 0.
        gap, correction = self.ell[i] - self.ell[i + 1], self._unit_root(i, cutoff) - self.ell[i]
        return gap / correction if correction > 0 else np.inf

    def jackknife(self, r):
        """Delete-column jackknife of the r leading ordinary values.

        One starting column is left out together with its Krylov images. The smaller trial spaces lie in the range of Q, so
        they are rebuilt from Q'AQ and the computed eigenvectors of the pair Q'A^2 Q, Q'AQ. No product with A is needed."""
        m, q = self.m, self.q
        if not hasattr(self, 'R0') or not self._full():
            raise ValueError('the jackknife needs the products with A and a trial space of the full dimension q m')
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
        deleted = np.maximum(self._of_A(deleted), 0)
        ordinary = self.ordinary(r)
        return ordinary + (m - 1) * (ordinary - deleted.mean(0))

    # parts of the equations; the arguments t are values of the shifted matrix A / scale + nu I ---------------------------

    def sums(self, i, t, cutoff=None):
        """S1, S2 and S3 at t. Their coefficients in powers of t - ell_i are computed once for each target."""
        cutoff = self.cutoff_index(i, cutoff)
        with np.errstate(over='ignore', invalid='ignore'):
            if self._stored[0] != (i, cutoff):
                self._stored = (i, cutoff), self._sum_coefficients(i, cutoff)
            coefficients, h = self._stored[1], t - self.ell[i]
            value = coefficients[:, -1]
            for j in range(2 * self.q - 3, -1, -1):
                value = value * h + coefficients[:, j]
        return tuple(value)

    def cutoff_index(self, i, cutoff=None):
        """The index of the last pair that the sums leave out: the given cutoff or i + 1, lowered if it separates equal values."""
        cutoff = i + 1 if cutoff is None else cutoff
        if not 0 <= i <= cutoff < self.m - 1:
            raise ValueError(f'0 <= i <= cutoff < m - 1 is necessary, but i = {i}, cutoff = {cutoff} and m = {self.m}')
        while cutoff > i and self._equal(cutoff):
            cutoff -= 1
        return cutoff

    def repeated(self, i):
        """True if ell_i agrees with ell_(i-1) or ell_(i+1)."""
        return self._equal(i) or (i > 0 and self._equal(i - 1))

    def corrects(self, i):
        """False if both equations return the ordinary value: for a repeated value, and for a trial space that is too small."""
        return self._full() and not self.repeated(i)

    def _full(self):
        return len(self.ell) == self.q * self.m

    def _of_A(self, t):
        """The eigenvalue of A that belongs to the eigenvalue t of A / scale + nu I"""
        return self.scale * (t - self.nu)

    def _equal(self, k):
        return self.ell[k] - self.ell[k + 1] <= self.tolerance

    def multiplier(self, i, t, cutoff=None):
        """The number rho for which t solves rho t (t - ell_i) S1(t) = 1."""
        return 1 / (t * (t - self.ell[i]) * self.sums(i, t, cutoff)[0])

    def polynomials(self, t):
        """P(t) in the coordinates of Q: an eigenvector u of A + nu I with eigenvalue t satisfies u'Q = (u'Omega) P(t)."""
        theta, P = t - self.nu, [self.R0_inverse]
        for step in range(self.q - 1):
            Y = theta * P[step] - P[step] @ self.T[step]
            if step:
                Y = Y - P[step - 1] @ self.B[step - 1].T
            P.append(linalg.solve_triangular(self.B[step], Y.T, trans='T', check_finite=False).T)
        return np.hstack(P)

    def _unit_root(self, i, cutoff, rho=1.0):
        """The root t > ell_i of rho t (t - ell_i) S1(t) = 1 that doubling of the first bracket finds, or ell_i if the sums
        overflow."""
        ell = self.ell[i]

        def f(t):
            return rho * t * (t - ell) * self.sums(i, t, cutoff)[0] - 1

        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            h = 1 / (rho * ell * self.sums(i, ell, cutoff)[0])
            if not 0 < h < np.inf:
                return ell
            high = ell + h
            while f(high) < 0:
                h *= 2
                high = ell + h
                if h > LONGEST_STEP * ell:
                    return high
            return brentq(f, ell, high, xtol=1e-14 * ell, rtol=8.9e-16) if high > ell and np.isfinite(f(high)) else ell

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
            P.append([linalg.solve_triangular(self.B[step], y.T, trans='T', check_finite=False).T for y in Y])
        return [np.hstack([P[l][j] if j <= l else np.zeros((m, m)) for l in range(q)]) for j in range(q)]

    def _sum_coefficients(self, i, cutoff):
        """3 x (2q - 1) array: the coefficients of S1, S2 and S3 in powers of t - ell_i."""
        first = cutoff + 1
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
