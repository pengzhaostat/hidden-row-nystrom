"""Eigenvalues of the 28 other test matrices (panel D).

    python -m matrices.others                       writes output/data/matrices_D.npz and compares it with data/

Synthetic point sets come from scikit-learn, and two real data sets that scikit-learn contains (digits, breast cancer) are used.
Only the eigenvalues are stored, because a Gaussian start has the same law in every orthonormal basis.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist
from sklearn import datasets

from experiments.common import DATA, PANELS, ROOT

SEED, N = 20261228, 1200


def standardize(X):
    X = np.asarray(X, float)
    deviation = X.std(0)
    return (X - X.mean(0)) / np.where(deviation > 0, deviation, 1)


def distances(X):
    return cdist(X, X)


def median(D):
    """Median over the pairs of different points"""
    return np.median(D[np.triu_indices(len(D), 1)])


def gaussian_kernel(X, factor=1.):
    D = distances(X)
    return np.exp(-(D / (factor * median(D))) ** 2 / 2)


def laplacian_kernel(X, factor=1.):
    D = distances(X)
    return np.exp(-D / (factor * median(D)))


def matern_kernel(X, length, smoothness):
    z = distances(X) / length
    if smoothness == .5:
        return np.exp(-z)
    if smoothness == 1.5:
        return (1 + np.sqrt(3) * z) * np.exp(-np.sqrt(3) * z)
    return (1 + np.sqrt(5) * z + 5 * z * z / 3) * np.exp(-np.sqrt(5) * z)


def arc_cosine_kernel(X, tangent=False):
    """Arc-cosine kernel of order one, or with tangent=True the neural tangent kernel of a network with one hidden ReLU layer"""
    G = X @ X.T
    lengths = np.sqrt(np.diag(G))
    cosine = np.clip(G / np.outer(lengths, lengths), -1, 1)
    angle = np.arccos(cosine)
    order0 = (np.pi - angle) / np.pi
    order1 = (np.sin(angle) + (np.pi - angle) * cosine) / np.pi
    return np.outer(lengths, lengths) * (order1 + cosine * order0 if tangent else order1) / X.shape[1]


def graph_laplacian(W):
    return np.diag(W.sum(1)) - W


def preferential_attachment(rng, n, k):
    """Adjacency matrix. Every new vertex is joined to at most k earlier ones, chosen in proportion to their degree."""
    adjacency, targets, endpoints = np.zeros((n, n)), list(range(k)), []
    for v in range(k, n):
        for u in set(targets):
            adjacency[v, u] = adjacency[u, v] = 1
        endpoints += targets + [v] * k
        targets = [endpoints[j] for j in rng.integers(0, len(endpoints), k)]
    return adjacency


def matrices():
    """(name, matrix) or (name, eigenvalues). The order of the random numbers matters."""
    rng, two = np.random.default_rng(SEED), dict(random_state=2)
    j = np.arange(1, N + 1.)
    digits = datasets.load_digits().data[:N] / 16.
    cancer = standardize(datasets.load_breast_cancer().data)
    line = np.linspace(0, 1, N)[:, None]
    side = np.linspace(0, 1, 35)
    square = np.array([(x, y) for x in side for y in side])
    neighbors = (distances(rng.random((N, 2))) < .07) * 1.                              # random geometric graph
    np.fill_diagonal(neighbors, 0)
    attachment = preferential_attachment(rng, N, 3)
    features = np.maximum(digits @ rng.standard_normal((64, N)) + rng.standard_normal(N), 0)     # random ReLU features
    p = 1 / (1 + np.exp(-standardize(features)[:, :20].sum(1) / 5))                     # logistic probabilities
    Z = rng.standard_normal((600, 1000))
    loadings = rng.standard_normal((1000, 8)) * np.array([3, 2.5, 2, 1.6, 1.3, 1, .8, .6])
    factor_data = Z + rng.standard_normal((600, 8)) @ loadings.T
    autoregressive_data = Z @ linalg.cholesky(linalg.toeplitz(.9 ** np.arange(1000.)))
    points10 = rng.standard_normal((N, 10))
    state = rng.bit_generator.state                                                     # both random spectra start from here
    second_difference = 2 * np.eye(35) - np.eye(35, k=1) - np.eye(35, k=-1)
    classes = standardize(datasets.make_classification(N, 20, **two)[0])

    yield 'moons rbf', gaussian_kernel(datasets.make_moons(N, noise=.1, **two)[0], .3)
    yield 'moons laplace', laplacian_kernel(datasets.make_moons(N, noise=.1, **two)[0])
    yield 'circles rbf', gaussian_kernel(datasets.make_circles(N, noise=.05, factor=.5, **two)[0], .3)
    yield 'blobs rbf', gaussian_kernel(datasets.make_blobs(N, n_features=6, centers=12, **two)[0], .5)
    yield 's-curve laplace', laplacian_kernel(datasets.make_s_curve(N, **two)[0], .5)
    yield 'hastie rbf', gaussian_kernel(datasets.make_hastie_10_2(N, **two)[0])
    yield 'friedman2 rbf', gaussian_kernel(standardize(datasets.make_friedman2(N, **two)[0]))
    yield 'classification cubic', (1 + classes @ classes.T / 20) ** 3
    yield 'digits ntk', arc_cosine_kernel(digits, tangent=True)
    yield 'digits arccos', arc_cosine_kernel(digits)
    yield 'cancer ntk', arc_cosine_kernel(cancer, tangent=True)
    yield 'digits gauss-newton', features.T @ ((p * (1 - p))[:, None] * features) / N
    yield 'digits rf kernel', features @ features.T / N
    yield 'matern12 line', matern_kernel(line, .2, .5)
    yield 'matern32 grid', matern_kernel(square, .2, 1.5)
    yield 'matern52 grid', matern_kernel(square, .1, 2.5)
    yield 'inverse laplacian grid', linalg.inv(np.kron(np.eye(35), second_difference) + np.kron(second_difference, np.eye(35)))
    yield 'graph heat kernel', linalg.expm(-.3 * graph_laplacian(neighbors))
    yield 'graph resolvent', linalg.inv(np.eye(N) + graph_laplacian(attachment))
    yield 'ar1 sample cov', autoregressive_data.T @ autoregressive_data / 600
    yield 'factor sample cov', factor_data.T @ factor_data / 600
    yield 'rational quadratic', 1 / (1 + (distances(points10) / median(distances(points10))) ** 2)
    yield 'periodic kernel', np.exp(-2 * np.sin(np.pi * distances(line) * 1.3) ** 2 / .3 ** 2)
    yield '1/(j log^2)', 1 / (j * np.log(j + 1) ** 2)
    yield 'exp(-sqrt j)', np.exp(-np.sqrt(j))
    rng.bit_generator.state = state
    yield 'steps', np.r_[np.ones(5), .5 * np.ones(15), .01 * np.ones(N - 20)] * (1 + .05 * rng.random(N))
    yield 'spikes+flat', np.r_[30, 20, 15, 10, 8, np.ones(N - 5)]
    rng.bit_generator.state = state
    yield 'near identity', 1 + 1e-5 * rng.standard_normal(N)


def spectra():
    """Eigenvalues in decreasing order. Negative rounding errors are set to zero."""
    return {name: np.maximum(np.sort(M if M.ndim == 1 else linalg.eigvalsh((M + M.T) / 2))[::-1], 0)
            for name, M in matrices()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=ROOT / 'output' / 'data')
    args = parser.parse_args()
    new, stored = spectra(), np.load(DATA / PANELS['D'])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / PANELS['D'], **new)
    worst = max(np.abs(new[name] - stored[name]).max() / stored[name][0] for name in new)
    print(f'{len(new)} matrices, same names and order as in data/: {list(new) == stored.files}, '
          f'largest difference relative to the largest eigenvalue {worst:.1e}')


if __name__ == '__main__':
    main()
