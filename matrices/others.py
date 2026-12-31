"""Eigenvalues of the 51 other test matrices (panels D and F).

    python -m matrices.others                       writes output/data/matrices_D.npz and matrices_F.npz, compares them with data/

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

SEED, SEED_F, N = 20261228, [20261238, 100], 1200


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


def panel_D():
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


def unit_length(X):
    return X / np.linalg.norm(X, axis=1)[:, None]


def deep_tangent_kernel(X, layers):
    """Neural tangent kernel of a network with several hidden ReLU layers, for rows of length one"""
    K = np.clip(X @ X.T, -1, 1)
    tangent = K.copy()
    for _ in range(layers):
        angle = np.arccos(K)
        K, order0 = np.clip((np.sin(angle) + (np.pi - angle) * K) / np.pi, -1, 1), 1 - angle / np.pi
        tangent = tangent * order0 + K
    return tangent


def symmetric(edges):
    """Adjacency matrix of a random graph from its part above the diagonal"""
    adjacency = np.triu(edges, 1) * 1.
    return adjacency + adjacency.T


def small_world(rng, n, neighbors=4, rewired=.1):
    """Adjacency matrix of a ring in which every edge gets a random end with a given probability"""
    adjacency, vertex = np.zeros((n, n)), np.arange(n)
    for step in range(1, neighbors + 1):
        moved = rng.random(n) < rewired
        end = np.where(moved, rng.integers(0, n, n), (vertex + step) % n)
        adjacency[vertex, end] = adjacency[end, vertex] = 1
    np.fill_diagonal(adjacency, 0)
    return adjacency


def panel_F():
    """(name, matrix) or (name, eigenvalues). The order of the random numbers matters."""
    rng, identity = np.random.default_rng(SEED_F), np.eye(N)
    j = np.arange(1, N + 1.)
    line = j / (N + 1)
    sphere = unit_length(rng.standard_normal((N, 3)))
    roll = datasets.make_swiss_roll(N, random_state=3)[0]
    points5 = rng.standard_normal((N, 5))
    sparse_design = datasets.make_sparse_uncorrelated(N, n_features=30, random_state=3)[0]
    histograms = rng.dirichlet(.3 * np.ones(50), N)
    chi_square = np.array([((p - histograms) ** 2 / (p + histograms + 1e-300)).sum(1) for p in histograms])
    points10 = unit_length(rng.standard_normal((N, 10)))
    points20 = unit_length(rng.standard_normal((N, 20)))
    block = np.repeat(np.arange(6), 200)
    blocks = symmetric(rng.random((N, N)) < np.where(block[:, None] == block, .05, .002))
    random_graph = symmetric(rng.random((N, N)) < .01)
    ring = small_world(rng, N)
    cycle = linalg.expm(-.5 * linalg.circulant(np.r_[2, -1, np.zeros(32), -1]))
    Z, k = rng.standard_normal((600, 1000)), np.arange(1000.)
    oscillating_data = Z @ linalg.cholesky(linalg.toeplitz(.95 ** k * np.cos(np.pi * k / 5)) + 1e-10 * np.eye(1000))
    block_data = rng.standard_normal((600, 1000)) + np.repeat(rng.standard_normal((600, 10)), 100, 1)

    yield 'sphere exp', np.exp(3 * sphere @ sphere.T)
    yield 'swiss roll matern32', matern_kernel(roll, .5 * median(distances(roll)), 1.5)
    yield 'inverse multiquadric', 1 / np.sqrt(1 + (distances(points5) / median(distances(points5))) ** 2)
    yield 'quadratic', (1 + sparse_design @ sparse_design.T / 30) ** 2
    yield 'histogram intersection', np.array([np.minimum(p, histograms).sum(1) for p in histograms])
    yield 'chi-square', np.exp(-chi_square / chi_square.mean())
    yield 'ntk three layers', deep_tangent_kernel(points10, 3)
    yield 'arccos order zero', 1 - np.arccos(np.clip(points20 @ points20.T, -1, 1)) / np.pi
    yield 'block model resolvent', linalg.inv(identity + graph_laplacian(blocks))
    yield 'random graph resolvent', linalg.inv(identity + graph_laplacian(random_graph))
    yield 'small world resolvent', linalg.inv(identity + graph_laplacian(ring))
    yield 'torus heat kernel', np.kron(cycle, cycle)
    yield 'periodic gaussian', linalg.circulant(np.exp(-(np.minimum(j - 1, N - j + 1) / N / .05) ** 2 / 2))
    yield 'brownian bridge', np.minimum.outer(line, line) - np.outer(line, line)
    yield 'fractional brownian', (line[:, None] ** 1.4 + line ** 1.4 - np.abs(line[:, None] - line) ** 1.4) / 2
    yield 'hilbert', 1 / (j[:, None] + j - 1)
    yield 'oscillating sample cov', oscillating_data.T @ oscillating_data / 600
    yield 'block sample cov', block_data.T @ block_data / 600
    yield 'equal spikes', np.r_[10, 10, 10, 5, 5, 5, np.linspace(1, .5, N - 6)]
    yield 'two clusters', np.r_[1 - 1e-4 * np.arange(10), .5 - 1e-4 * np.arange(10), .2 / np.arange(1, N - 19.) ** .5]
    yield 'j^-0.8', j ** -.8
    yield 'j^-1.2', j ** -1.2
    yield '1/(j+10)', 1 / (j + 10)


def spectra(matrices):
    """Eigenvalues in decreasing order. Negative rounding errors are set to zero."""
    return {name: np.maximum(np.sort(M if M.ndim == 1 else linalg.eigvalsh((M + M.T) / 2))[::-1], 0)
            for name, M in matrices}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=ROOT / 'output' / 'data')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for panel, matrices in (('D', panel_D()), ('F', panel_F())):
        new, stored = spectra(matrices), np.load(DATA / PANELS[panel])
        np.savez(args.out / PANELS[panel], **new)
        worst = max(np.abs(new[name] - stored[name]).max() / stored[name][0] for name in new)
        print(f'panel {panel}: {len(new)} matrices, same names and order as in data/: {list(new) == stored.files}, '
              f'largest difference relative to the largest eigenvalue {worst:.1e}')


if __name__ == '__main__':
    main()
