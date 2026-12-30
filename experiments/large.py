"""Gaussian kernel matrices of three complete data sets, 48 columns, one and two passes, 24 starts.

    python -m experiments.large                     writes large_{name}_{c}.npz for the four matrices of the paper
    python -m experiments.large cod-rna_8           only this matrix

The kernel is exp(-c d^2 / b2), where b2 is the median of d^2 over 3,000 random rows. The matrix is never stored: every pass
computes its entries again. The data sets are read from data/raw (see matrices/download.py). Each file has
    q1, q2                  starts x methods x 20: estimates after one and two passes
    reference               roots of the unit equation after four passes with 160 columns
    reference_ordinary      ordinary values of the same run
    times, time_names       seconds for one start: one pass, and for q = 1, 2 the other work for the ordinary values (sketch), both
                            equations for 20 eigenvalues, and the jackknife
The products use --threads threads and all other work uses one.
"""
import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import linalg

from experiments.common import OUTPUT, TARGETS, save
from hidden_row import Sketch, block_lanczos
from matrices.sources import RAW, dense_features, standardize

WIDTH, STARTS = 48, 24
CASES = {'ijcnn1_2': ('ijcnn1', 2), 'ijcnn1_8': ('ijcnn1', 8), 'cod-rna_8': ('cod-rna', 8), 'shuttle_2': ('shuttle', 2)}
SEED = {'cod-rna': 0, 'ijcnn1': 1, 'shuttle': 2}
ROWS = 250                                  # rows of the kernel matrix that are computed at a time
BATCH = 12                                  # starts that share the kernel evaluations


class GaussianKernel:
    """Products with the matrix exp(-g |x_i - x_j|^2), a block of rows at a time"""

    def __init__(self, X, g, threads):
        self.X, self.g, self.threads, self.squares = X, g, threads, (X ** 2).sum(1)

    def __call__(self, V):
        out = np.empty_like(V)

        def block(a):
            b = min(a + ROWS, len(self.X))
            K = self.X[a:b] @ self.X.T
            K *= 2
            K -= self.squares
            K -= self.squares[a:b, None]
            np.minimum(K, 0, out=K)
            K *= self.g
            np.exp(K, out=K)
            out[a:b] = K @ V

        with ThreadPoolExecutor(self.threads) as pool:
            list(pool.map(block, range(0, len(self.X), ROWS)))
        return out


def sketches_together(matmul, starts, q, nu):
    """Sketches of several starts that share every evaluation of the kernel.

    Each start runs in its own thread. In every pass the threads wait for each other, and the last one computes the products for
    all of them."""
    waiting, products, out = [None] * len(starts), [None] * len(starts), [None] * len(starts)

    def multiply():
        ends = np.cumsum([V.shape[1] for V in waiting])
        products[:] = np.split(matmul(np.hstack(waiting)), ends[:-1], 1)

    barrier = threading.Barrier(len(starts), action=multiply)

    def run(j):
        def shared(V):
            waiting[j] = V
            barrier.wait()
            return products[j]
        out[j] = Sketch(shared, starts[j], q, nu)

    threads = [threading.Thread(target=run, args=(j,)) for j in range(len(starts))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return out


def problem(case, threads, raw=RAW):
    """Kernel matrix, its order and the number of features, and the generator of the starts"""
    name, c = CASES[case]
    X = standardize(dense_features(name, raw))
    rng = np.random.default_rng([20270115, SEED[name], c])
    rows = X[rng.choice(len(X), 3000, replace=False)]
    squares = (rows ** 2).sum(1)
    distances = np.maximum(squares[:, None] + squares - 2 * rows @ rows.T, 0)
    return GaussianKernel(X, c / np.median(distances[np.triu_indices(3000, 1)]), threads), *X.shape, rng


def estimates(sketch):
    return np.array([sketch.ordinary(TARGETS), sketch.jackknife(TARGETS), [sketch.unit(i) for i in range(TARGETS)],
                     [sketch.matched(i) for i in range(TARGETS)]])


def seconds(function, repeat=1):
    """Median time of a function, and its last result"""
    times = []
    for _ in range(repeat):
        tic = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - tic)
    return np.median(times), result


def timing(kernel, V, nu):
    """Seconds for one start. The products are computed beforehand, so that the other work can be timed alone."""
    times = {'pass': seconds(lambda: kernel(V), 3)[0]}
    for q in (1, 2):
        stored = []

        def keep(W):
            stored.append(kernel(W))
            return stored[-1]

        block_lanczos(keep, V, q)
        products = iter(stored)
        times[f'rest{q}'], sketch = seconds(lambda: Sketch(lambda W: next(products), V, q, nu))
        times[f'equations{q}'] = seconds(lambda: [[sketch.unit(i) for i in range(TARGETS)],
                                                  [sketch.matched(i) for i in range(TARGETS)]])[0]
        times[f'jackknife{q}'] = seconds(lambda: sketch.jackknife(TARGETS))[0]
        setup = seconds(lambda: (linalg.solve_triangular(sketch.R0, np.eye(WIDTH)), sketch.C.T @ sketch.C), 300)[0]
        print(f'   q={q}: inverse of R_0 and Gram matrix of the trial vectors, {1000 * setup:.2f} ms', flush=True)
    return times


def run(case, threads, out):
    tic = time.time()
    kernel, n, features, rng = problem(case, threads)
    nu = np.finfo(float).eps * n                                                    # the trace of the kernel matrix is n
    print(f'{case}: order {n}, {features} features', flush=True)
    times = timing(kernel, rng.standard_normal((n, WIDTH)), nu)
    print('   seconds: ' + ', '.join(f'{name} {t:.3f}' for name, t in times.items()), flush=True)
    sketch = Sketch(kernel, rng.standard_normal((n, 160)), 4, nu)
    reference = np.array([sketch.unit(i) for i in range(TARGETS)])
    reference_ordinary = sketch.ordinary(TARGETS)
    found = {}
    for q in (1, 2):
        found[f'q{q}'] = np.array([estimates(sketch) for first in range(0, STARTS, BATCH) for sketch in sketches_together(
            kernel, [rng.standard_normal((n, WIDTH)) for _ in range(min(BATCH, STARTS - first))], q, nu)])
    save(out, f'large_{case}.npz', n=n, features=features, factor=CASES[case][1], width=WIDTH, threads=threads,
         reference=reference, reference_ordinary=reference_ordinary, methods=('ordinary', 'jackknife', 'unit', 'matched'),
         time_names=list(times), times=list(times.values()), **found)
    print(f'   {time.time() - tic:.0f} s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cases', nargs='*', metavar='case', help='one of ' + ', '.join(CASES))
    parser.add_argument('--threads', type=int, default=7)
    parser.add_argument('--out', type=Path, default=OUTPUT, help='folder of the new files (default: output/results)')
    args = parser.parse_args()
    for case in args.cases or CASES:
        run(case, args.threads, args.out)


if __name__ == '__main__':
    main()
