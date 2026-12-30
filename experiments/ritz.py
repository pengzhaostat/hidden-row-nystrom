"""Independent check of the reference values of the large kernel matrices.

    python -m experiments.ritz                      writes ritz_{name}_{c}.npz for the four matrices of the paper

Rayleigh-Ritz values of the 20 leading eigenvalues from another start, 100 columns and eight passes, and the norms of the
residuals A v - value v. Nyström approximation and the corrections are not used.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from experiments.common import OUTPUT, TARGETS, save
from experiments.large import CASES, problem
from hidden_row import block_lanczos


def run(case, threads, out, width=100, passes=8):
    tic = time.time()
    kernel, n, *_ = problem(case, threads)
    start = np.random.default_rng(777 + CASES[case][1]).standard_normal((n, width))
    Q, AQ, *_ = block_lanczos(kernel, start, passes)
    H = Q.T @ AQ
    values, V = np.linalg.eigh((H + H.T) / 2)
    values, V = values[::-1][:TARGETS], V[:, ::-1][:, :TARGETS]
    residuals = np.linalg.norm(AQ @ V - (Q @ V) * values, axis=0)
    save(out, f'ritz_{case}.npz', values=values, residuals=residuals, width=width, passes=passes)
    print(f'{case}: largest relative residual {(residuals / values).max():.1e}, {time.time() - tic:.0f} s', flush=True)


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
