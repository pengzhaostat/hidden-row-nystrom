# Improving Eigenvalue Estimates from Randomized Nyström Sketches

Code, test matrices and stored results for the paper

> Peng Zhao. *Improving Eigenvalue Estimates from Randomized Nyström Sketches.* 2026.

Randomized Nyström approximation underestimates the leading eigenvalues of a positive semidefinite
matrix. The paper corrects each eigenvalue with a secular equation. The corrections use only the
sketch and need no further product with the matrix. `hidden_row.py` contains the method. The other
files reproduce every table, every figure and the numbers in the text.

<img src="paper/figures/products.png" width="820" alt="Error against the number of matrix-vector products">

*Error of the leading eigenvalues against the number of matrix-vector products, for 214 test
matrices. The runs start from one pass with 48 columns and add passes (solid) or columns (dashed).
The lines are medians over the matrices and the ranks 5, 10 and 20, grouped by the decay of the
spectrum.*

## The method

Let $A$ be a positive semidefinite matrix with eigenvalues $\theta_1\ge\theta_2\ge\dots$ and let
$\Omega$ be a Gaussian matrix with $m$ columns. After $q$ passes the trial space is the range of
$K=[\Omega,A\Omega,\dots,A^{q-1}\Omega]$. The Nyström values $\ell_1\ge\ell_2\ge\dots$ and their
coefficient vectors solve

```math
T c_k=\ell_k\,C c_k,\qquad c_k^\top C c_k=1,\qquad C=K^\top AK,\quad T=K^\top A^2K,\quad S=K^\top K,
```

and $\ell_i\le\theta_i$. For a target $i$ let $c_k(t)=[I,tI,\dots,t^{q-1}I]c_k$ and
$R_i=1/(c_i^\top Sc_i)$, and form the sums over the lower pairs

```math
S_1(t)=\sum_{k>i}\frac{|c_k(t)|^2}{\ell_i-\ell_k},\qquad
S_2(t)=\sum_{k>i}\frac{|c_k(t)|^2}{(\ell_i-\ell_k)^2},\qquad
S_3(t)=\sum_{k,l>i}\frac{(c_k^\top Sc_l)\,c_k(t)^\top c_l(t)}{(\ell_i-\ell_k)(\ell_i-\ell_l)}.
```

The unit equation and the size-matched equation are

```math
t(t-\ell_i)\,S_1(t)=1,\qquad\qquad t(t-\ell_i)\,\{R_iS_3(t)-S_2(t)\}=(t-R_i)\,S_1(t).
```

A solution $t>\ell_i$ estimates $\theta_i$. The size-matched equation is solved between the
solutions of $\rho t(t-\ell_i)S_1(t)=1$ for $\rho=2$ and $\rho=1/2$, and one of these two end points
is returned if there is no change of sign between them. For a sorted list of leading eigenvalues
the paper recommends the size-matched equation.

```python
import numpy as np
from hidden_row import Sketch

Omega = np.random.default_rng(0).standard_normal((n, 48))
sketch = Sketch(lambda V: A @ V, Omega, q=2)

sketch.ordinary(10)             # ordinary Nyström values of the ten leading eigenvalues
sketch.corrected(10)            # size-matched equation, in decreasing order
sketch.corrected(10, 'unit')    # unit equation, in decreasing order
sketch.matched(0)               # size-matched equation for the largest eigenvalue
sketch.matched(0, last=1)       # the same if the two largest eigenvalues form a group
sketch.gap_quotient(0)          # gap to the next Nyström value divided by the unit correction
```

The matrix enters only through the function `V -> A @ V`, which is called `q` times. For a single
eigenvalue the last line helps to choose an equation. In the experiments the unit equation was
usually more accurate for a quotient below 1/2, and the size-matched equation for a quotient
above 1. `python example.py` compares the estimates on a kernel matrix.

## Installation

Python 3.11 or later. `hidden_row.py` needs only NumPy and SciPy. The next command installs the
versions behind the paper. All commands run in the main folder of the repository.

    pip install -r requirements.txt

## Reproduce the tables, the figures and the numbers

    python reproduce.py

This takes about ten seconds. The program reads the stored estimates in `results/`, writes the 16
tables, the five figures and the numbers of the text to `output/`, and compares them with the
copies from the paper in `paper/`. It ends with an error code if a table or a number differs. The
layout of a figure can change slightly with another version of Matplotlib or another font.

The table lists where each result appears in the article, in its supplement (SM) and in the long
version of the paper with all proofs.

| Item | Article | Long version | Result files |
|---|---|---|---|
| Pooled losses | Table 1 | Table 2 | `comparison_q*` |
| Median and largest loss ratios | Table 2 | Table 3 | `comparison_q*` |
| Large kernel matrices | Table 3 | Tables 4 and 9 | `large_*`, `ritz_*` |
| Three published estimates | Tables 4 and 5 | Tables 5 and 6 | `comparison_q1`, `published_q1` |
| Known spectra | Table 6 | Tables 1 and 12, Figure 1 | `rates_*` |
| Error against the number of products | Figure 1 | Figure 2 | `comparison_q1`, `comparison_q2`, `products_*` |
| Error against the scaled gap | Figure 2 | Figure 3 | `comparison_q1`, `comparison_q2` |
| Spectral conditions after one pass | Table SM1 | Table 10 | `comparison_q1` |
| End points of the bracket | Table SM2 | Table 16 | `comparison_q*`, `spread_q*` |
| Other brackets | Table SM3 | Table 15 | `brackets_q*`, `comparison_q1` |
| Spread and jackknife | Figure SM1 | Figure 4 | `comparison_q*`, `spread_q*` |
| Results by panel | Section SM5 | Table 8 | `comparison_q*` |
| Relative gaps | | Table 11 | `comparison_q*` |
| Constants for one pass | | Table 7 | `onepass` |
| Two close or equal eigenvalues | | Tables 13 and 14, Figure 5 | `pairs_*`, `ties_*` |
| Accuracy in double precision | Section SM5 | Appendix G.1 | `precision` |

The files `tables.py`, `figures.py` and `text_numbers.py` in `analysis/` have one function for each
table, figure and section. `python -m analysis.text_numbers` prints every computed number next to
the number in the paper.

## Rerun the experiments

Every experiment is a module that writes new files to `output/results/`. The next command uses
them, and the stored files for everything else:

    python reproduce.py --results output/results

| Command | Experiment | Time |
|---|---|---|
| `python -m experiments.comparison 1 2 3 4` | 214 matrices, one to four passes, 64 starts, four methods | 15 min |
| `python -m experiments.products` | more passes or more columns | 17 min |
| `python -m experiments.published` | three published one-pass estimates | 10 s |
| `python -m experiments.brackets 1 2 3 4` | other brackets for the size-matched equation | 6 min |
| `python -m experiments.spread 1 2 3 4` | spread of the separated eigenvalues | 6 min |
| `python -m experiments.rates` | known spectra, errors against the width | 15 min |
| `python -m experiments.onepass` | constants for one pass | 1 min |
| `python -m experiments.pairs` | two close eigenvalues | 5 min |
| `python -m experiments.ties` | two equal eigenvalues | 2 min |
| `python -m experiments.precision` | comparison with 250 digits | 8 min |
| `python -m experiments.large` | three data sets with up to 59,535 rows | 12 min |
| `python -m experiments.ritz` | independent reference values for them | 5 min |

The times are approximate, for a desktop computer with ten cores and seven processes. The option
`--workers` sets the number of processes. The last two commands use `--threads` instead and need
three of the public data sets:

    python -m matrices.download ijcnn1 cod-rna shuttle

All random numbers have fixed seeds. A rerun therefore gives the same estimates up to rounding
error, also with another number of processes. The size-matched value is the most sensitive one. If
two Nyström values nearly agree, its relative change can reach about $10^{-6}$. The table of the
large kernel matrices also contains measured times, which depend on the computer.

## Layout

| Path | Contents |
|---|---|
| `hidden_row.py` | the method: block Krylov sketch, both equations, jackknife |
| `example.py` | short example with a kernel matrix |
| `reproduce.py` | rebuilds all tables, figures and numbers and compares them with the paper |
| `experiments/` | one module for each experiment |
| `analysis/` | tables, figures and numbers from the result files |
| `matrices/` | download of the public data sets and construction of the test matrices |
| `data/` | eigenvalues of the 214 test matrices, list of the data sources |
| `results/` | stored estimates of all experiments, described in `results/README.md` |
| `paper/` | tables (LaTeX) and figures of the paper |
| `tests/` | checks of the method and of the stored results |

## Tests

    python -m pytest

The tests take about one minute. `tests/test_hidden_row.py` checks the method on small matrices
against the definitions in the paper. `tests/test_stored_results.py` recomputes a few starts of
every experiment and compares them with the files in `results/`. The test with a large kernel
matrix runs only if `data/raw` has the data set cod-rna.

## Data

The 186 kernel matrices come from 24 public data sets: 22 from the
[LIBSVM data collection](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/),
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) and the Enron part of the UCI
[Bag of Words](https://archive.ics.uci.edu/dataset/164/bag+of+words) data. The repository contains
the eigenvalues of the matrices and not the data sets. A Gaussian matrix has the same law in every
orthonormal basis, so the eigenvalues are enough for the experiments.

    python -m matrices.download          # 401 MB, checks the SHA-256 value of every file
    python -m matrices.kernels A B C     # eigenvalues of the kernel matrices, 6 min for each panel
    python -m matrices.others            # eigenvalues of the 28 other matrices, a few seconds

The last two commands write to `output/data/` and print the difference from the files in `data/`.

## Citation

```bibtex
@unpublished{zhao2026nystrom,
  title  = {Improving Eigenvalue Estimates from Randomized {N}ystr{\"o}m Sketches},
  author = {Zhao, Peng},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

MIT, see [LICENSE](LICENSE). The public data sets have their own terms.
