# Improving Eigenvalue Estimates from Randomized Nyström Sketches

Code, test matrices and stored results for the paper

> Peng Zhao. *Improving Eigenvalue Estimates from Randomized Nyström Sketches.* 2026.

Randomized Nyström approximation underestimates the leading eigenvalues of a positive semidefinite
matrix. The paper corrects each eigenvalue with a secular equation. The corrections use only the
sketch and need no further product with the matrix. `hidden_row.py` contains the method. The other
files reproduce every table, every figure and the numbers in the text.

Figure 1 of the paper shows a typical kernel matrix after one pass. On average, ordinary Nyström
recovers 88 percent of the largest eigenvalue but only 38 percent of the twentieth, and both
corrections stay close to the true values.

<img src="paper/figures/typical.png" width="820" alt="Twenty leading eigenvalues of a kernel matrix and their estimates after one pass">

*The 20 leading eigenvalues of a Gaussian kernel matrix of order 5,000 from one pass with $`m=48`$
columns. (a) Means over 64 starts for ordinary Nyström and the size-matched equation. (b) Means of
the estimates divided by the true eigenvalue, with the range from the 5th to the 95th percentile.
Of 186 kernel matrices this one is closest to the median in the error of ordinary Nyström and in the
error ratios of both equations.*

<img src="paper/figures/products.png" width="820" alt="Error against the number of matrix-vector products">

*Error of the leading eigenvalues against the number of matrix-vector products, for 214 test
matrices. The runs start from one pass with 48 columns and add passes (solid) or columns (dashed).
The lines are medians over the matrices and the lists of 5, 10 and 20 leading eigenvalues, grouped
by the decay of the spectrum.*

## The method

Let $A$ be a positive semidefinite matrix with eigenvalues $\theta_1\ge\theta_2\ge\dots$ and let
$\Omega$ be a Gaussian matrix with $m$ columns. After $q$ passes the trial space is the range of
$K=[\Omega,A\Omega,\dots,A^{q-1}\Omega]$. The Nyström values $\ell_1\ge\ell_2\ge\dots$ and their
coefficient vectors solve

```math
T c_k=\ell_k\,C c_k,\qquad c_k^\top C c_k=1,\qquad C=K^\top AK,\quad T=K^\top A^2K,\quad S=K^\top K,
```

and $\ell_i\le\theta_i$. For a target $i$ let $c_k(t)=[I,tI,\dots,t^{q-1}I]c_k$ and
$R_i=1/(c_i^\top Sc_i)$, and form the sums over the lower pairs with $k,l>i_1$

```math
S_1(t)=\sum_{k>i_1}\frac{\lVert c_k(t)\rVert^2}{\ell_i-\ell_k},\qquad
S_2(t)=\sum_{k>i_1}\frac{\lVert c_k(t)\rVert^2}{(\ell_i-\ell_k)^2},\qquad
S_3(t)=\sum_{k,l>i_1}\frac{(c_k^\top Sc_l)\,c_k(t)^\top c_l(t)}{(\ell_i-\ell_k)(\ell_i-\ell_l)}.
```

The default is $i_1=i+1$. It leaves out the next lower pair, because a value $\ell_{i+1}$ close to
$\ell_i$ would dominate the sums. If $\ell_i$ equals $\ell_{i-1}$ or $\ell_{i+1}$, both estimates are
$\ell_i$. Otherwise $i_1$ is lowered while $\ell_{i_1}=\ell_{i_1+1}$, so equal values stay together. In
the code two values count as equal if they differ by at most $10\nu$. Here $\nu$ is a small shift for
numerical stability, by default machine epsilon times an estimate of the trace of $A$. The unit
equation and the size-matched equation are

```math
t(t-\ell_i)\,S_1(t)=1,\qquad\qquad t(t-\ell_i)\,\{R_iS_3(t)-S_2(t)\}=(t-R_i)\,S_1(t).
```

A solution $t>\ell_i$ estimates $\theta_i$. Let $a$ and $b$ be the solutions of
$\rho t(t-\ell_i)S_1(t)=1$ for $\rho=2$ and $\rho=1/2$, and let $F$ be the left side of the size-matched
equation minus the right side. The size-matched estimate is $a$ if $F(a)\ge0$ or $b\le a$. Otherwise
it is $b$ if $F(b)\le0$, and a zero of $F$ between $a$ and $b$ if $F(b)>0$. For a sorted list of
leading eigenvalues the paper recommends the size-matched equation.

```python
import numpy as np
from hidden_row import Sketch

Omega = np.random.default_rng(0).standard_normal((n, 48))
sketch = Sketch(lambda V: A @ V, Omega, q=2)

sketch.ordinary(10)             # ordinary Nyström values of the ten leading eigenvalues
sketch.corrected(10)            # size-matched equation, in decreasing order
sketch.corrected(10, 'unit')    # unit equation, in decreasing order
sketch.matched(0)               # size-matched equation for the largest eigenvalue
sketch.matched(0, cutoff=2)     # the same if the three largest eigenvalues form a group
sketch.gap_quotient(0)          # gap to the next Nyström value divided by the unit correction
```

The matrix enters only through the function $V\mapsto AV$, which is called once per pass. If $A$ has
rank $qm$, the ordinary values are exact and the corrected values are too large.
`python example.py` compares the estimates on a kernel matrix.

For a single eigenvalue `gap_quotient` helps to choose an equation. In the experiments the
size-matched equation had the smaller sum of squared relative errors over the cases with a quotient
above $1$, and the unit equation over those with a quotient below $1/2$. The rule can fail for equal
eigenvalues.

## Installation

Python 3.11 or later. `hidden_row.py` needs only NumPy and SciPy. The next command installs the
versions behind the paper. All commands run in the main folder of the repository.

    pip install -r requirements.txt

## Reproduce the tables, the figures and the numbers

    python reproduce.py

This takes about ten seconds. The program reads the stored estimates in `results/`, writes the four
tables, the four figures and the numbers of the text to `output/`, and compares them with the
copies from the paper in `paper/`. It ends with an error code if a table or a number differs. The
layout of a figure can change slightly with another version of Matplotlib or another font.

| Item | Contents | Result files |
|---|---|---|
| Figure 1 | twenty eigenvalues of a typical kernel matrix after one pass | `comparison_q1` |
| Figure 2 | errors against the width for three known spectra, and the limits for one pass | `rates_q1_a1.5`, `rates_q2_a1.2`, `ties_m*` |
| Table 1 | pooled losses for one to four passes | `comparison_q*`, `third_q*` |
| Figure 3 | error against the number of products | `comparison_q1`, `comparison_q2`, `products_*` |
| Table 2 | large kernel matrices | `large_*`, `ritz_*` |
| Table 3 | three published one-pass estimates | `comparison_q1`, `published_q1` |
| Figure 4 | error against the scaled gap | `comparison_q1`, `comparison_q2` |
| Table 4 (journal version: Table SM1) | ablation: other cutoffs and other brackets | `cutoffs_q*`, `brackets_q*` |
| Text | exponential spectrum, accuracy in double precision | `rates_q1_exp`, `precision` |

The files `tables.py`, `figures.py` and `text_numbers.py` in `analysis/` have one function for each
table, figure and section. `python -m analysis.text_numbers` prints every computed number next to
the number in the paper.

## Rerun the experiments

Every experiment is a module that writes new files to `output/results/`. The next command uses
them, and the stored files for everything else:

    python reproduce.py --results output/results

| Command | Experiment | Time |
|---|---|---|
| `python -m experiments.comparison 1 2 3 4` | first and second group of matrices, one to four passes, 64 starts, four methods | 12 min |
| `python -m experiments.comparison 1 2 3 4 --third` | the same for the third group | 3 min |
| `python -m experiments.products` | more passes or more columns | 17 min |
| `python -m experiments.published` | three published one-pass estimates | 10 s |
| `python -m experiments.brackets 1 2 3 4` | other brackets for the size-matched equation | 2 min |
| `python -m experiments.cutoffs 1 2 3 4` | other cutoffs for both equations | 11 min |
| `python -m experiments.rates` | known spectra, errors against the width | 10 min |
| `python -m experiments.ties` | three equal eigenvalues | 2 min |
| `python -m experiments.precision` | comparison with 250 digits | 6 min |
| `python -m experiments.large` | three data sets with up to 59,535 rows | 12 min |
| `python -m experiments.ritz` | independent reference values for them | 5 min |

The times are approximate, for a desktop computer with ten cores and `--workers 7`. This option sets
the number of processes, by default half of the cores. The last two commands use `--threads` instead
and need three of the public data sets:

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
| `data/` | eigenvalues of the 267 test matrices, list of the data sources |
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

The 216 kernel matrices come from 30 public data sets: 24 from the
[LIBSVM data collection](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/), four from the
[UCI repository](https://archive.ics.uci.edu),
[MNIST](http://yann.lecun.com/exdb/mnist/) and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). `data/README.md` names their
sources. The repository contains the eigenvalues of the matrices and not the data sets. A Gaussian
matrix has the same law in every orthonormal basis, so the eigenvalues are enough for the
experiments.

    python -m matrices.download          # 540 MB, checks the SHA-256 value of every file
    python -m matrices.kernels A B C E   # eigenvalues of the kernel matrices, 6 min for each panel
    python -m matrices.others            # eigenvalues of the 51 other matrices, one minute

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
