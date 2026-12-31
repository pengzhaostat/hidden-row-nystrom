# Stored estimates

These files are the runs behind the paper. The programs in `experiments/` write them, and `analysis/`
reads them. All files are NumPy archives without pickled objects:

```python
import numpy as np

z = np.load('results/comparison_q1.npz')
z['estimates'].shape        # (214, 64, 4, 20): matrices, starts, methods, eigenvalues
```

The matrices have the same order in all files, the order of `group` and `name`. The groups A, B and
C contain the 186 kernel matrices of the first group of the paper, and D has the 28 other matrices.
E and F are the 30 kernel matrices and the 23 other matrices of the third group. `passes` and
`width` are the numbers $q$ and $m$. Both equations leave out the next lower pair ($i_1=i+1$) unless
the table says otherwise.

| Files | Module | Arrays |
|---|---|---|
| `comparison_q1` to `q4` | `comparison` | `theta` (21 leading eigenvalues), `estimates` (matrices, starts, `methods`, eigenvalues), `gap` (observed gap $\ell_i-\ell_{i+1}$) |
| `third_q1` to `q4` | `comparison --third` | the same arrays for the 53 matrices of the third group |
| `cutoffs_q1` to `q4` | `cutoffs` | `loss` (267 matrices, `lengths`, starts, `methods`) for the cutoffs $i_1=i,i+1,i+2$ |
| `products_q*_m*` | `products` | `loss` (matrices, `lengths`, starts, `methods`) |
| `published_q1` | `published` | `estimates` (matrices, starts, `methods`, eigenvalues) in single precision |
| `brackets_q1` to `q4` | `brackets` | `ordinary` (matrices, starts, eigenvalues), `matched` (matrices, starts, `bracket`, eigenvalues) |
| `rates_*` | `rates` | `m16`, `m24`, ... (starts, `columns`) and the eigenvalue `theta_m16`, ... for every width |
| `ties_m32` to `m512` | `ties` | `errors` (sketches, draws, `columns`) of the first of three equal eigenvalues |
| `precision` | `precision` | `difference` from 250 digits, `missing` (relative error of the ordinary value), `relative_gap` (to the next and to the second next value), `smallest_block` |
| `large_{name}_{c}` | `large` | `q1` and `q2` (starts, `methods`, eigenvalues), `reference`, `reference_ordinary`, `times` in seconds with `time_names` |
| `ritz_{name}_{c}` | `ritz` | `values` and `residuals` of the Rayleigh-Ritz method |

The methods are the ordinary Nyström value, the jackknife, the unit equation and the size-matched
equation (`matched`). `lengths` has the numbers 5, 10 and 20 of leading eigenvalues in a loss. The
three published estimates in `published_q1` are described in `experiments/published.py`. All
estimates have the order of the ordinary values. The analysis sorts them where the paper says so.
