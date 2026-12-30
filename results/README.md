# Stored estimates

These files are the runs behind the paper. The programs in `experiments/` write them, and `analysis/`
reads them. All files are NumPy archives without pickled objects:

```python
import numpy as np

z = np.load('results/comparison_q1.npz')
z['estimates'].shape        # (214, 64, 4, 20): matrices, starts, methods, eigenvalues
```

The 214 matrices have the same order in all files, the order of `group` and `name`. The groups A, B
and C contain kernel matrices, and D contains the other matrices. `passes` and `width` are the
numbers $q$ and $m$.

| Files | Module | Arrays |
|---|---|---|
| `comparison_q1` to `q4` | `comparison` | `theta` (21 leading eigenvalues), `estimates` (matrices, starts, `methods`, eigenvalues), `multiplier` (fitted size $\rho$ of the size-matched value, nan without a correction), `gap` (observed gap $\ell_i-\ell_{i+1}$) |
| `products_q*_m*` | `products` | `loss` (matrices, `ranks`, starts, `methods`) |
| `published_q1` | `published` | `estimates` (matrices, starts, `methods`, eigenvalues) in single precision |
| `brackets_q1` to `q4` | `brackets` | `ordinary` (matrices, starts, eigenvalues), `matched` (matrices, starts, `bracket`, eigenvalues) |
| `spread_q1` to `q4` | `spread` | `spread` and `matched_spread` (matrices, starts, eigenvalues), `separated` (matrices, eigenvalues) |
| `rates_*` | `rates` | `m16`, `m24`, ... (starts, `columns`) and the eigenvalue `theta_m16`, ... for every width |
| `onepass` | `onepass` | `{design}_m{m}` (starts, `columns`): errors for $\theta_1=1$, and `{design}_m{m}_population`: quantities of the spectrum |
| `pairs_{design}_x{x}` | `pairs` | `errors` (starts, `columns`), `distance_unit` (the distance $s$ of the paper), `spread` |
| `ties_m16` to `m1024` | `ties` | `values` (sketches, draws, `columns`) |
| `precision` | `precision` | `difference` from 250 digits, `missing` (relative error of the ordinary value), `relative_gap`, `smallest_block` |
| `large_{name}_{c}` | `large` | `q1` and `q2` (starts, `methods`, eigenvalues), `reference`, `reference_ordinary`, `times` in seconds with `time_names` |
| `ritz_{name}_{c}` | `ritz` | `values` and `residuals` of the Rayleigh-Ritz method |

The methods are the ordinary Nyström value, the jackknife, the unit equation and the size-matched
equation (`matched`). The three published estimates in `published_q1` are described in
`experiments/published.py`. All estimates have the order of the ordinary values. The analysis sorts
them where the paper says so.
