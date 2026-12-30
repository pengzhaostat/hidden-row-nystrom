# Test matrices

| File | Contents |
|---|---|
| `kernels_A.npz`, `kernels_B.npz`, `kernels_C.npz` | eigenvalues of 62 kernel matrices each, in decreasing order |
| `matrices_D.npz` | eigenvalues of 28 other matrices |
| `sources.json` | address, size, SHA-256 value and number of rows of the 24 public data sets |

The name of a kernel matrix has the data set and the kernel. Let $d$ be the distance of two rows,
and let $b_1$ and $b_2$ be the medians of $d$ and $d^2$ over all pairs of rows.

| Name | Kernel |
|---|---|
| `{data set}_RBF_median_{c}` | $e^{-cd^2/b_2}$ for $c=2,8,32,128$ |
| `{data set}_Laplacian` | $e^{-d/b_1}$ |
| `{data set}_cosine` | inner product of rows with length one, only for text data |

Panels A and B use the same 12 data sets with different rows, and panel C uses 12 further data
sets. Every matrix has the order 5,000, or the number of the remaining rows if this is smaller.
Some zero eigenvalues have negative values of the size of the rounding error. The programs replace
them by zero.

`python -m matrices.kernels` and `python -m matrices.others` compute these files again.
`python -m matrices.download` puts the public data sets into `data/raw/`, which is not part of the
repository. The data sets are in the
[LIBSVM data collection](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/), except for
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT license) and the Enron part
of [Bag of Words](https://archive.ics.uci.edu/dataset/164/bag+of+words) in the UCI repository
(CC BY 4.0). The page of the LIBSVM collection names the original source of every data set.
