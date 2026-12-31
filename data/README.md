# Test matrices

| File | Contents |
|---|---|
| `kernels_A.npz`, `kernels_B.npz`, `kernels_C.npz` | eigenvalues of 62 kernel matrices each, in decreasing order |
| `matrices_D.npz` | eigenvalues of 28 other matrices |
| `kernels_E.npz`, `matrices_F.npz` | third group: eigenvalues of 30 kernel matrices and of 23 other matrices |
| `sources.json` | address, size, SHA-256 value and number of rows of the 30 public data sets |

The name of a kernel matrix has the data set and the kernel. Let $d$ be the distance of two rows,
and let $b_1$ and $b_2$ be the medians of $d$ and $d^2$ over all pairs of rows.

| Name | Kernel |
|---|---|
| `{data set}_RBF_median_{c}` | $e^{-cd^2/b_2}$ for $c=2,8,32,128$ |
| `{data set}_Laplacian` | $e^{-d/b_1}$ |
| `{data set}_cosine` | inner product of rows with length one, only for text data |

Panels A and B use the same 12 data sets with different rows, and panel C uses 12 further data
sets. Panel E uses six data sets that are not in the panels A to C. Every matrix has the order
5,000, or the number of the remaining rows if this is smaller. The module `matrices/others.py`
defines the matrices of D and F.

The cutoff $i_1=i+1$ was chosen after tests on the panels A to D. The matrices E and F were run after
that choice.

Some zero eigenvalues have negative values of the size of the rounding error. The programs replace
them by zero.

`python -m matrices.kernels` and `python -m matrices.others` compute these files again.
`python -m matrices.download` puts the public data sets into `data/raw/`, which is not part of the
repository.

## Sources of the data sets

Most data sets are in the
[LIBSVM data collection](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/). Its page names
the original source of every data set. The others are:

| Name | Data set | License |
|---|---|---|
| `Fashion-MNIST` | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), Xiao, Rasul and Vollgraf (2017) | MIT |
| `MNIST` | [MNIST](http://yann.lecun.com/exdb/mnist/) training images, LeCun, Cortes and Burges (1998) | |
| `Enron` | Enron part of [Bag of Words](https://doi.org/10.24432/C5ZG6P), Newman (2008) | CC BY 4.0 |
| `HAR` | [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013) | CC BY 4.0 |
| `Twitter` | Twitter part of [Buzz in Social Media](https://doi.org/10.24432/C56G6V), Kawala, Douzal, Gaussier and Diemert (2013) | CC BY 4.0 |
| `MiniBooNE` | [MiniBooNE Particle Identification](https://doi.org/10.24432/C5QC87), Roe (2005) | CC BY 4.0 |

The last four are in the [UCI Machine Learning Repository](https://archive.ics.uci.edu). The
repository contains only the eigenvalues of kernel matrices from these data sets.
