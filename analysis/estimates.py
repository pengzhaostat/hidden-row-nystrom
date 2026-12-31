"""Losses and error ratios from the result files. Used by tables.py, figures.py and text_numbers.py.

Two kinds of cases occur in the paper.
Combinations: a matrix with a list length k = 5, 10, 20. The loss of a start is sum_(i <= k) (estimate_i - theta_i)^2 / (k theta_k^2),
with the k estimates in decreasing order.
Single eigenvalues: a matrix with a target i <= 20. The estimates keep their original order.
"""
import warnings
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from experiments.common import STORED, TARGETS, spectrum

RESULTS = [STORED]                          # folders that are searched for a result file, in this order
PASSES = (1, 2, 3, 4)
LENGTHS = (5, 10, 20)
ORDINARY, JACKKNIFE, UNIT, MATCHED = range(4)
SMALLEST_LOSS = 1e-12                       # combinations with a smaller mean ordinary loss are not counted
SMALLEST_ERROR = 1e-6                       # single eigenvalues with a smaller ordinary relative error are not counted


@lru_cache(maxsize=None)
def read(name):
    """The arrays of a result file"""
    for folder in RESULTS:
        if (folder / name).exists():
            with np.load(folder / name) as z:
                return {key: z[key] for key in z.files}
    raise FileNotFoundError(f'{name} in ' + ', '.join(map(str, RESULTS)))


def main_run(q):
    return read(f'comparison_q{q}.npz')


def is_kernel():
    """True for the 186 kernel matrices, False for the 28 other matrices"""
    return main_run(1)['group'] != 'D'


def third_is_kernel():
    """True for the 30 kernel matrices of the third group, False for its 23 other matrices"""
    return read('third_q1.npz')['group'] == 'E'


# Combinations of a matrix and a list length -----------------------------------------------------------------------------------

def losses(estimates, theta):
    """matrices x lengths x starts x methods, from estimates with the axes matrices x starts x methods x targets"""
    theta, out = theta[:, None, None], []
    for k in LENGTHS:
        x = -np.sort(-estimates[..., :k], axis=-1)
        out.append(((x - theta[..., :k]) ** 2).sum(-1) / (k * theta[..., k - 1] ** 2))
    return np.stack(out, axis=1)


@lru_cache(maxsize=None)
def main_losses(q):
    z = main_run(q)
    return losses(z['estimates'], z['theta'])


@lru_cache(maxsize=None)
def mean_losses(q):
    """matrices x lengths x methods: mean over the starts"""
    return main_losses(q).mean(2)


@lru_cache(maxsize=None)
def third_losses(q):
    """The losses on the 53 matrices of the third group, with the axes of main_losses"""
    z = read(f'third_q{q}.npz')
    return losses(z['estimates'], z['theta'])


def matrix_sets(loss, third):
    """Parts of two arrays whose first axis is the matrix: kernel matrices and other matrices of the first two groups, and the same
    for the third group"""
    return loss[is_kernel()], loss[~is_kernel()], third[third_is_kernel()], third[~third_is_kernel()]


@lru_cache(maxsize=None)
def cutoff_losses(q):
    """The four parts of matrix_sets. The last axis has the ordinary value, and then the unit and the size-matched equation for
    i_1 = i, for i_1 = i + 1 and for i_1 = i + 2."""
    z = read(f'cutoffs_q{q}.npz')
    old = np.isin(z['group'], list('ABCD'))
    return matrix_sets(z['loss'][old], z['loss'][~old])


@lru_cache(maxsize=None)
def bracket_losses(q):
    """Kernel matrices and other matrices of the first two groups. The last axis has the ordinary value, and then the size-matched
    equation for the brackets c = 1.5, 2, 3."""
    z = read(f'brackets_q{q}.npz')
    loss = losses(np.concatenate([z['ordinary'][:, :, None], z['matched']], 2), z['theta'])
    return loss[is_kernel()], loss[~is_kernel()]


def pooled(loss):
    """Pooled losses divided by that of ordinary Nyström, and their standard errors, for matrices x lengths x starts x methods.

    The pooled loss is the sum of the mean losses over all matrices and lengths. The starts of different matrices are independent."""
    total = loss.sum(1)
    ordinary = total[..., ORDINARY].mean(1).sum()
    ratio = total.mean(1).sum(0) / ordinary
    variance = (total - ratio * total[..., :1]).var(1, ddof=1).sum(0) / loss.shape[2]
    return ratio, np.sqrt(variance) / ordinary


def root_mean(loss):
    """Square root of the mean over all axes except the last one"""
    return np.sqrt(loss.mean(tuple(range(loss.ndim - 1))))


def typical_matrix():
    """Number of the kernel matrix that is closest to the median after one pass, for lists of ten eigenvalues.

    The 186 matrices are ranked by the ordinary loss and by the loss ratios of the two equations. The largest distance of these three
    ranks from the middle rank is smallest for this matrix."""
    loss, numbers = mean_losses(1)[:, LENGTHS.index(10)], np.flatnonzero(is_kernel())
    values = np.c_[loss[:, ORDINARY], loss[:, [UNIT, MATCHED]] / loss[:, [ORDINARY]]][numbers]
    ranks = values.argsort(0).argsort(0)
    return int(numbers[np.abs(ranks - (len(numbers) - 1) / 2).max(1).argmin()])


def decay_groups():
    """The groups of the figure with the number of products. Each is an array matrices x lengths."""
    x = np.array([[a[95] / a[k - 1] for k in LENGTHS] for a in spectra()])
    return {'slow': x >= .5, 'moderate': (x < .5) & (x > .1), 'fast': x <= .1}


@lru_cache(maxsize=None)
def product_losses():
    """{(q, m): matrices x lengths x (ordinary, unit, size-matched)}: mean losses for 48, 96, 144 and 192 products, from more passes
    with 48 columns or from more columns with one pass"""
    out = {(q, 48): mean_losses(q)[..., [ORDINARY, UNIT, MATCHED]] for q in (1, 2)}
    for q, m in ((3, 48), (4, 48), (1, 96), (1, 144), (1, 192)):
        z = read(f'products_q{q}_m{m}.npz')
        assert (z['name'] == main_run(1)['name']).all()
        out[q, m] = z['loss'].mean(2)
    return out


# Single eigenvalues -----------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def single(q):
    """Arrays with the axes matrices x targets, unless noted otherwise:

    theta        eigenvalue
    ordinary     mean squared error of the ordinary value
    ratio        methods x matrices x targets: mean squared error of each method divided by the ordinary one
    relative     ordinary relative root mean squared error
    used         True if this error is at least 1e-6
    quotient     matrices x starts x targets: observed gap divided by the unit correction
    gap          median of the quotient over the starts
    bias_share   squared bias of the ordinary value divided by its mean squared error
    """
    z = main_run(q)
    theta, estimates = z['theta'][:, :TARGETS], z['estimates']
    error = np.moveaxis(((estimates - theta[:, None, None]) ** 2).mean(1), 1, 0)
    correction = estimates[:, :, UNIT] - estimates[:, :, ORDINARY]
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')                                 # targets without a correction on any start give nan
        quotient = z['gap'] / np.where(correction > 0, correction, np.nan)
        gap = np.nanmedian(quotient, 1)
        relative = np.sqrt(error[ORDINARY]) / theta
        ratio = error / error[ORDINARY]
        bias_share = 1 - estimates[:, :, ORDINARY].var(1, ddof=1) / error[ORDINARY]
    return SimpleNamespace(theta=theta, estimates=estimates, ordinary=error[ORDINARY], ratio=ratio, relative=relative,
                           used=relative >= SMALLEST_ERROR, quotient=quotient, gap=gap, width=int(z['width']), bias_share=bias_share)


@lru_cache(maxsize=None)
def spectra():
    """The complete spectra of the 214 matrices, in decreasing order"""
    z = main_run(1)
    return [np.sort(spectrum(panel, name))[::-1] for panel, name in zip(z['group'], z['name'])]


@lru_cache(maxsize=None)
def spectral_quantities(m, g=0.1):
    """The quantities of the one-pass conditions for every target (matrices x targets), with r the number of eigenvalues above
    (1 - g) theta_i: r, d_eff / m, v_tail / (m theta_i^2), and the relative gap 1 - theta_(i+1) / theta_i"""
    out = np.zeros((4, len(spectra()), TARGETS))
    for k, a in enumerate(spectra()):
        for i in range(TARGETS):
            r = int((a > (1 - g) * a[i]).sum())
            tail = a[r:]
            square = (tail ** 2).sum()
            out[:, k, i] = (r, tail.sum() ** 2 / square / m if square > 0 else 0,
                            ((tail - tail.mean()) ** 2).sum() / (m * a[i] ** 2) if len(tail) else 0, 1 - a[i + 1] / a[i])
    return SimpleNamespace(r=out[0], effective=out[1], tail=out[2], gap=out[3])


def one_pass_conditions():
    """True for the one-pass targets with r <= m / 2, d_eff >= 2 m and v_tail <= m theta_i^2 / 2 that are counted"""
    s = single(1)
    x = spectral_quantities(s.width)
    return s.used & (x.r <= s.width / 2) & (x.effective >= 2) & (x.tail <= .5)


# Known spectra ----------------------------------------------------------------------------------------------------------------

def mse_ratio(error, ordinary):
    """Mean squared error divided by the ordinary one, and its standard error. The first axis has independent starts, or independent
    sketches with several draws each."""
    x, y = ((e ** 2).reshape(len(e), -1).mean(1) for e in (error, ordinary))
    ratio = x.mean() / y.mean()
    return ratio, (x - ratio * y).std(ddof=1) / y.mean() / np.sqrt(len(x))


def limits(alpha):
    """The limits of m times the error ratio for one pass and the eigenvalues j^(-alpha) with alpha > 1: unit and size-matched"""
    return 2 * alpha, 2 * (2 * alpha - 1) * (alpha - 1) / (3 * alpha)


@lru_cache(maxsize=None)
def known_spectrum(design):
    """{width m: {method: (error ratio, standard error)}} for the largest eigenvalue. The design is one of experiments/rates.py, or
    'ties' for three equal eigenvalues."""
    if design == 'ties':
        runs = {m: read(f'ties_m{m}.npz') for m in (32, 64, 128, 256, 512)}
        errors = {m: dict(zip(z['columns'], np.moveaxis(z['errors'], -1, 0))) for m, z in runs.items()}
    else:
        z = read(f'rates_{design}.npz')
        errors = {int(m): dict(zip(z['columns'], (z[f'm{m}'] - z[f'theta_m{m}']).T)) for m in z['widths']}
    return {m: {str(name): mse_ratio(x, error['ordinary']) for name, x in error.items()} for m, error in errors.items()}
