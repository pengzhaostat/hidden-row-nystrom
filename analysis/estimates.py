"""Losses and error ratios from the result files. Used by tables.py, figures.py and text_numbers.py.

Two kinds of cases occur in the paper.
Combinations: a matrix with a rank r = 5, 10, 20. The loss of a start is sum_(i <= r) (estimate_i - theta_i)^2 / (r theta_r^2),
with the r estimates in decreasing order.
Single eigenvalues: a matrix with a target i <= 20. The estimates keep their original order.
"""
import warnings
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from experiments.common import STORED, TARGETS, spectrum

RESULTS = [STORED]                          # folders that are searched for a result file, in this order
PASSES = (1, 2, 3, 4)
RANKS = (5, 10, 20)
ORDINARY, JACKKNIFE, UNIT, MATCHED = range(4)
SMALLEST_LOSS = 1e-12                       # combinations with a smaller mean ordinary loss are not counted
SMALLEST_ERROR = 1e-6                       # single eigenvalues with a smaller ordinary relative error are not counted
SEPARATED = 10                              # observed gap of a separated eigenvalue, in unit corrections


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


# Combinations of a matrix and a rank ------------------------------------------------------------------------------------------

def losses(estimates, theta, sort=True):
    """matrices x ranks x starts x methods, from estimates with the axes matrices x starts x methods x targets"""
    theta, out = theta[:, None, None], []
    for r in RANKS:
        x = estimates[..., :r]
        if sort:
            x = -np.sort(-x, axis=-1)
        out.append(((x - theta[..., :r]) ** 2).sum(-1) / (r * theta[..., r - 1] ** 2))
    return np.stack(out, axis=1)


@lru_cache(maxsize=None)
def main_losses(q, sort=True):
    z = main_run(q)
    return losses(z['estimates'], z['theta'], sort)


@lru_cache(maxsize=None)
def mean_losses(q, sort=True):
    """matrices x ranks x methods: mean over the starts"""
    return main_losses(q, sort).mean(2)


def pooled(loss):
    """Pooled losses divided by that of ordinary Nyström, and their standard errors, for matrices x ranks x starts x methods.

    The pooled loss is the sum of the mean losses over all matrices and ranks. The starts of different matrices are independent."""
    total = loss.sum(1)
    ordinary = total[..., ORDINARY].mean(1).sum()
    ratio = total.mean(1).sum(0) / ordinary
    variance = (total - ratio * total[..., :1]).var(1, ddof=1).sum(0) / loss.shape[2]
    return ratio, np.sqrt(variance) / ordinary


def root_mean(loss):
    """Square root of the mean over all axes except the last one"""
    return np.sqrt(loss.mean(tuple(range(loss.ndim - 1))))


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
    gap          median of this quotient over the starts
    separated    True if it is at least 10
    bias_share   squared bias of the ordinary value divided by its mean squared error
    jackknife_multiple      jackknife correction divided by the missing amount, both as means over the starts
    """
    z = main_run(q)
    theta, estimates = z['theta'][:, :TARGETS], z['estimates']
    error = np.moveaxis(((estimates - theta[:, None, None]) ** 2).mean(1), 1, 0)
    correction = estimates[:, :, UNIT] - estimates[:, :, ORDINARY]
    missing = theta[:, None] - estimates[:, :, ORDINARY]
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')                                 # targets without a correction on any start give nan
        quotient = z['gap'] / np.where(correction > 0, correction, np.nan)
        gap = np.nanmedian(quotient, 1)
        relative = np.sqrt(error[ORDINARY]) / theta
        ratio = error / error[ORDINARY]
        bias_share = 1 - missing.var(1, ddof=1) / error[ORDINARY]
        multiple = (estimates[:, :, JACKKNIFE] - estimates[:, :, ORDINARY]).mean(1) / missing.mean(1)
    used = relative >= SMALLEST_ERROR
    return SimpleNamespace(theta=theta, estimates=estimates, ordinary=error[ORDINARY], ratio=ratio, relative=relative, used=used,
                           quotient=quotient, gap=gap, separated=used & (gap >= SEPARATED), width=int(z['width']),
                           bias_share=bias_share, jackknife_multiple=multiple)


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


@lru_cache(maxsize=None)
def median_spread(q, name='spread'):
    """Median over the starts of the spread, or of the array matched_spread. It is nan if the eigenvalue is not separated."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmedian(read(f'spread_q{q}.npz')[name], 1)


def decay_groups():
    """The groups of the figure with the number of products. Each is an array matrices x ranks."""
    x = np.array([[a[95] / a[r - 1] for r in RANKS] for a in spectra()])
    return {'slow': x >= .5, 'moderate': (x < .5) & (x > .1), 'fast': x <= .1}


@lru_cache(maxsize=None)
def product_losses():
    """{(q, m): matrices x ranks x (ordinary, unit, size-matched)}: mean losses for 48, 96, 144 and 192 products, from more passes
    with 48 columns or from more columns with one pass"""
    out = {(q, 48): mean_losses(q)[..., [ORDINARY, UNIT, MATCHED]] for q in (1, 2)}
    for q, m in ((3, 48), (4, 48), (1, 96), (1, 144), (1, 192)):
        z = read(f'products_q{q}_m{m}.npz')
        assert (z['name'] == main_run(1)['name']).all()
        out[q, m] = z['loss'].mean(2)
    return out


# Known spectra ----------------------------------------------------------------------------------------------------------------

def mse_ratio(error, ordinary):
    """Mean squared error divided by the ordinary one, and its standard error. The first axis has independent starts, or independent
    sketches with several draws each."""
    x, y = ((e ** 2).reshape(len(e), -1).mean(1) for e in (error, ordinary))
    ratio = x.mean() / y.mean()
    return ratio, (x - ratio * y).std(ddof=1) / y.mean() / np.sqrt(len(x))


@lru_cache(maxsize=None)
def controlled(design):
    """For every width m of a design: error ratios with standard errors, ordinary relative error, and averages of the spread.

    The averages have the squared first-order missing amount as weight, as in the theorem on the constants."""
    z, out = read(f'rates_{design}.npz'), {}
    for m in map(int, z['widths']):
        x, theta = z[f'm{m}'], float(z[f'theta_m{m}'])
        error, weight = x[:, :4] - theta, x[:, 5] ** 2
        ratios = [mse_ratio(error[:, k], error[:, ORDINARY]) for k in range(4)]
        out[m] = SimpleNamespace(
            ratio=np.array([r for r, _ in ratios]), standard_error=np.array([s for _, s in ratios]), starts=len(x),
            relative=np.sqrt((error[:, ORDINARY] ** 2).mean()) / theta, spread=np.average(x[:, 4], weights=weight),
            matched_spread=np.average(x[:, 6], weights=weight), jackknife_bound=np.average((x[:, 4] - 1) ** 2, weights=weight))
    return out


PAIR_COLUMNS = ((3, 0), (4, 1), (5, 2), (6, 0), (7, 1), (8, 2))        # error and ordinary error: unit, then size-matched
TIE_COLUMNS = ((6, 3), (8, 4), (16, 5), (7, 3), (9, 4), (17, 5))       # each for the larger, the smaller and the mean, group


@lru_cache(maxsize=None)
def pairs(design, distances):
    """Two close eigenvalues: six (ratio, standard error) for every distance"""
    files = {x: read(f'pairs_{design}_x{x:g}.npz') for x in distances}
    return {x: SimpleNamespace(prediction=2 * float(z['spread']) / int(z['width']), distance_unit=float(z['distance_unit']),
                               ratios=[mse_ratio(z['errors'][:, a], z['errors'][:, b]) for a, b in PAIR_COLUMNS])
            for x, z in files.items()}


@lru_cache(maxsize=None)
def ties(m):
    """Two equal eigenvalues: number of starts and six (ratio, standard error)"""
    x = read(f'ties_m{m}.npz')['values']
    return SimpleNamespace(starts=x.shape[0] * x.shape[1], ratios=[mse_ratio(x[..., a], x[..., b]) for a, b in TIE_COLUMNS])
