"""Recomputes a few starts of every experiment and compares them with the files in results/.

Every start has its own seed, so single starts can be repeated. On another computer the values agree up to rounding. The size-matched
value is the most sensitive one. Its rounding error can reach about 1e-6 if two ordinary values nearly agree.
"""
import importlib.util

import numpy as np
import pytest

from analysis.estimates import MATCHED, ORDINARY, UNIT, main_losses, read
from experiments import brackets, comparison, cutoffs, products, published, rates, ties
from experiments.common import TARGETS, THIRD_GROUP, WIDTH, gaussian_start, spectrum, test_matrices
from matrices.sources import RAW, file_name

NAMES = test_matrices()
SOME = range(0, len(NAMES), 30)


def agree(new, old, scale=1., tolerance=1e-6):
    """Same values up to the tolerance times the scale, and nan in the same places"""
    new, old = np.asarray(new, float), np.asarray(old, float)
    assert new.shape == old.shape
    assert (np.isnan(new) == np.isnan(old)).all()
    assert np.nanmax(np.abs(new - old), initial=0.) <= tolerance * scale


@pytest.mark.parametrize('q', (1, 2, 3, 4))
@pytest.mark.parametrize('run, names', (('comparison', NAMES), ('third', test_matrices(THIRD_GROUP))))
def test_main_comparison(q, run, names):
    z = read(f'{run}_q{q}.npz')
    for k in range(0, len(names), 30):
        panel, number, name = names[k]
        assert (z['group'][k], z['name'][k]) == (panel, name)
        a = spectrum(panel, name)
        for s in (0, 63):
            estimates, gap = comparison.one_start(a, gaussian_start(len(a), WIDTH[q], panel, number, q, s), q)
            agree(estimates, z['estimates'][k, s], a[0])
            agree(gap, z['gap'][k, s], a[0])


@pytest.mark.parametrize('q, m', products.SETTINGS)
def test_products(q, m):
    z = read(f'products_q{q}_m{m}.npz')
    for k in SOME[::2]:
        old = z['loss'][k][:, :1]
        agree(products.one_matrix((*NAMES[k], q, m, 1)) / old.max(), old / old.max(), tolerance=1e-6)


@pytest.mark.parametrize('q', (1, 2, 3, 4))
def test_other_cutoffs(q):
    loss = read(f'cutoffs_q{q}.npz')['loss']
    for k in SOME:
        old = loss[k][:, :1]
        agree(cutoffs.one_matrix((*NAMES[k], q, 1)) / old.max(), old / old.max(), tolerance=1e-6)
    default = loss[:len(NAMES)][..., [0, 3, 4]]                         # ordinary, and both equations with i_1 = i + 1
    assert np.allclose(default, main_losses(q)[..., [ORDINARY, UNIT, MATCHED]], rtol=1e-9, atol=1e-20)


def test_published_estimates():
    z = read('published_q1.npz')
    for k in SOME:
        agree(published.one_matrix((*NAMES[k], 2))[:, :, :5], z['estimates'][k, :2, :, :5], spectrum(NAMES[k][0], NAMES[k][2])[0],
              tolerance=1e-5)


@pytest.mark.parametrize('q', (1, 2, 3, 4))
def test_brackets(q):
    z = read(f'brackets_q{q}.npz')
    for k in SOME:
        theta, ordinary, matched = brackets.one_matrix((*NAMES[k], q, 1))
        agree(ordinary, z['ordinary'][k, :1], theta[0])
        agree(matched, z['matched'][k, :1], theta[0])


@pytest.mark.parametrize('design', rates.DESIGNS)
def test_known_spectra(design):
    z = read(f'rates_{design}.npz')
    for m in (16, 32):
        for s in (0, 1):
            agree(rates.one_start((design, m, s)), z[f'm{m}'][s], z[f'm{m}'][s, 0], tolerance=1e-9)


@pytest.mark.parametrize('m', (32, 128, 512))
def test_three_equal_eigenvalues(m):
    z = read(f'ties_m{m}.npz')
    for k in (0, 1):
        old = z['errors'][k, :3]
        agree(ties.one_sketch((m, k, 3)), old, np.abs(old).max(), 1e-6)


@pytest.mark.skipif(importlib.util.find_spec('gmpy2') is None or importlib.util.find_spec('mpmath') is None,
                    reason='needs gmpy2 and mpmath')
def test_double_precision():
    from experiments import precision
    z = read('precision.npz')
    k = list(zip(z['name'], z['passes'])).index(('hastie rbf', 1))
    number = {(panel, name): number for panel, number, name in NAMES}['D', 'hastie rbf']
    _, gap, missing, difference = precision.one_case(('D', number, 'hastie rbf', 1))
    agree(gap, z['relative_gap'][k], tolerance=1e-10)
    agree(missing, z['missing'][k], tolerance=1e-10)
    assert np.max(difference) < 1e-10 and z['difference'][k].max() < 1e-10


@pytest.mark.skipif(not (RAW / file_name('cod-rna')).exists(), reason='needs data/raw/cod-rna (python -m matrices.download cod-rna)')
def test_large_kernel_matrix():
    from experiments import large
    z = read('large_cod-rna_8.npz')
    kernel, n, features, rng = large.problem('cod-rna_8', threads=4)
    assert (n, features) == (z['n'], z['features'])
    for columns in (large.WIDTH, 160):                                  # random numbers of the timing and the reference
        rng.standard_normal((n, columns))
    sketch, = large.sketches_together(kernel, [rng.standard_normal((n, large.WIDTH))], 1, np.finfo(float).eps * n)
    agree(large.estimates(sketch), z['q1'][0], z['q1'][0, 0, 0], tolerance=1e-9)
    assert TARGETS == z['q1'].shape[-1]
