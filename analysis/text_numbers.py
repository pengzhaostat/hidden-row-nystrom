"""The numbers in the text of the paper next to the values computed from the result files.

    python -m analysis.text_numbers

Every line has the printed number, the computed value and what it is. A number agrees if the value rounds to it. For "at most" and
"at least" the rounded value has to satisfy the bound. "About" stands for words such as "near eight" and allows 15 percent. The
sections are those of the arXiv version. The journal article has the same numbers.
"""
import numpy as np

from analysis.estimates import (JACKKNIFE, LENGTHS, MATCHED, ORDINARY, PASSES, SMALLEST_LOSS, UNIT, bracket_losses, cutoff_losses,
                                decay_groups, is_kernel, known_spectrum, limits, main_losses, main_run, matrix_sets, mean_losses,
                                one_pass_conditions, pooled, product_losses, read, single, spectra, spectral_quantities,
                                third_losses, typical_matrix)
from analysis.tables import LARGE, large_losses, with_published
from experiments.common import DATA, PANELS


def agrees(printed, value):
    """Compares a value with a printed number such as '2,191', '1.6e-10', 'at most 0.77', 'below 5'"""
    *words, number = printed.replace(',', '').split()
    if words == ['about']:
        return abs(value / float(number) - 1) <= .15
    if words in (['below'], ['above']):
        return value < float(number) if words == ['below'] else value > float(number)
    kind = f'.{len(number.split("e")[0].partition(".")[2])}' + ('e' if 'e' in number else 'f')
    rounded = float(format(value, kind))
    if words:
        return {'at most': value <= float(number), 'at least': value >= float(number)}[' '.join(words)]
    return rounded == float(number)


def counted(loss):
    """The combinations (as rows) with a mean ordinary loss of at least 1e-12"""
    return loss[loss[..., ORDINARY] >= SMALLEST_LOSS]


def pooled_sets(q):
    """Pooled losses of the four sets of matrices, not divided by the ordinary loss"""
    return [x.sum((0, 1)) for x in matrix_sets(mean_losses(q), third_losses(q).mean(2))]


# Sections of the paper ------------------------------------------------------------------------------------------------------------

def introduction():
    matrix = typical_matrix()
    mean = 100 * main_run(1)['estimates'][matrix].mean(0) / main_run(1)['theta'][matrix, :20]
    yield '88', mean[ORDINARY, 0], 'figure of a typical matrix: mean ordinary value of the largest eigenvalue, percent of the true value'
    yield '38', mean[ORDINARY, 19], '   of the twentieth'
    yield 'at most 9', np.abs(mean[[UNIT, MATCHED]] - 100).max(), (
        '   "close to the true values": largest distance of a mean of the two equations from the true value, percent')
    loss = product_losses()
    better = loss[1, 48][..., 2] < loss[1, 192][..., 0]
    yield '536', better.sum(), '"often": one pass, size matching with 48 columns better than ordinary Nyström with 192'
    yield '642', better.size, '   number of these comparisons'


def two_equations():
    for alpha, unit, matched in ((1.5, '3', '0.44'), (3, '6', '2.2')):
        yield unit, limits(alpha)[0], f'one pass, eigenvalues of order j^(-{alpha}): limit of m times the ratio, unit equation'
        yield matched, limits(alpha)[1], '   size-matched equation'
    factor = [unit / matched for unit, matched in map(limits, 1 + np.logspace(-3, 6, 500))]
    yield 'above 1.5', min(factor), 'unit equation divided by the size-matched equation, smallest over the exponents'
    yield 'at most 0', np.diff(factor).max(), '   the factor decreases in the exponent: largest increase'


def known_spectra():
    designs = {name: known_spectrum(name) for name in ('q1_a1.5', 'q2_a1.2', 'ties')}
    slopes = [np.polyfit(np.log(list(x)), np.log([x[m][method][0] for m in x]), 1)[0] for x in designs.values()
              for method in ('unit', 'matched')]
    yield 'at most -0.9', max(slopes), 'figure: largest slope of an error ratio against the width, both on logarithmic scales'
    yield 'below 1', max(x[m]['matched'][0] / x[m]['unit'][0] for x in designs.values() for m in x), (
        '   size matching divided by the unit equation, largest over the widths')
    yield 'below 1', max(x[m]['matched'][0] / x[m]['jackknife'][0] for x in designs.values() for m in x if 'jackknife' in x[m]), (
        '   size matching divided by the jackknife, largest over the widths')
    unit, matched = np.array([[m * x[name][0] / limit for name, limit in zip(('unit', 'matched'), limits(1.5))]
                              for m, x in designs['q1_a1.5'].items()]).T
    yield 'at most 12', 100 * np.abs(unit - 1).max(), 'one pass, j^(-1.5): largest distance of the unit ratio from its limit divided by m, percent'
    yield '1.2', matched.min(), '   ratio of size matching divided by its limit over m, smallest'
    yield '1.7', matched.max(), '      largest'
    ratio = [x['jackknife'][0] for x in designs['q1_a1.5'].values()]
    yield '0.27', ratio[0], 'one pass, j^(-1.5): jackknife ratio at 16 columns'
    yield '0.42', ratio[-1], '   at 128 columns'
    ratio = [x['jackknife'][0] for x in designs['q2_a1.2'].values()]
    yield 'about 8', min(ratio), 'two passes, j^(-1.2): smallest jackknife ratio'
    yield 'about 8', max(ratio), '   largest'
    yield '0.25', (1.5 - 1) ** 2, 'jackknife ratio for a bias proportional to m^(-p): (p - 1)^2 for p = 1.5'
    yield '6.8', (3 * 1.2 - 1) ** 2, '   for p = 3 * 1.2 = 3.6'
    for number, z in (('above 1.5', read('rates_q1_a1.5.npz')), ('above 3.6', read('rates_q2_a1.2.npz'))):
        bias = [abs((z[f'm{m}'][:, 0] - z[f'theta_m{m}']).mean()) for m in z['widths']]
        yield number, -np.polyfit(np.log(z['widths']), np.log(bias), 1)[0], '   exponent p of the ordinary bias in the figure, fitted over all widths'
    ratio = [x[method][0] for x in known_spectrum('q1_exp').values() for method in ('unit', 'matched')]
    yield 'at least 0.333', min(ratio), 'exponential decay: smallest ratio of both equations'
    yield 'at most 0.667', max(ratio), '   largest'
    starts = {len(z[f'm{m}']) for z in map(read, ('rates_q1_a1.5.npz', 'rates_q2_a1.2.npz', 'rates_q1_exp.npz')) for m in z['widths']}
    yield '1,000', min(starts), 'starts for every width, smallest number'
    yield '1,000', max(starts), '   largest'
    shapes = {m: read(f'ties_m{m}.npz')['errors'].shape[:2] for m in known_spectrum('ties')}
    for m, number in ((32, '2,800'), (64, '2,800'), (128, '1,400'), (256, '700'), (512, '196')):
        yield number, shapes[m][0], f'three equal eigenvalues, m = {m}: draws of the background rows'
    yield '10', max(leading for _, leading in shapes.values()), '   draws of the leading rows for each of them, largest number'
    yield '10', min(leading for _, leading in shapes.values()), '      smallest'


def matrices():
    for q, number in zip(PASSES, ('above 99.9', '94', '85', '76')):
        s, kernels = single(q), is_kernel()[:, None]
        yield number, 100 * np.median(s.bias_share[s.used & kernels]), (
            f'kernel matrices of the first group: squared bias in percent of the squared error, median, {q} pass' + 'es' * (q > 1))
    table = [pooled(loss) for q in PASSES for loss in matrix_sets(main_losses(q), third_losses(q))]
    error = np.array([100 * e[1:] / r[1:] for r, e in table])
    yield 'at most 10', error[:, UNIT - 1].max(), 'unit equation: largest standard error in the main table, percent of the entry'
    yield 'at most 5', error[:, [JACKKNIFE - 1, MATCHED - 1]].max(), '   other methods'
    ratio = np.array([r for r, _ in table])
    yield 'below 0.5', (ratio[:, [UNIT, MATCHED]] / np.minimum(1, ratio[:, [JACKKNIFE]])).max(), (
        '   both equations divided by the better of ordinary Nyström and the jackknife, largest')
    best = ratio[:, 1:].argmin(1) + 1 == MATCHED
    yield '13', best.sum(), '   entries of 16 in which the size-matched equation is best'
    yield '3', (~best[5::4]).sum(), '      the others: second group at two to four passes'

    loss = np.concatenate([counted(mean_losses(q)) for q in PASSES])
    better = loss < loss[:, :1]
    yield '2,191', len(loss), 'first two groups: combinations of matrix, list length and number of passes'
    yield '2,188', better[:, MATCHED].sum(), '   size matching better than ordinary Nyström'
    yield '2,169', better[:, UNIT].sum(), '   unit equation better'
    yield '1,017', better[:, JACKKNIFE].sum(), '   jackknife better'
    for number, method, name in (('1.48', MATCHED, 'size matching'), ('11.4', UNIT, 'unit equation'), ('658', JACKKNIFE, 'jackknife')):
        yield number, (loss[:, method] / loss[:, ORDINARY]).max(), f'   largest loss ratio, {name}'
    worse = [k for q in PASSES for k in np.flatnonzero(
        ((mean_losses(q)[..., ORDINARY] >= SMALLEST_LOSS) & (mean_losses(q)[..., MATCHED] >= mean_losses(q)[..., ORDINARY])).any(1))]
    yield '1', len(set(worse)), '   number of matrices with an exception of the size-matched equation'
    a = spectra()[worse[0]]
    yield '5,000', len(a), '      its order'
    yield 'below 1', 100 * (1 - a.min() / a.max()), '      largest relative difference of its eigenvalues, percent'

    theta, mean = read('third_q1.npz')['theta'], np.stack([third_losses(q).mean(2) for q in PASSES])
    loss = counted(mean)
    yield '542', len(loss), 'third group: combinations of matrix, list length and number of passes'
    improved = mean[..., [UNIT, MATCHED]].max(-1) < mean[..., ORDINARY]
    yield '539', (improved & (mean[..., ORDINARY] >= SMALLEST_LOSS)).sum(), '   improved by both equations'
    scale = np.stack([k * theta[:, k - 1] ** 2 for k in LENGTHS], 1)[None, ..., None] / theta[:, :1, None] ** 2
    rest = ~improved & (mean[..., ORDINARY] >= SMALLEST_LOSS)
    others = set(read('third_q1.npz')['name'][np.where(rest)[1]])
    yield '1', len(others), f'   number of matrices of the others ({", ".join(others)})'
    yield 'below 1e-12', np.sqrt(mean * scale)[rest].max(), '      largest error of all methods divided by the largest eigenvalue'

    s = single(1)
    poor = s.relative > .5
    yield '4,280', poor.size, 'one pass: single eigenvalues'
    yield '1,984', poor.sum(), '   with an ordinary relative error above 1/2'
    yield '1,984', ((s.ratio[UNIT] < 1) & (s.ratio[MATCHED] < 1))[poor].sum(), '      improved by both equations'
    for method, number, name in ((ORDINARY, '0.68', 'ordinary'), (UNIT, '0.07', 'unit'), (MATCHED, '0.16', 'size-matched')):
        yield number, np.median((np.sqrt(s.ratio[method]) * s.relative)[poor]), f'      median relative error, {name}'
    yield 'above 99', 100 * (s.gap[poor] < .5).mean(), '      with an observed gap below half of the unit correction (median over the starts), percent'
    kernels, weight = is_kernel(), sum(1 / (k * s.theta[:, k - 1] ** 2) for k in LENGTHS)
    yield '76', 100 * (s.ordinary[:, 0] * weight)[kernels].sum() / mean_losses(1)[kernels][..., ORDINARY].sum(), (
        'kernel matrices of the first group, one pass: share of the largest eigenvalue in the pooled ordinary loss, percent')
    yield '166', (s.ratio[MATCHED] < s.ratio[UNIT])[kernels, 0].sum(), '   matrices on which size matching is more accurate for it'
    yield '186', kernels.sum(), '   number of matrices'

    resolvent = main_run(1)['name'] == 'graph resolvent'
    share = [mean_losses(q)[resolvent].sum((0, 1)) / mean_losses(q)[~is_kernel()].sum((0, 1)) for q in PASSES[1:]]
    yield 'at least 79', 100 * min(x[k] for x in share for k in (ORDINARY, MATCHED)), (
        'graph resolvent: smallest share of the ordinary and size-matched loss of its group, percent, 2 to 4 passes')
    a = spectra()[int(np.flatnonzero(resolvent)[0])]
    yield 'below 10', 100 * (1 - a[23] / a[1]), '   difference of its eigenvalues 2 and 24 in percent'


def correction_or_products():
    decay, loss = decay_groups(), product_losses()
    for number, (name, group) in zip(('168', '266', '208'), decay.items()):
        yield number, group.sum(), f'combinations of matrix and list length with {name} decay'
    yield '0', (loss[4, 48][decay['fast']][:, 0] >= SMALLEST_LOSS).sum(), '   with fast decay and an ordinary loss of 1e-12 at 4 passes'
    better, slow = loss[1, 48][..., 2] < loss[1, 192][..., 0], decay['slow'] | decay['moderate']
    yield '417', better[slow].sum(), 'slow or moderate decay: size matching with 48 columns better than ordinary with 192'
    yield '434', slow.sum(), '   number of combinations'
    yield '119', better[decay['fast']].sum(), 'fast decay: size matching with 48 columns better than ordinary with 192'
    after = [(loss[q + 1, 48][..., 0], loss[q, 48][..., 2]) for q in (1, 2, 3)]
    total = sum((more >= SMALLEST_LOSS).sum() for more, _ in after)
    wins = sum(((more < matched) & (more >= SMALLEST_LOSS)).sum() for more, matched in after)
    yield '87', 100 * wins / total, '48 columns: one more pass better than size matching, percent of the combinations'
    yield '1,363', total, '   number of combinations with a mean ordinary loss of at least 1e-12 after the further pass'
    ratio = [x[[UNIT, MATCHED]] / y[ORDINARY] for q in (2, 3) for x, y in zip(pooled_sets(q), pooled_sets(q + 1))]
    yield 'below 1', np.max(ratio), '96 products: pooled loss of an equation divided by the ordinary one with one more pass, largest of 16'
    pairs = [(mean_losses(q)[..., MATCHED], mean_losses(q + 1)[..., ORDINARY]) for q in (2, 3)]
    count = {name: sum((group & (more >= SMALLEST_LOSS)).sum() for _, more in pairs) for name, group in decay.items()}
    wins = {name: sum((group & (matched < more) & (more >= SMALLEST_LOSS)).sum() for matched, more in pairs)
            for name, group in decay.items()}
    for number, name in (('83', 'slow'), ('38', 'moderate')):
        yield number, 100 * wins[name] / count[name], f'   {name} decay: size matching better than one more pass, percent of the combinations'
    yield '1', wins['fast'], '   fast decay: combinations with this result'
    yield '155', count['fast'], '      number of combinations'
    yield 'at least 90', 100 * min(more[decay['slow']].sum() / more.sum() for _, more in pairs), (
        '   slow decay: share of the pooled ordinary loss, percent, smaller one of two')

    runs = [read(f'large_{case}.npz') for case, _ in LARGE]
    ratio = 100 * np.array([large_losses(z, q)[1] for z in runs for q in (1, 2)])
    yield 'at least 1', ratio[:, MATCHED].min(), 'large kernel matrices, size matching: smallest loss in percent of ordinary'
    yield 'at most 4', ratio[:, MATCHED].max(), '   largest'
    yield 'below 1', max(large_losses(z, 2)[0] / (large_losses(z, 1)[0] * np.sqrt(large_losses(z, 1)[1][MATCHED])) for z in runs), (
        '   ordinary root loss after two passes divided by the size-matched one after one pass, largest')
    time = [dict(zip(z['time_names'], z['times'])) for z in runs]
    yield 'at most 0.02', max(t[f'equations{q}'] for t in time for q in (1, 2)), '   both equations for 20 eigenvalues, largest time in seconds'
    yield '4', min(t['pass'] for t in time), '   one product with A, smallest time in seconds'
    yield '8', max(t['pass'] for t in time), '      largest'


def one_pass_estimates():
    s, x = single(1), with_published()
    error = ((x - s.theta[:, None, None]) ** 2).mean(1)
    yield '214', (error[:, [UNIT, MATCHED], 0].max(1) < error[:, [4, 5, 6], 0].min(1)).sum(), (
        'largest eigenvalue: matrices on which both corrections are better than the three estimates')
    yield '0.20', np.sqrt(2 / s.width), '   (2 / m)^(1/2)'
    yield '4,169', s.used.sum(), 'single eigenvalues'
    wins = s.used & (error[:, 5] < error[:, MATCHED])
    yield '344', wins.sum(), '   noise reduction better than size matching'
    yield 'above 0.5', wins[:, 10:].sum() / wins.sum(), '      share of the targets i > 10'


def close_eigenvalues():
    s = {q: single(q) for q in PASSES}
    gap = {q: spectral_quantities(s[q].width).gap for q in PASSES}
    both = {q: np.maximum(s[q].ratio[UNIT], s[q].ratio[MATCHED]) for q in PASSES}

    def total(condition):
        return sum((s[q].used & condition(q)).sum() for q in PASSES)

    yield '3,898', s[2].used.sum(), 'single eigenvalues, two passes'
    fulfilled = one_pass_conditions()
    yield '2,219', fulfilled.sum(), 'one pass: eigenvalues that satisfy the conditions (C1)-(C3)'
    yield '2,219', (both[1][fulfilled] < 1).sum(), '   improved by both equations'
    for equation, name, numbers in ((UNIT, 'unit', ('0.015', '0.33')), (MATCHED, 'size-matched', ('0.042', '0.37'))):
        yield numbers[0], np.median(s[1].ratio[equation][fulfilled]), f'   median error ratio, {name}'
        yield numbers[1], s[1].ratio[equation][fulfilled].max(), '   largest'

    yield '14,436', total(lambda q: True), 'single eigenvalues, all numbers of passes'
    yield '3,102', total(lambda q: gap[q] < .01), '   relative gap below one percent'
    yield '3,012', total(lambda q: (gap[q] < .01) & (s[q].ratio[MATCHED] < 1)), '      improved by size matching'
    yield '2,889', total(lambda q: (gap[q] < .01) & (s[q].ratio[UNIT] < 1)), '      improved by the unit equation'
    yield '1', total(lambda q: (gap[q] >= .01) & (both[q] >= 1)), '   larger gap: cases without an improvement by both'
    many = {q: spectral_quantities(s[q].width).r >= .8 * s[q].width for q in PASSES}
    yield 'above 0.9', total(lambda q: (both[q] >= 1) & many[q]) / total(lambda q: both[q] >= 1), (
        '   all cases without an improvement by both: share with r >= 0.8 m')

    ratio = {'above 1': [], 'below 1/2': []}
    for q in PASSES:
        error = (s[q].estimates / s[q].theta[:, None, None] - 1) ** 2
        quotient = np.where(s[q].used[:, None], s[q].quotient, np.nan)
        with np.errstate(invalid='ignore'):
            for name, cases in (('above 1', quotient > 1), ('below 1/2', quotient < .5)):
                ratio[name].append(error[:, :, MATCHED][cases].sum() / error[:, :, UNIT][cases].sum())
    for (name, values), numbers in zip(ratio.items(), (('0.29', '0.50'), ('1.4', '3.2'))):
        yield numbers[0], min(values), (
            f'quotient of gap and unit correction {name}: sum of squared relative errors, size-matched divided by unit, smallest over the passes')
        yield numbers[1], max(values), '   largest'


def choices():
    """The last axis of the ratios: ordinary value, then unit and size-matched equation for i_1 = i, i + 1, i + 2"""
    everything = np.array([[pooled(loss)[0] for loss in cutoff_losses(q)] for q in PASSES])
    old, third = everything[:, :2].reshape(8, -1), everything[:, 2:].reshape(8, -1)
    for name, ratio in (('first two groups', old), ('third group', third)):
        for equation, first in (('unit equation', 1), ('size matching', 2)):
            yield '8', (ratio[:, first + 2] < ratio[:, first]).sum(), f'{name}, {equation}: rows of 8 with i_1 = i + 1 better than i_1 = i'
    short = np.array([pooled(loss[:, :1])[0] for q in PASSES for loss in cutoff_losses(q)[:2]])
    yield '5', (short[:, 1] < short[:, 3]).sum(), 'first two groups, lists of five: rows with the unit equation better for i_1 = i'
    yield '8', (old[:, 6] < old[:, 4]).sum(), 'first two groups, size matching: rows with i_1 = i + 2 better than i_1 = i + 1'
    yield 'at most 25', 100 * (1 - old[:, 6] / old[:, 4]).max(), '      largest reduction of the loss in percent'
    yield 'above 0.5', (old[:, 5] > old[:, 3]).mean(), '   unit equation: share of the rows with i_1 = i + 2 worse than i_1 = i + 1'
    ratio = np.array([[pooled(loss)[0][1:] for loss in bracket_losses(q)] for q in PASSES])         # passes x sets x (1.5, 2, 3)
    factor, best = ratio.max(-1) / ratio.min(-1), np.array([1.5, 2, 3])[ratio.argmin(-1)]
    yield 'below 2', factor[:, 0].max(), 'kernel matrices: largest factor between the pooled losses for c = 1.5, 2, 3'
    yield '3.2', factor[:, 1].max(), '   other matrices'
    yield '2', best[0].min(), 'one pass: best c, smaller value of both sets'
    yield '2', best[0].max(), '   larger value'
    yield '1.5', best[1:].min(), 'two to four passes: best c, smallest value'
    yield '1.5', best[1:].max(), '   largest value'


def accuracy():
    z, unit_roundoff = read('precision.npz'), np.finfo(float).eps
    to_next, to_second = np.moveaxis(z['relative_gap'], -1, 0)
    to_previous = np.full_like(to_next, np.inf)         # (ell_(i-1) - ell_i) / ell_i
    to_previous[:, 1:] = to_next[:, :-1] / (1 - to_next[:, :-1])
    gap, difference = np.minimum.reduce([to_previous, to_next, to_second - to_next]), z['difference']
    yield '14', len(set(zip(z['group'], z['name']))), 'number of matrices'
    singular = z['smallest_block'] < 1e-15
    yield '3', len(set(zip(z['group'][singular], z['name'][singular]))), '   with a block B_l that is singular to rounding error'
    yield 'at most 3e-11', difference[..., :2].max(), 'largest relative error of the ordinary and the unit values'
    matched = difference[..., 2]
    yield 'at most 3e-10', matched[gap >= 1e-6].max(), 'size-matched value, neighboring values at least 1e-6 ell_i apart'
    yield 'at most 2', (matched * gap)[gap < 1e-6].max() / unit_roundoff, '   otherwise: largest error times the smallest distance / machine epsilon'
    worst = np.unravel_index(matched.argmax(), matched.shape)
    yield '9e-7', matched[worst], '   largest error'
    yield '4e-10', gap[worst], '      the smallest distance there'
    yield '7e-7', z['missing'][worst], '      relative error of the ordinary value there'


def test_matrices():
    order = {panel: {name: len(z[name]) for name in z.files} for panel, z in ((p, np.load(DATA / f)) for p, f in PANELS.items())}
    for number, panels_of_group, name in (('186', 'ABC', 'first group'), ('28', 'D', 'second group'),
                                          ('30', 'E', 'third group, kernels'), ('23', 'F', 'third group, others')):
        yield number, sum(len(order[p]) for p in panels_of_group), f'{name}: number of matrices'
    for panel in 'ABC':
        yield '62', len(order[panel]), f'   panel {panel}'
    for panel, smallest, name in (('D', '569', 'second group'), ('F', '1,000', 'third group, others')):
        yield smallest, min(order[panel].values()), f'{name}: smallest order'
        yield '1,225', max(order[panel].values()), '   largest'
    for panel, sizes in (('B', {'gisette': '1,000', 'mushrooms': '3,124', 'cpusmall': '3,192'}),
                         ('C', {'USPS': '2,291', 'pendigits': '2,494', 'sector': '1,412'})):
        for name, number in sizes.items():
            yield number, order[panel][f'{name}_Laplacian'], f'number of rows, {name}, panel {panel}'
    full = [n for panel in 'ABC' for name, n in order[panel].items()
            if name.rsplit('_Laplacian')[0] not in ('gisette', 'mushrooms', 'cpusmall', 'USPS', 'pendigits', 'sector')
            and name.endswith('_Laplacian')]
    full += list(order['E'].values())
    yield '5,000', min(full), 'rows of the other samples and of the third group, smallest'
    yield '5,000', max(full), '   largest'
    spikes = next(a for a, name in zip(spectra(), main_run(1)['name']) if len(np.unique(a)) == 6)
    yield '6', len(np.unique(spikes)), 'five spikes over a flat level: number of distinct eigenvalues'

    for case, n, features in (('ijcnn1_2', 49990, 22), ('cod-rna_8', 59535, 8), ('shuttle_2', 43500, 9)):
        z = read(f'large_{case}.npz')
        yield f'{n:,}', z['n'], f'order of the large matrix {case}'
        yield f'{features}', z['features'], '   features'
    runs = [read(f'large_{case}.npz') for case, _ in LARGE]
    ordinary = [np.abs(z['reference'] - z['reference_ordinary']) / z['reference'] for z in runs]
    yield 'at most 1.1e-9', np.max(ordinary), 'reference values: largest relative difference from the ordinary values of the same run'
    ritz = [read(f'ritz_{case}.npz') for case, _ in LARGE]
    yield '1.6e-10', max((np.abs(y['values'] - z['reference']) / z['reference']).max() for y, z in zip(ritz, runs)), (
        '   largest relative difference from the Rayleigh-Ritz values')
    yield 'at most 2.8e-10', max((y['residuals'] / y['values']).max() for y in ritz), '   largest relative residual of these'


SECTIONS = {
    'Introduction': introduction, 'Comparison of the two equations': two_equations, 'Known spectra': known_spectra,
    'Kernel matrices and other test matrices': matrices,
    'Correction or more products': correction_or_products, 'Comparison with three one-pass estimates': one_pass_estimates,
    'Close eigenvalues': close_eigenvalues, 'Implementation: accuracy': accuracy, 'Matrices': test_matrices,
    'Ablation: the cutoff index and the bracket': choices}


def report():
    """The lines of the comparison, the number of values that agree, and the number of all values"""
    lines, good, total = [], 0, 0
    for title, section in SECTIONS.items():
        lines += ['', title]
        for printed, value, text in section():
            same = bool(agrees(printed, float(value)))
            good, total = good + same, total + 1
            lines.append(f'  {"agrees " if same else "DIFFERS"}  {printed:>15s}  {float(value):>12.6g}  {text}')
    return [f'{"":9s}  {"in the paper":>15s}  {"computed":>12s}', *lines[1:]], good, total


if __name__ == '__main__':
    text, agree, number = report()
    print('\n'.join(text) + f'\n\n{agree} of {number} numbers agree')
