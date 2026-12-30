"""The numbers in the text of the paper next to the values computed from the result files.

    python -m analysis.text_numbers

Every line has the printed number, the computed value and what it is. A number agrees if the value rounds to it. For "at most" and
"at least" the rounded value has to satisfy the bound. "About" stands for words such as "near eight" and allows 15 percent. The
sections are those of the long version. The article has a part of these numbers.
"""
import numpy as np

from analysis.estimates import (JACKKNIFE, MATCHED, ORDINARY, PASSES, SMALLEST_LOSS, UNIT, controlled, decay_groups, is_kernel,
                                main_losses, main_run, mean_losses, median_spread, one_pass_conditions, pairs, pooled,
                                product_losses, read, single, spectra, spectral_quantities, ties)
from analysis.figures import scaled_gaps
from analysis.tables import LARGE, endpoint_summary, large_losses, with_published
from experiments.common import DATA, PANELS

LATER = PASSES[1:]                                      # two to four passes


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
        return {'at most': rounded <= float(number), 'at least': rounded >= float(number)}[' '.join(words)]
    return rounded == float(number)


def counted(q):
    """matrix and rank combinations (as rows) with a mean ordinary loss of at least 1e-12"""
    loss = mean_losses(q)
    return loss[loss[..., ORDINARY] >= SMALLEST_LOSS]


def per_pass(printed, values, text):
    """One line for each number of passes"""
    for q, number, value in zip(PASSES, printed.split(), values):
        yield number, value, f'{text}, {q} pass' + 'es' * (q > 1)


def groups():
    return ('kernel matrices', is_kernel()), ('other matrices', ~is_kernel())


# Sections of the paper ------------------------------------------------------------------------------------------------------------

def introduction():
    loss = product_losses()
    better = loss[1, 48][..., 2] < loss[1, 192][..., 0]
    yield '521', better.sum(), 'one pass: size matching with 48 columns better than ordinary Nyström with 192 columns'
    yield '642', better.size, 'number of these comparisons'


def controlled_spectra():
    broad, power = controlled('q2_broad')[32], controlled('q2_a1.2')[32]
    yield '1.84', 100 * broad.ratio[JACKKNIFE], 'two passes, 32 columns, broad background: jackknife, percent of the ordinary error'
    yield '0.215', 100 * broad.ratio[MATCHED], '   size matching'
    yield '7.78', power.ratio[JACKKNIFE], 'two passes, 32 columns, j^(-1.2): jackknife, factor'
    yield '4.21', 100 * power.ratio[MATCHED], '   size matching, percent'
    yield '0.697', controlled('q1_flat')[32].relative, 'flat background, 32 columns: ordinary relative error'
    yield 'about 0.5', controlled('q1_exp')[32].ratio[MATCHED], 'exponential decay, 32 columns: size matching, ratio'
    ratio = [x.ratio[JACKKNIFE] for x in controlled('q1_a1.5').values()]
    yield '0.27', ratio[0], 'j^(-1.5): jackknife ratio at 16 columns'
    yield '0.42', ratio[-1], '   at 128 columns'
    ratio = [x.ratio[JACKKNIFE] for x in controlled('q2_a1.2').values()]
    yield 'about 8', min(ratio), 'j^(-1.2): smallest jackknife ratio'
    yield 'about 8', max(ratio), '   largest'


def matrices():
    all_counted = np.concatenate([counted(q) for q in PASSES])
    better = all_counted < all_counted[:, :1]
    yield '2,191', len(all_counted), 'combinations of matrix, rank and number of passes'
    yield '2,191', better[:, MATCHED].sum(), '   size matching better than ordinary Nyström'
    yield '2,172', better[:, UNIT].sum(), '   unit equation better'
    yield '1,017', better[:, JACKKNIFE].sum(), '   jackknife better'
    starts = [main_losses(q)[mean_losses(q)[..., ORDINARY] >= SMALLEST_LOSS] for q in PASSES]
    yield '140,009', sum((x[..., MATCHED] < x[..., ORDINARY]).sum() for x in starts), 'single starts: size matching better'
    yield '140,224', sum(x[..., ORDINARY].size for x in starts), '   number of starts'
    largest = (all_counted / all_counted[:, :1]).max(0)
    yield '0.77', largest[MATCHED], 'largest loss ratio of size matching'
    yield '658', largest[JACKKNIFE], '   of the jackknife'
    yield '19', (~better[:, UNIT]).sum(), 'cases in which the unit equation is worse than ordinary Nyström'
    yield '19', (counted(1)[:, UNIT] >= counted(1)[:, ORDINARY]).sum(), '   after one pass'

    s = single(1)
    poor = s.relative > .5
    yield '4,280', poor.size, 'one pass: single eigenvalues'
    yield '1,984', poor.sum(), '   with an ordinary relative error above 1/2'
    for method, number, name in ((ORDINARY, '0.68', 'ordinary'), (UNIT, '0.11', 'unit'), (MATCHED, '0.20', 'size-matched')):
        yield number, np.median((np.sqrt(s.ratio[method]) * s.relative)[poor]), f'      median relative error, {name}'
    yield '1,984', ((s.ratio[UNIT] < 1) & (s.ratio[MATCHED] < 1))[poor].sum(), '      improved by both equations'

    resolvent = main_run(1)['name'] == 'graph resolvent'
    a = spectra()[int(np.flatnonzero(resolvent)[0])]
    yield 'below 10', 100 * (1 - a[23] / a[1]), 'graph resolvent: difference of eigenvalues 2 and 24 in percent'
    share = [mean_losses(q)[resolvent].sum((0, 1)) / mean_losses(q)[~is_kernel()].sum((0, 1)) for q in LATER]
    yield 'above 80', 100 * min(x[k] for x in share for k in (ORDINARY, MATCHED)), (
        '   smallest share of the ordinary and size-matched loss of its group, percent, 2 to 4 passes')

    results = {(q, name): pooled(main_losses(q)[group]) for q in PASSES for name, group in groups()}
    error = {key: 100 * e[1:] / r[1:] for key, (r, e) in results.items()}
    for number, (name, _) in zip(('9.9', '5.5'), groups()):
        yield number, error[1, name][UNIT - 1], f'one pass, {name}: standard error of the pooled unit loss, percent of the entry'
        error[1, name][UNIT - 1] = 0
    yield 'below 5', max(x.max() for x in error.values()), '   largest standard error of the other entries of the table'
    unsorted = {(q, name): pooled(main_losses(q, False)[group])[0] for q in PASSES for name, group in groups()}
    factor = np.array([unsorted[key] / results[key][0] for key in results])
    yield '1.4', factor[:, MATCHED].min(), 'without sorting: smallest factor of the pooled size-matched loss'
    yield '2.0', factor[:, MATCHED].max(), '   largest'
    yield 'at most 1.3', factor[:, UNIT].max(), '   largest factor of the unit equation'
    best = {key: x[UNIT] == x.min() for key, x in unsorted.items() if key[0] > 1}
    yield '5', sum(best.values()), '   rows of the table with 2 to 4 passes in which the unit equation is best, of 6'
    yield '0', best[4, 'kernel matrices'], '      among them the kernel matrices at 4 passes'
    loss = np.concatenate([mean_losses(q, False)[mean_losses(q)[..., ORDINARY] >= SMALLEST_LOSS] for q in PASSES])
    yield '2,191', (loss[:, MATCHED] < loss[:, ORDINARY]).sum(), '   combinations with size matching better than ordinary Nyström'
    yield '2,172', (loss[:, UNIT] < loss[:, ORDINARY]).sum(), '   unit equation better'


def correction_or_products():
    decay, loss = decay_groups(), product_losses()
    for number, (name, group) in zip(('168', '266', '208'), decay.items()):
        yield number, group.sum(), f'combinations of matrix and rank with {name} decay'
    yield '0', (loss[4, 48][decay['fast']][:, 0] >= SMALLEST_LOSS).sum(), '   with fast decay and an ordinary loss of 1e-12 at 4 passes'
    use = {key: x[..., 0] >= SMALLEST_LOSS for key, x in loss.items()}
    yield '3,872', sum(x.sum() for x in use.values()), 'combinations of matrix, rank and setting in the figure'
    yield '3,872', sum((x[..., 2] < x[..., 0])[use[key]].sum() for key, x in loss.items()), '   size matching better'
    yield '3,847', sum((x[..., 1] < x[..., 0])[use[key]].sum() for key, x in loss.items()), '   unit equation better'
    better, slow = loss[1, 48][..., 2] < loss[1, 192][..., 0], decay['slow'] | decay['moderate']
    yield '414', better[slow].sum(), 'slow or moderate decay: size matching with 48 columns better than ordinary with 192'
    yield '434', slow.sum(), '   number of combinations'
    yield '107', better[decay['fast']].sum(), 'fast decay: size matching with 48 columns better than ordinary with 192'
    after = [(loss[q + 1, 48][..., 0], loss[q, 48][..., 2]) for q in (1, 2, 3)]
    total = sum((more >= SMALLEST_LOSS).sum() for more, _ in after)
    wins = sum(((more < matched) & (more >= SMALLEST_LOSS)).sum() for more, matched in after)
    yield '91', 100 * wins / total, '48 columns: one more pass better than size matching, percent'

    for name, numbers in (('slow', ('229', '287')), ('moderate', ('176', '520')), ('fast', ('1', '155'))):
        pair = [(mean_losses(q)[decay[name]][:, MATCHED], mean_losses(q + 1)[decay[name]][:, ORDINARY]) for q in (2, 3)]
        yield numbers[0], sum(((x < y) & (y >= SMALLEST_LOSS)).sum() for x, y in pair), (
            f'96 products, {name} decay: size matching better than one more pass')
        yield numbers[1], sum((y >= SMALLEST_LOSS).sum() for _, y in pair), '   number of combinations'
    yield '8', sum(mean_losses(q)[group][..., k].sum() < mean_losses(q + 1)[group][..., ORDINARY].sum()
                   for q in (2, 3) for _, group in groups() for k in (UNIT, MATCHED)), (
        '96 products: pooled losses of either equation below the ordinary one with one more pass, of 8')
    yield '0.012', np.sqrt(mean_losses(2)[is_kernel()][..., MATCHED].mean()), 'kernel matrices: size-matched root loss after 2 passes'
    yield '0.022', np.sqrt(mean_losses(3)[is_kernel()][..., ORDINARY].mean()), '   ordinary root loss after 3 passes'


def large_kernels():
    runs = [read(f'large_{case}.npz') for case, _ in LARGE]
    ratio = 100 * np.array([large_losses(z, q, 10)[1] for z in runs for q in (1, 2)])
    yield 'at least 1', ratio[:, MATCHED].min(), 'size matching: smallest loss in percent of ordinary'
    yield 'at most 5', ratio[:, MATCHED].max(), '   largest'
    yield 'at most 21', ratio[:, UNIT].max(), 'unit equation: largest loss in percent of ordinary'
    yield '5', (ratio[:, JACKKNIFE] > 100).sum(), 'rows of the table (of 8) in which the jackknife increases the loss'
    time = [dict(zip(z['time_names'], z['times'])) for z in runs]
    equations = np.array([[t[f'equations{q}'] for q in (1, 2)] for t in time])
    rest = np.array([[t[f'rest{q}'] for q in (1, 2)] for t in time])
    one_pass = [t['pass'] for t in time]
    yield 'at most 0.02', equations.max(), 'both equations for 20 eigenvalues, largest time in seconds'
    yield '4.4', min(one_pass), 'products with A, smallest time (one pass) in seconds'
    yield '16.2', 2 * max(one_pass), '   largest time (two passes)'
    yield 'at most 8', max(one_pass), '   largest time of one pass'
    yield 'below 3', 100 * (equations / (equations + rest)).max(), 'equations in percent of the time without products, largest'
    ordinary = [np.abs(z['reference'] - z['reference_ordinary']) / z['reference'] for z in runs]
    yield 'at most 1.1e-9', np.max(ordinary), 'reference values: largest relative difference from the ordinary values of the same run'
    ritz = [read(f'ritz_{case}.npz') for case, _ in LARGE]
    yield '1.6e-10', max((np.abs(y['values'] - z['reference']) / z['reference']).max() for y, z in zip(ritz, runs)), (
        '   largest relative difference from the Rayleigh-Ritz values')
    yield 'at most 2.8e-10', max((y['residuals'] / y['values']).max() for y in ritz), '   largest relative residual of these'
    error = np.concatenate([(e / r)[1:] for z in runs for q in (1, 2) for _, r, e in [large_losses(z, q, 10)]])
    yield 'at least 4', 100 * error.min(), 'smallest standard error of the ten leading eigenvalues, percent of the entry'
    yield 'at most 26', 100 * error.max(), '   largest'
    shapes = (('ijcnn1_2', 49990, 22), ('cod-rna_8', 59535, 8), ('shuttle_2', 43500, 9))
    for case, n, features in shapes:
        z = read(f'large_{case}.npz')
        yield f'{n:,}', z['n'], f'order of the matrix {case}'
        yield f'{features}', z['features'], '   features'


def one_pass_estimates():
    s, x = single(1), with_published()
    theta = s.theta[:, None, None]
    error, largest = ((x - theta) ** 2).mean(1), np.abs(x - theta).max(3).mean(1)
    published, corrections = [4, 5, 6], [UNIT, MATCHED]
    yield '214', (error[:, corrections, 0].max(1) < error[:, published, 0].min(1)).sum(), (
        'largest eigenvalue: matrices on which both corrections are better than the three estimates')
    yield '0.20', np.sqrt(2 / s.width), '   (2 / m)^(1/2)'
    separated = is_kernel() & (s.gap[:, 0] >= 10)
    yield '75', separated.sum(), '   separated kernel matrices'
    relative = np.sqrt((error[separated][:, :4, 0] / s.theta[separated, :1] ** 2).mean(0))
    for number, value, name in zip(('0.037', '0.010', '0.008', '0.003'), relative, ('ordinary', 'jackknife', 'unit', 'size-matched')):
        yield number, value, f'      relative error, {name}'
    yield '4,169', s.used.sum(), 'single eigenvalues'
    yield '210', s.used[:, 0].sum(), '   largest eigenvalues among them'
    yield '2', (s.used & (error[:, ORDINARY] < error[:, MATCHED])).sum(), '   ordinary Nyström better than size matching'
    wins = s.used & (error[:, 5] < error[:, MATCHED])
    yield '500', wins.sum(), '   noise reduction better than size matching'
    yield '391', wins[:, 10:].sum(), '      at indices 11 to 20'
    deviation = x.std(1)
    yield '500', (deviation[:, 5] < deviation[:, MATCHED])[wins].sum(), '      with the smaller standard deviation'
    bias = np.abs(x[:, :, 5].mean(1) / s.theta - 1)
    yield '0.08', np.median(bias[wins]), '      median absolute relative bias of noise reduction'
    yield '0.39', np.median(bias[s.used & ~wins]), '      the same for the other eigenvalues'
    yield '214', (largest[:, corrections].max(1) < largest[:, published].min(1)).sum(), (
        'mean maximum error over 20 eigenvalues: matrices on which both corrections are better than the three estimates')


def close_eigenvalues():
    s = {q: single(q) for q in PASSES}
    gap = {q: spectral_quantities(s[q].width).gap for q in PASSES}
    both = {q: np.maximum(s[q].ratio[UNIT], s[q].ratio[MATCHED]) for q in PASSES}

    def total(condition):
        return sum((s[q].used & condition(q)).sum() for q in PASSES)

    yield '14,436', total(lambda q: True), 'single eigenvalues, all numbers of passes'
    yield '3,898', s[2].used.sum(), '   two passes'
    fulfilled, few = one_pass_conditions(), spectral_quantities(48).r <= 24
    yield '2,219', fulfilled.sum(), 'one pass: eigenvalues that satisfy the conditions of setting (O)'
    yield '174', fulfilled.any(1).sum(), '   number of matrices'
    yield '2,191', (fulfilled & (s[1].relative > .1)).sum(), '   ordinary relative error above 0.1'
    yield '1,515', (fulfilled & (gap[1] < .1)).sum(), '   next eigenvalue within ten percent'
    yield '227', (fulfilled & (gap[1] < .01)).sum(), '   within one percent'
    for equation, name, numbers in ((UNIT, 'unit', ('0.03', '0.25')), (MATCHED, 'size-matched', ('0.07', '0.39'))):
        yield numbers[0], np.median(s[1].ratio[equation][fulfilled]), f'   median error ratio, {name}'
        yield numbers[1], s[1].ratio[equation][fulfilled].max(), '   largest'
    others = s[1].used & few & ~fulfilled
    yield '1,353', others.sum(), 'other eigenvalues with r <= m/2'
    yield '1,353', (both[1][others] < 1).sum(), '   improved by both equations'
    x, group = scaled_gaps(1)
    yield '0.09', np.median(s[1].ratio[MATCHED][group][x < .3]), 'one pass, scaled gap below 0.3: median size-matched ratio'

    yield '3,102', total(lambda q: gap[q] < .01), 'relative gap below one percent'
    yield '3,043', total(lambda q: (gap[q] < .01) & (s[q].ratio[MATCHED] < 1)), '   improved by size matching'
    yield '2,944', total(lambda q: (gap[q] < .01) & (s[q].ratio[UNIT] < 1)), '   improved by the unit equation'
    yield '895', total(lambda q: (gap[q] < .01) & (s[q].relative > .1)), '   ordinary relative error above 0.1'
    yield '895', total(lambda q: (gap[q] < .01) & (s[q].relative > .1) & (s[q].ratio[MATCHED] < 1)), '      improved by size matching'
    yield '0', total(lambda q: (gap[q] >= .01) & (both[q] >= 1)), 'larger gap: cases without an improvement by both'
    many = {q: spectral_quantities(s[q].width).r >= .8 * s[q].width for q in PASSES}
    yield '174', total(lambda q: both[q] >= 1), 'cases without an improvement by both'
    yield '171', total(lambda q: (both[q] >= 1) & many[q]), '   with r >= 0.8 m'
    q = max(PASSES, key=lambda q: s[q].ratio[MATCHED][s[q].used].max())
    worst = s[q].ratio[MATCHED][s[q].used].argmax()
    ratio, error = s[q].ratio[MATCHED][s[q].used][worst], s[q].relative[s[q].used][worst]
    yield '53', ratio, 'largest error ratio'
    yield '1.6e-6', error, '   relative error before the correction'
    yield '1.2e-5', np.sqrt(ratio) * error, '   after the correction'

    matched_better = {q: s[q].ratio[MATCHED] < s[q].ratio[UNIT] for q in PASSES}
    shares = {'median': [], 'single': []}
    for q in PASSES:
        x = s[q]
        each = np.broadcast_to(x.used[:, None], x.quotient.shape), np.broadcast_to(matched_better[q][:, None], x.quotient.shape)
        for name, quotient, used, better in (('median', x.gap, x.used, matched_better[q]), ('single', x.quotient, *each)):
            with np.errstate(invalid='ignore'):
                small, large = used & (quotient < .5), used & (quotient >= 1)
            shares[name].append((100 * (~better[small]).mean(), 100 * better[large].mean()))
    for name, text, numbers in (('median', 'median quotient of gap and unit correction', ('85', '97')),
                                ('single', 'quotient from a single start', ('81', '96'))):
        low, high = np.min(shares[name], 0)
        yield f'at least {numbers[0]}', low, f'{text}, below 1/2: unit equation better, percent, smallest over the passes'
        yield f'at least {numbers[1]}', high, '   above 1: size matching better'
    factor = [np.median(s[q].ratio[UNIT][s[q].separated]) / np.median(s[q].ratio[MATCHED][s[q].separated]) for q in PASSES]
    yield '10', factor[1], 'separated eigenvalues: median unit ratio divided by median size-matched ratio, 2 passes'
    yield 'at least 3', min(factor[0], *factor[2:]), '   smallest of the other numbers of passes'
    yield 'at most 6', max(factor[0], *factor[2:]), '   largest'


def spread():
    s = {q: single(q) for q in PASSES}
    kappa, matched = ({q: median_spread(q, name)[s[q].separated] for q in PASSES} for name in ('spread', 'matched_spread'))
    ratio = {q: s[q].ratio[:, s[q].separated] for q in PASSES}
    yield '4,826', sum(s[q].separated.sum() for q in PASSES), 'separated eigenvalues'
    yield from per_pass('0.07 0.13 0.22 0.32', [np.median(2 * kappa[q] / s[q].width) for q in PASSES], 'median of 2 kappa / m')
    yield from per_pass('0.07 0.14 0.26 0.36', [np.median(ratio[q][UNIT]) for q in PASSES], 'median ratio, unit')
    yield from per_pass('0.017 0.007 0.007 0.007', [np.median(2 * matched[q] / s[q].width) for q in PASSES],
                        'median of 2 kappa_match / m')
    yield from per_pass('0.017 0.014 0.048 0.110', [np.median(ratio[q][MATCHED]) for q in PASSES], 'median ratio, size-matched')
    for q in (3, 4):
        yield 'about 0.5', np.median(np.sqrt(2 * kappa[q] / s[q].width)), f'median of (2 kappa / m)^(1/2), {q} passes'
    multiple = {q: s[q].jackknife_multiple[s[q].separated] for q in PASSES}
    yield '10', sum((multiple[q] < .9 * kappa[q]).sum() for q in PASSES), 'jackknife correction below 0.9 kappa times the missing amount'
    yield '4,381', sum((kappa[q] > 2).sum() for q in PASSES), 'eigenvalues with kappa > 2'
    yield '4,381', sum((ratio[q][JACKKNIFE][kappa[q] > 2] > 1).sum() for q in PASSES), '   the jackknife increases the error'


def accuracy():
    z, unit_roundoff = read('precision.npz'), np.finfo(float).eps
    gap, difference = z['relative_gap'], z['difference']
    yield '14', len(set(zip(z['group'], z['name']))), 'number of matrices'
    singular = z['smallest_block'] < 1e-15
    yield '3', len(set(zip(z['group'][singular], z['name'][singular]))), '   with a block B_l that is singular to rounding error'
    yield 'at most 3e-11', difference[..., :2].max(), 'largest relative error of the ordinary and the unit values'
    matched = difference[..., 2]
    yield 'at most 8e-10', matched[gap >= 1e-6].max(), 'size-matched value, relative gap at least 1e-6'
    yield 'at most 7', (matched * gap)[gap < 1e-6].max() / unit_roundoff, '   smaller gaps: largest error times gap / machine precision'
    worst = np.unravel_index(matched.argmax(), matched.shape)
    yield '8e-7', matched[worst], '   largest error'
    yield '7e-10', gap[worst], '      relative gap there'
    yield '1e-6', z['missing'][worst], '      relative error of the ordinary value there'


def test_matrices():
    order = {panel: {name: len(z[name]) for name in z.files} for panel, z in ((p, np.load(DATA / f)) for p, f in PANELS.items())}
    yield '569', min(order['D'].values()), 'other matrices: smallest order'
    yield '1,225', max(order['D'].values()), '   largest'
    for panel, sizes in (('B', {'gisette': '1,000', 'mushrooms': '3,124', 'cpusmall': '3,192'}),
                         ('C', {'USPS': '2,291', 'pendigits': '2,494', 'sector': '1,412'})):
        for name, number in sizes.items():
            yield number, order[panel][f'{name}_Laplacian'], f'number of rows, {name}, panel {panel}'
    full = [n for panel in 'ABC' for name, n in order[panel].items()
            if name.rsplit('_Laplacian')[0] not in ('gisette', 'mushrooms', 'cpusmall', 'USPS', 'pendigits', 'sector')
            and name.endswith('_Laplacian')]
    yield '5,000', min(full), 'rows of the other samples, smallest'
    yield '5,000', max(full), '   largest'


def panels():
    group = main_run(1)['group']
    for q, numbers in ((1, ('0.634', '0.656', '0.45')), (4, ('7.3', '7.5', '8.3'))):
        for panel, number in zip('ABC', numbers):
            yield number, 100 * pooled(main_losses(q)[group == panel])[0][MATCHED], (
                f'panel {panel}: pooled size-matched loss in percent, {q} pass' + 'es' * (q > 1))
    unsorted = {(q, name): 100 * pooled(main_losses(q, False)[rows])[0] for q in PASSES for name, rows in groups()}
    for name, equation, text, numbers in (
            ('kernel matrices', UNIT, 'unit', '3.6 3.6 7.1 11.6'), ('other matrices', UNIT, 'unit', '3.1 3.5 4.1 5.2'),
            ('kernel matrices', MATCHED, 'size-matched', '1.1 5.3 7.9 11.0'),
            ('other matrices', MATCHED, 'size-matched', '0.80 10.1 10.6 11.9')):
        yield from per_pass(numbers, [unsorted[q, name][equation] for q in PASSES], f'without sorting: {text} loss, {name}')
    for (name, rows), numbers in zip(groups(), ('100 94 85 76', '97 86 76 69')):
        share = [100 * np.median(single(q).bias_share[single(q).used & rows[:, None]]) for q in PASSES]
        yield from per_pass(numbers, share, f'squared bias in percent of the squared error, {name}')


def conditions():
    s, x, fulfilled = single(1), spectral_quantities(48), one_pass_conditions()
    m = s.width
    worse = s.used & ((s.ratio[UNIT] >= 1) | (s.ratio[MATCHED] >= 1))
    yield '8', worse.any(1).sum(), 'one pass: matrices with a ratio of at least one'
    yield 'at least 976', x.r[worse].min(), '   smallest r there'
    yield '111', (~s.used).sum(), 'eigenvalues with an ordinary relative error below 1e-6'

    nominal, constant, bound, separation = [], [], [], []
    for k, i in np.argwhere(fulfilled):
        a, r = spectra()[k], int(x.r[k, i])
        theta, tail = a[i], a[r:]
        total = tail.sum()
        error = (theta - (tail ** 2).sum() / total) / (1 + m * theta / total)               # nominal error
        distance = np.abs(a[:r] - theta)
        distance = distance[distance > 0]
        nominal.append(error)
        constant.append(2 * error ** 2 / (m * (1 + error / theta) ** 2))
        bound.append((((tail - tail.mean()) ** 2).sum() + error ** 2) / m ** 2
                     + np.minimum(distance ** 2, error ** 4 / (m * distance) ** 2).sum())
        separation.append(theta - a[i + 1] >= error * np.sqrt(np.log(m) / m))
    nominal, constant, bound = map(np.array, (nominal, constant, bound))
    quotient = np.sqrt(s.ordinary[fulfilled]) / nominal
    yield '1.03', np.median(quotient), 'ordinary error divided by the nominal error: median'
    yield '0.95', np.quantile(quotient, .05), '   5 percent quantile'
    yield '1.26', np.quantile(quotient, .95), '   95 percent quantile'
    unit_better = s.ratio[UNIT][fulfilled] < s.ratio[MATCHED][fulfilled]
    larger, smaller = bound >= constant, bound < constant / 5
    yield '1,663', unit_better[larger].sum(), 'bound of the size-matched equation above the constant of the unit equation: unit better'
    yield '1,792', larger.sum(), '   number of cases'
    yield '76', (~unit_better)[smaller].sum(), 'bound below one fifth of the constant: size matching better'
    yield '78', smaller.sum(), '   number of cases'
    yield '516', np.sum(separation), 'eigenvalues that satisfy the separation condition with K = 1'

    names, worst, count, many = main_run(1)['name'], [], 0, 0
    found = set()
    for q in LATER:
        s = single(q)
        bad = s.used & ((s.ratio[UNIT] >= 1) | (s.ratio[MATCHED] >= 1))
        count += bad.sum()
        many += (spectral_quantities(s.width).r[bad] >= .8 * s.width).sum()
        found |= {(k, names[k]) for k in np.flatnonzero(bad.any(1))}
        for k, i in np.argwhere(bad):
            worst.append([s.ratio[UNIT][k, i], s.ratio[MATCHED][k, i], *(np.sqrt(s.ratio[[ORDINARY, UNIT, MATCHED], k, i])
                                                                       * s.relative[k, i])])
    worst = np.array(worst)
    yield '60', count, 'two to four passes: cases with a ratio of at least one'
    yield '7', len(found), '   number of matrices'
    yield '7', sum(name.startswith(('Enron_RBF', 'news20.binary_RBF', 'phishing_RBF')) for _, name in found), (
        '   Gaussian kernels on Enron, news20.binary and Phishing')
    yield '36', worst[:, 0].max(), '   largest ratio, unit'
    yield '3.3e-5', worst[worst[:, 0].argmax(), 3], '      relative error there'
    yield '53', worst[:, 1].max(), '   largest ratio, size-matched'
    yield '1.2e-5', worst[worst[:, 1].argmax(), 4], '      relative error there'
    yield 'at most 0.025', worst[:, 2].max(), '   largest relative error, ordinary'
    yield 'at most 0.026', worst[:, 3:].max(), '   largest relative error, unit and size-matched'
    yield '57', many, '   with r >= 0.8 m'


def known_spectra():
    for m, number in ((16, '0.049'), (32, '0.022'), (64, '0.010')):
        nominal = (1 - 4 / m) / 1.25                                    # m^2 copies of 4/m below one
        yield number, 2 / (m * (1 + nominal) ** 2), f'flat background: constant of the unit equation, m = {m}'


def close_pairs():
    x = pairs('power1', (0, .5, 1, 1.5, 2, 3, 4, 6, 8))
    ratio = {distance: 100 * r.ratios[3][0] for distance, r in x.items()}
    yield '1.0', ratio[8], 'larger eigenvalue, size-matched ratio in percent at the largest distance'
    yield '3.8', ratio[1.5], '   at distance 1.5'
    yield '1.5', max(ratio, key=ratio.get), '   distance with the largest ratio'
    for design, number, label in (('power1', '8.2e-4', 'A'), ('power2', '2.5e-7', 'B'), ('broad2', '1.0e-3', 'C')):
        yield number, pairs(design, (0,))[0].distance_unit, f'unit of distance s, design {label}'
    starts = [read(f'pairs_power1_x{d:g}.npz')['errors'].shape[0] for d in x] + [ties(m).starts for m in (16, 32, 64, 128, 256, 512, 1024)]
    yield 'at least 25,600', min(starts), 'smallest number of starts'
    growth = (1024 * ties(1024).ratios[3][0]) / (256 * ties(256).ratios[3][0])
    yield '35', 100 * (np.sqrt(growth) - 1), (
        'equal eigenvalues: growth of m times the size-matched ratio for each of the last two doublings, percent')


def brackets():
    s, z = single(4), read('brackets_q4.npz')
    target = s.theta[:, None]
    ordinary = ((z['ordinary'] - target) ** 2).mean(1)
    with np.errstate(all='ignore'):
        ratio = {c: ((z['matched'][:, :, k] - target) ** 2).mean(1) / ordinary for k, c in enumerate(z['bracket'])}
    rest = s.used & ~s.separated
    yield '1,646', s.separated.sum(), 'four passes: separated eigenvalues'
    yield '0.0685', np.median(ratio[2.][s.separated]), '   median ratio, c = 2'
    yield '0.0209', np.median(ratio[3.][s.separated]), '   median ratio, c = 3'
    yield '1,277', rest.sum(), 'four passes: other eigenvalues'
    yield '0.0985', np.median(ratio[2.][rest]), '   median ratio, c = 2'
    yield '0.1128', np.median(ratio[3.][rest]), '   median ratio, c = 3'
    _, end, share, other = endpoint_summary(4)
    yield '30', 100 * end, 'four passes: starts of the separated eigenvalues with an end point, percent'
    yield '95', 100 * share, '   median share of the squared error, percent'
    yield '0.005', other, '   median ratio from the other starts'


SECTIONS = {
    'Introduction': introduction, 'Controlled spectra': controlled_spectra,
    'Kernel matrices and other test matrices': matrices, 'Correction or more products': correction_or_products,
    'Large kernel matrices': large_kernels, 'Comparison with three one-pass estimates': one_pass_estimates,
    'Close and separated eigenvalues': close_eigenvalues, 'Spread and jackknife': spread,
    'Implementation: accuracy': accuracy, 'Matrices': test_matrices, 'Results by panel': panels,
    'Single eigenvalues, conditions and gaps': conditions, 'Known spectra': known_spectra, 'Two close eigenvalues': close_pairs,
    'Other brackets for the size-matched equation': brackets}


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
