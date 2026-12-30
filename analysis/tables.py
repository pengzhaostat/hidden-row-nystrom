"""The 16 tables of the paper as LaTeX code, from the result files.

    python -m analysis.tables FOLDER                writes tab_*.tex to the folder

The script reproduce.py also compares the tables with those of the paper.
"""
import sys
from pathlib import Path

import numpy as np

from analysis.estimates import (JACKKNIFE, MATCHED, ORDINARY, PASSES, RANKS, SMALLEST_LOSS, UNIT, controlled, is_kernel, losses,
                                main_losses, main_run, mean_losses, median_spread, one_pass_conditions, pairs, pooled, read,
                                root_mean, single, spectral_quantities, ties)

CORRECTIONS = (JACKKNIFE, UNIT, MATCHED)
KERNELS = r'$186$ kernel matrices'
OTHERS = r'$28$ other matrices'
SPACE = r'\addlinespace[2pt]'
LARGE = (('ijcnn1_2', 'ijcnn1'), ('ijcnn1_8', 'ijcnn1'), ('cod-rna_8', 'cod-rna'), ('shuttle_2', 'Shuttle'))


# Numbers as they are printed ----------------------------------------------------------------------------------------------------

def power_of_ten(x, digits):
    mantissa, exponent = f'{x:.{digits}e}'.split('e')
    return f'${mantissa}\\cdot10^{{{int(exponent)}}}$'


def plain(x):
    """Three digits and no leading zero"""
    if x >= 1:
        return f'{x:.0f}' if x >= 100 else f'{x:.1f}' if x >= 10 else f'{x:.2f}'
    if x < 1e-12:
        return r'$<10^{-12}$'
    if x < 1e-3:
        return power_of_ten(x, 1)
    return (f'{x:.4f}' if x < .01 else f'{x:.3f}').lstrip('0')


def three_digits(x):
    if x < 1e-12:
        return r'$<10^{-12}$'
    return f'{x:#.3g}'.rstrip('.').lstrip('0') if x >= 1e-3 else power_of_ten(x, 2)


def two_digits(x):
    if x < .01:
        return power_of_ten(x, 1)
    return f'{x:.1f}' if x >= 1 else f'{x:.{1 - int(np.floor(np.log10(x)))}f}'.lstrip('0')


def percent(x):
    x = 100 * x
    return f'{x:.0f}' if x >= 100 else f'{x:.1f}' if x >= 1 else f'{x:.2f}'


def percent_with_error(x, error):
    digits = max(0, min(3, int(np.ceil(-np.log10(100 * error)))))
    return f'{100 * x:.{digits}f} ({100 * error:.{digits}f})'


def short(x, one_decimal_above=10.):
    """Two decimals, no leading zero"""
    if x >= one_decimal_above:
        return f'{x:.0f}'
    text = f'{x:.2f}'
    return text[1:] if text.startswith('0.') else text


def seconds(x):
    return f'{x:.1f}' if x >= 1 else (f'{x:.2f}' if x >= .02 else f'{x:.3f}').lstrip('0')


def count(n):
    return f'{n:,}'.replace(',', '{,}')


def bold(cells, values):
    """The cell with the smallest value in bold type"""
    best = int(np.argmin(values))
    return [r'\textbf{' + (r'\boldmath' if '$' in cell else '') + cell + '}' if k == best else cell
            for k, cell in enumerate(cells)]


# Table layout -------------------------------------------------------------------------------------------------------------------

def row(*cells):
    return ' & '.join(map(str, cells)) + r'\\'


def tabular(columns, head, body):
    head = [' '.join(line.split()).replace(r' \\', r'\\') for line in head]
    return [rf'\begin{{tabular}}{{{columns}}}', r'\toprule', *head, r'\midrule', *body, r'\bottomrule', r'\end{tabular}']


def across(n, text, align='c', space=''):
    return rf'\multicolumn{{{n}}}{{{align}{space}}}{{{text}}}'


GAP = r'@{\hskip 1.4em}'


# Kernel matrices and other test matrices ----------------------------------------------------------------------------------------

def main_table():
    head = [row('', '', across(4, KERNELS, space=GAP), across(4, OTHERS)), r'\cmidrule(r{1.4em}){3-6}\cmidrule{7-10}',
            row('', '', 'ordinary', across(3, r'loss, $\%$ of ordinary', space=GAP), 'ordinary',
                across(3, r'loss, $\%$ of ordinary')), r'\cmidrule(lr{1.4em}){4-6}\cmidrule(l){8-10}',
            row('$q$', '$m$', *('root loss', 'jackknife', 'unit', 'size-matched') * 2)]
    body = []
    for q in PASSES:
        cells = [q, single(q).width]
        for group in (is_kernel(), ~is_kernel()):
            loss = mean_losses(q)[group]
            ratio = loss.sum((0, 1)) / loss[..., ORDINARY].sum()
            root = root_mean(loss)[ORDINARY]
            cells += [plain(root), *bold([percent(ratio[k]) for k in CORRECTIONS], ratio[1:])]
        body.append(row(*cells))
    return tabular(f'cc{GAP}cccc{GAP}cccc', head, body)


def median_table():
    triple = across(3, 'median', space=GAP), across(3, 'largest', space=GAP)
    head = [row('', across(6, 'kernel matrices', space=GAP), across(6, 'other matrices')),
            r'\cmidrule(r{1.4em}){2-7}\cmidrule{8-13}', row('', *triple, triple[0], across(3, 'largest')),
            row('$q$', *('J', 'U', 'S') * 4)]
    body = []
    for q in PASSES:
        cells = [q]
        for group in (is_kernel(), ~is_kernel()):
            loss = mean_losses(q)[group]
            loss = loss[loss[..., ORDINARY] >= SMALLEST_LOSS]
            ratio = loss[:, 1:] / loss[:, :1]
            for values in (np.median(ratio, 0), ratio.max(0)):
                cells += bold([f'{x:.1f}' if 9.95 <= x < 100 else short(x, 100) for x in values], values)
        body.append(row(*cells))
    return tabular(f'c{GAP}rrr{GAP}rrr{GAP}rrr{GAP}rrr', head, body)


def panel_table():
    head = [row('', '', 'ordinary', across(3, r'pooled loss, $\%$ of ordinary (standard error)', 'l'),
                across(4, 'cases with smaller loss than ordinary')),
            row('$q$', 'group', 'root loss', 'jackknife', 'unit', 'size-matched', 'cases', 'jackknife', 'unit', 'size-matched')]
    panel, name = main_run(1)['group'], main_run(1)['name']
    groups = [(f'kernels {p}', panel == p) for p in 'ABC'] + [('other', panel == 'D'),
                                                             ('other$^*$', (panel == 'D') & (name != 'graph resolvent'))]
    body = []
    for q in PASSES:
        for number, (label, group) in enumerate(groups):
            ratio, error = pooled(main_losses(q)[group])
            mean = mean_losses(q)[group]
            counted = mean[mean[..., ORDINARY] >= SMALLEST_LOSS]
            body.append(row('' if number else q, label, plain(root_mean(mean)[ORDINARY]),
                            *(percent_with_error(ratio[k], error[k]) for k in CORRECTIONS), len(counted),
                            *((counted[:, k] < counted[:, ORDINARY]).sum() for k in CORRECTIONS)))
        body.append(SPACE)
    return tabular(f'clr{GAP}lll{GAP}rrrr', head, body[:-1])


def bracket_table():
    space = r'@{\hskip 1.8em}'
    brackets = read('brackets_q1.npz')['bracket']
    head = [row('', '', across(5, KERNELS, space=space), across(5, OTHERS)), r'\cmidrule(r{1.8em}){3-7}\cmidrule{8-12}',
            row('$q$', '$m$', *(f'{c:g}' for c in brackets), *(f'{c:g}' for c in brackets))]
    body = []
    for q in PASSES:
        z = read(f'brackets_q{q}.npz')
        loss = losses(np.concatenate([z['ordinary'][:, :, None], z['matched']], 2), z['theta'])
        ratio = [pooled(loss[group])[0][1:] for group in (is_kernel(), ~is_kernel())]
        body.append(row(q, z['width'], *map(percent, np.concatenate(ratio))))
    return tabular(f'cc{space}ccccc{space}ccccc', head, body)


# Large kernel matrices ----------------------------------------------------------------------------------------------------------

def large_losses(z, q, r):
    """Root of the mean ordinary loss, loss ratios, and their standard errors, for the r leading eigenvalues"""
    reference = z['reference'][:r]
    loss = ((-np.sort(-z[f'q{q}'][:, :, :r], -1) - reference) ** 2).sum(2) / (r * reference[-1] ** 2)
    mean = loss.mean(0)
    ratio = mean / mean[ORDINARY]
    error = np.sqrt((loss - ratio * loss[:, :1]).var(0, ddof=1) / len(loss)) / mean[ORDINARY]
    return np.sqrt(mean[ORDINARY]), ratio, error


def large_table():
    space = r'@{\hskip 1.6em}'
    head = [row('', '', '', '', across(4, 'seconds', space=space), 'ordinary', across(3, r'loss, $\%$ of ordinary')),
            r'\cmidrule(r{1.6em}){5-8}\cmidrule{10-12}',
            row('data', '$n$', '$c$', '$q$', 'products', 'sketch', 'equations', 'jackknife', 'root loss', 'jackknife', 'unit',
                'size-matched')]
    body = []
    for case, label in LARGE:
        z = read(f'large_{case}.npz')
        time = dict(zip(z['time_names'], z['times']))
        for q in (1, 2):
            root, ratio, _ = large_losses(z, q, 10)
            first = (label, count(int(z['n'])), f'{float(z["factor"]):g}') if q == 1 else ('', '', '')
            times = q * time['pass'], time[f'rest{q}'], time[f'equations{q}'], time[f'jackknife{q}']
            body.append(row(*first, q, *map(seconds, times), two_digits(root),
                            *bold([percent(ratio[k]) for k in CORRECTIONS], ratio[1:])))
    return tabular(f'lrrc{space}rrrr{space}crrr', head, body)


def large_rank_table():
    space = r'@{\hskip 1.1em}'
    head = [row('', '', '', across(4, '$r=5$', space=space), across(4, '$r=20$')), r'\cmidrule(r{1.1em}){4-7}\cmidrule{8-11}',
            row('data', '$c$', '$q$', *('root loss', 'jackknife', 'unit', 'size-matched') * 2)]
    body = []
    for case, label in LARGE:
        z = read(f'large_{case}.npz')
        for q in (1, 2):
            cells = [label, f'{float(z["factor"]):g}', q] if q == 1 else ['', '', q]
            for r in (5, 20):
                root, ratio, error = large_losses(z, q, r)
                cells += [two_digits(root), *(percent_with_error(ratio[k], error[k]) for k in CORRECTIONS)]
            body.append(row(*cells))
    return tabular(f'lrc{space}clll{space}clll', head, body)


# Three published estimates, one pass ----------------------------------------------------------------------------------------------

def with_published():
    """matrices x starts x 7 x targets: the four estimates of the main comparison and the three published ones"""
    z, p = main_run(1), read('published_q1.npz')
    assert (z['name'] == p['name']).all() and list(p['methods']) == ['trace shift', 'noise reduction', 'spiked']
    return np.concatenate([z['estimates'], p['estimates']], 2)


def published_table():
    head = [row('', '', '', '', across(3, r'estimates from $\Omega^\top A\Omega$'), across(2, 'hidden-row equations')),
            r'\cmidrule(lr){5-7}\cmidrule(l){8-9}',
            row('group', 'matrices', 'ordinary', 'jackknife', 'trace shift', 'noise red.', 'spiked', 'unit', 'size-matched')]
    theta, separated, kernel = single(1).theta[:, 0], single(1).gap[:, 0] >= 10, is_kernel()
    square = ((with_published()[..., 0] / theta[:, None, None] - 1) ** 2).mean(1)[:, [0, 1, 4, 5, 6, 2, 3]]
    body = []
    for label, group in (('kernel matrices', kernel), (r'\quad separated', kernel & separated), ('other matrices', ~kernel),
                         (r'\quad separated', ~kernel & separated)):
        error = np.sqrt(square[group].mean(0))
        body.append(row(label, group.sum(), *bold([plain(x) for x in error], error)))
    return tabular('@{}lrrrrrrrr@{}', head, body)


def index_table():
    """How often a comparator has a smaller mean squared error than the unit and the size-matched equation"""
    blocks = (0, 1), (1, 5), (5, 10), (10, 20), (0, 20)
    error = ((with_published() - single(1).theta[:, None, None]) ** 2).mean(1)
    used = single(1).used
    head = ['Target index & $1$ & $2$--$5$ & $6$--$10$ & $11$--$20$ & all' + r'\\',
            row('Eligible targets', *(f'{used[:, a:b].sum():,}' for a, b in blocks))]
    body = []
    for k, label in ((ORDINARY, r'Ordinary Nystr\"om'), (JACKKNIFE, 'Jackknife'), (4, 'Trace shift'), (5, 'Noise reduction'),
                     (6, 'Spiked estimate')):
        wins = [used & (error[:, k] < error[:, equation]) for equation in (UNIT, MATCHED)]
        body.append(row(label, *(' / '.join(str(win[:, a:b].sum()) for win in wins) for a, b in blocks)))
    return tabular('@{}lrrrrr@{}', head, body)


# Known spectra --------------------------------------------------------------------------------------------------------------------

def design_table():
    head = [row('', '', across(3, '$m=16$'), across(3, '$m=32$'), 'ordinary'), r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
            row('$q$', 'spectrum', *('jackknife', 'unit', 'size-matched') * 2, r'rel.\ RMSE ($32$)')]
    body = []
    for design, label in (('q1_flat', 'flat'), ('q1_a1.5', '$j^{-1.5}$'), ('q1_a2.0', '$j^{-2}$'), ('q1_exp', 'exponential'),
                          ('q2_a0.6', '$j^{-0.6}$'), ('q2_a1.2', '$j^{-1.2}$'), ('q2_broad', 'broad'), ('q3_a0.6', '$j^{-0.6}$'),
                          ('q3_a1.2', '$j^{-1.2}$')):
        x = controlled(design)
        cells = [cell for m in (16, 32) for cell in bold([three_digits(v) for v in x[m].ratio[1:]], x[m].ratio[1:])]
        body.append(row(design[1], label, *cells, three_digits(x[32].relative)))
    return tabular('@{}clrrrrrrr@{}', head, body)


def synthetic_table():
    head = [row('', '', '', 'ordinary', across(3, 'mean squared error ratio'), '', '', ''),
            row('$q$', 'spectrum', '$m$', r'rel.\ RMSE', 'jackknife', 'unit', 'size-matched', r'$2\bar\kappa_1/m$',
                r'$2\bar\kappa_1^{\rm match}/m$', r'$\bar\kappa_1$')]
    body = []
    for design, label in (('q1_a1.5', '$j^{-1.5}$'), ('q1_a2.0', '$j^{-2}$'), ('q2_a0.6', '$j^{-0.6}$'), ('q2_a1.2', '$j^{-1.2}$'),
                          ('q3_a0.6', '$j^{-0.6}$'), ('q3_a1.2', '$j^{-1.2}$'), ('q2_broad', 'broad'), ('q1_flat', 'flat'),
                          ('q1_exp', '$e^{-0.3(j-1)}$')):
        widths = [m for m in controlled(design) if m in (16, 32, 64, 128) or (design, m) == ('q3_a1.2', 24)]
        for number, m in enumerate(widths):
            x = controlled(design)[m]
            matched = 2 * x.matched_spread / m
            first = ('', '') if number else (f'${design[1]}$', label)
            body.append(row(*first, m, plain(x.relative), *(plain(v) for v in x.ratio[1:]), plain(2 * x.spread / m),
                            plain(matched) if matched > 1e-12 else 0, f'{x.spread:.2f}'))
        body.append(SPACE)
    return tabular('clrrrrrrrr', head, body[:-1])


def onepass_table():
    def decimals(x, n):
        return f'{x:.{n}f}'.lstrip('0') if x < 1 else f'{x:.{n}f}'

    head = [row('background', '$m$', r'$\sig_1/\theta_1$', r'$m/d_{\rm eff}$', r'$v_{\rm tail}/(m\theta_1^2)$', 'ordinary',
                r'$m\,\Rk_\unit$', r'$2/(1+\sig_1/\theta_1)^2$', r'$m\,\Rk_\match$')]
    z, body = read('onepass.npz'), []
    for design, label in (('h0', '$0.7$'), ('h0.02', '$[0.68,0.72]$'), ('h0.05', '$[0.65,0.75]$'), ('h0.2', '$[0.5,0.9]$'),
                          ('a0.6', '$j^{-0.6}$'), ('a0.8', '$j^{-0.8}$')):
        for m in (32, 96):
            nominal, effective, tail = z[f'{design}_m{m}_population']
            square, cells = z[f'{design}_m{m}'] ** 2, []
            ordinary = square[:, 0].mean()
            for k in (1, 2):
                ratio = square[:, k].mean() / ordinary
                error = np.sqrt(((square[:, k] - ratio * square[:, 0]) ** 2).mean() / len(square)) / ordinary
                n = 1 if m * ratio >= 10 else 2
                cells.append('0' if m * ratio < 5e-3 else f'{decimals(m * ratio, n)} ({decimals(m * error, n)})')
            body.append(row(label if m == 32 else '', m, decimals(nominal, 2), decimals(effective, 3),
                            decimals(tail, 3) if tail > 1e-12 else 0, decimals(np.sqrt(ordinary), 2), cells[0],
                            decimals(2 / (1 + nominal) ** 2, 2), cells[1]))
        body.append(SPACE)
    return tabular('lcccccccc', head, body[:-1])


# Single eigenvalues ----------------------------------------------------------------------------------------------------------------

def conditions_table():
    s = single(1)
    x, all_conditions = spectral_quantities(s.width), one_pass_conditions()
    few, wide = x.r <= s.width / 2, x.effective >= 2
    head = [row(across(3, 'conditions'), '', '', 'ordinary', across(3, 'unit'), across(3, 'size-matched')),
            r'\cmidrule(r){1-3}\cmidrule(lr){7-9}\cmidrule(l){10-12}',
            row('$r$', r'$d_{\rm eff}/m$', r'$v_{\rm tail}/(m\theta_i^2)$', 'relative gap', 'cases', 'above $0.1$',
                *('median', 'largest', r'$\ge1$') * 2)]
    body = []
    for label, group in ((r'$\le m/2$ & $\ge2$ & $\le0.5$ & $\ge0.1$', all_conditions & (x.gap >= .1)),
                         (r'& & & $0.01$ to $0.1$', all_conditions & (x.gap < .1) & (x.gap >= .01)),
                         (r'& & & $<0.01$', all_conditions & (x.gap < .01)),
                         (r'$\le m/2$ & $\ge2$ & $>0.5$ & any', few & wide & (x.tail > .5)),
                         (r'$\le m/2$ & $<2$ & any & any', few & ~wide), (r'$>m/2$ & any & any & any', ~few)):
        group = group & s.used
        cells = []
        for equation in (UNIT, MATCHED):
            ratio = s.ratio[equation][group]
            cells += [short(np.median(ratio)), short(ratio.max()), (ratio >= 1).sum()]
        body.append(row(label, count(group.sum()), count((group & (s.relative > .1)).sum()), *cells))
    return tabular('ccccrrrrrrrr', head, body)


def gap_table():
    space = r'@{\hskip 1.6em}'
    head = [row('', '', across(5, 'relative gap $<0.01$', space=space), across(3, '$0.01$ to $0.1$', space=space),
                across(3, r'$\ge0.1$')), r'\cmidrule(r{1.6em}){3-7}\cmidrule(r{1.6em}){8-10}\cmidrule{11-13}',
            row('$q$', '$m$', 'cases', 'U', r'S & U$\ge1$ & S$\ge1$', 'cases', 'U', 'S', 'cases', 'U', 'S')]
    body = []
    for q in PASSES:
        s = single(q)
        gap, cells = spectral_quantities(s.width).gap, [q, s.width]
        for low, high in ((-1, .01), (.01, .1), (.1, 2)):
            group = s.used & (gap >= low) & (gap < high)
            ratios = s.ratio[UNIT][group], s.ratio[MATCHED][group]
            cells += [count(group.sum()), *(short(np.median(x)) for x in ratios)]
            if high == .01:
                cells += [(x >= 1).sum() for x in ratios]
        body.append(row(*cells))
    return tabular(f'cc{space}rrrrr{space}rrr{space}rrr', head, body)


def endpoint(q):
    """True if the fitted multiplier is an end of its bracket (matrices x starts x targets)"""
    multiplier = main_run(q)['multiplier']
    with np.errstate(invalid='ignore'):
        return (multiplier < .501) | (multiplier > 1.999)


def endpoint_summary(q):
    """For the separated eigenvalues: share of the starts with a row size outside [1/2, 2] and with an end point, median share of
    the squared error from the starts with an end point, and median error ratio of the other starts alone"""
    s, end = single(q), endpoint(q)
    square = (s.estimates[:, :, MATCHED] - s.theta[:, None]) ** 2
    with np.errstate(all='ignore'):
        size = (s.estimates[:, :, UNIT] - s.estimates[:, :, ORDINARY]) / (s.theta[:, None] - s.estimates[:, :, ORDINARY])
        share = (square * end).sum(1) / square.sum(1)
        rest = (square * ~end).mean(1) / s.ordinary

    def frequency(event):
        return np.moveaxis(event, 1, 2)[s.separated].mean()

    return frequency((size < .5) | (size > 2)), frequency(end), np.median(share[s.separated]), np.median(rest[s.separated])


def endpoint_table():
    def decimals(x):
        return f'{x:.3f}'.lstrip('0')

    head = [row('', '', '', '', across(2, r'starts in $\%$'), 'share of the error', '', across(2, 'median ratio')),
            r'\cmidrule(lr){5-6}\cmidrule(l){9-10}',
            row('$q$', '$m$', 'cases', r'$(2\kappa_i/m)^{1/2}$', 'size outside', 'at an end', r'at the ends, $\%$',
                r'$2\kappa_i^{\match}/m$', 'all starts', 'other starts')]
    body = []
    for q in PASSES:
        s = single(q)
        outside, end, share, rest = endpoint_summary(q)
        spread, matched = (np.median(median_spread(q, name)[s.separated]) for name in ('spread', 'matched_spread'))
        body.append(row(q, s.width, count(s.separated.sum()), f'{np.sqrt(2 * spread / s.width):.2f}'.lstrip('0'),
                        f'{100 * outside:.0f}', f'{100 * end:.0f}', f'{100 * share:.0f}', decimals(2 * matched / s.width),
                        decimals(np.median(s.ratio[MATCHED][s.separated])), decimals(rest)))
    return tabular('cccccccccc', head, body)


# Two leading eigenvalues ------------------------------------------------------------------------------------------------------------

SPACE_PAIRS = r'@{\hskip 1.8em}'
PAIR_HEAD = across(3, 'unit', space=SPACE_PAIRS), across(3, 'size-matched')


def pair_table():
    def in_percent(x):
        return f'{100 * x:.1f}' if x >= .0995 else f'{100 * x:.2f}'

    head = [row('', '', '', *PAIR_HEAD), row('design', r'$2\bar\kappa_1/m$', '$x$', *('larger', 'smaller', 'mean') * 2)]
    body = []
    for label, design, distances in (('A', 'power1', (0, .5, 1, 1.5, 2, 3, 4, 6, 8)), ('B', 'power2', (0, 1, 2, 4, 8)),
                                     ('C', 'broad2', (0, 1, 2, 4, 8))):
        for x, result in pairs(design, distances).items():
            first = ('', '') if x else (label, in_percent(result.prediction))
            body.append(row(*first, f'{x:g}', *(in_percent(ratio) for ratio, _ in result.ratios)))
        body.append(SPACE)
    return tabular(f'clr{SPACE_PAIRS}rrr{SPACE_PAIRS}rrr', head, body[:-1])


def tie_table():
    head = [row('', '', *PAIR_HEAD), row('$m$', 'starts', *('larger', 'smaller', 'mean') * 2)]
    body = [row(m, count(ties(m).starts), *(f'{m * ratio:.2f}' for ratio, _ in ties(m).ratios))
            for m in (16, 32, 64, 128, 256, 512, 1024)]
    return tabular(f'rr{SPACE_PAIRS}rrr{SPACE_PAIRS}rrr', head, body)


TABLES = {'main': main_table, 'medians': median_table, 'large': large_table, 'published': published_table, 'byrank': index_table,
          'designs': design_table, 'conditions': conditions_table, 'ends': endpoint_table, 'brackets': bracket_table,
          'panels': panel_table, 'largeranks': large_rank_table, 'gaps': gap_table, 'synthetic': synthetic_table,
          'pairs': pair_table, 'ties': tie_table, 'onepass': onepass_table}


def write(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in TABLES.items():
        (folder / f'tab_{name}.tex').write_bytes(('\n'.join(table()) + '\n').encode('utf8'))


if __name__ == '__main__':
    write(Path(sys.argv[1]))
