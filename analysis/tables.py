"""The four tables of the paper as LaTeX code, from the result files.

    python -m analysis.tables FOLDER                writes tab_*.tex to the folder

The script reproduce.py also compares the tables with those of the paper.
"""
import sys
from pathlib import Path

import numpy as np

from analysis.estimates import (JACKKNIFE, MATCHED, ORDINARY, PASSES, UNIT, bracket_losses, cutoff_losses, is_kernel, main_losses,
                                main_run, matrix_sets, pooled, read, root_mean, single, third_losses)

CORRECTIONS = (JACKKNIFE, UNIT, MATCHED)
SPACE = r'\addlinespace[2pt]'
LARGE = (('ijcnn1_2', 'ijcnn1'), ('ijcnn1_8', 'ijcnn1'), ('cod-rna_8', 'cod-rna'), ('shuttle_2', 'Shuttle'))


# Numbers as they are printed ----------------------------------------------------------------------------------------------------

def power_of_ten(x):
    mantissa, exponent = f'{x:.1e}'.split('e')
    return f'${mantissa}\\cdot10^{{{int(exponent)}}}$'


def plain(x):
    """Three digits and no leading zero"""
    if x >= 1:
        return f'{x:.0f}' if x >= 100 else f'{x:.1f}' if x >= 10 else f'{x:.2f}'
    return (f'{x:.4f}' if x < .01 else f'{x:.3f}').lstrip('0')


def two_digits(x):
    if x < .01:
        return power_of_ten(x)
    return f'{x:.1f}' if x >= 1 else f'{x:.{1 - int(np.floor(np.log10(x)))}f}'.lstrip('0')


def percent(x):
    x = 100 * x
    return count(int(round(x))) if x >= 100 else f'{x:.1f}' if x >= 1 else f'{x:.2f}'.lstrip('0')


def seconds(x):
    return f'{x:.1f}' if x >= 1 else (f'{x:.2f}' if x >= .02 else f'{x:.3f}').lstrip('0')


def count(n):
    return f'{n:,}'.replace(',', '{,}')


def bold(cells, values):
    """The cell with the smallest value in bold type"""
    best = int(np.argmin(values))
    return [r'\textbf{' + cell + '}' if k == best else cell for k, cell in enumerate(cells)]


# Table layout -------------------------------------------------------------------------------------------------------------------

def row(*cells):
    return ' & '.join(map(str, cells)) + r'\\'


def tabular(columns, head, body):
    head = [' '.join(line.split()).replace(r' \\', r'\\') for line in head]
    return [rf'\begin{{tabular}}{{{columns}}}', r'\toprule', *head, r'\midrule', *body, r'\bottomrule', r'\end{tabular}']


def across(n, text, align='c', space=''):
    return rf'\multicolumn{{{n}}}{{{align}{space}}}{{{text}}}'


GAP = r'@{\hskip 1.4em}'


# Tables -------------------------------------------------------------------------------------------------------------------------

def main_table():
    head = [row('', '', across(4, 'kernel matrices', space=GAP), across(4, 'other matrices')),
            r'\cmidrule(r{1.4em}){3-6}\cmidrule{7-10}',
            row('', '', 'ordinary', across(3, r'loss, $\%$ of ordinary', space=GAP), 'ordinary',
                across(3, r'loss, $\%$ of ordinary')), r'\cmidrule(lr{1.4em}){4-6}\cmidrule(l){8-10}',
            row('$q$', '$m$', *('root loss', 'jackknife', 'unit', 'size-matched') * 2)]
    body = []
    for first, title in ((0, r'first and second group ($186$ and $28$ matrices)'), (2, r'third group ($30$ and $23$ matrices)')):
        body += [r'\midrule'] * (first > 0) + [row(across(10, title, 'l')), SPACE]
        for q in PASSES:
            cells = [q, single(q).width]
            for loss in matrix_sets(main_losses(q), third_losses(q))[first:first + 2]:
                ratio, _ = pooled(loss)
                cells += [plain(root_mean(loss)[ORDINARY]), *bold([percent(ratio[k]) for k in CORRECTIONS], ratio[1:])]
            body.append(row(*cells))
    return tabular(f'cc{GAP}cccc{GAP}cccc', head, body)


def large_losses(z, q, k=10):
    """Root of the mean ordinary loss, and loss ratios, for the k leading eigenvalues"""
    reference = z['reference'][:k]
    mean = (((-np.sort(-z[f'q{q}'][:, :, :k], -1) - reference) ** 2).sum(2) / (k * reference[-1] ** 2)).mean(0)
    return np.sqrt(mean[ORDINARY]), mean / mean[ORDINARY]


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
            root, ratio = large_losses(z, q)
            first = (label, count(int(z['n'])), f'{float(z["factor"]):g}') if q == 1 else ('', '', '')
            times = q * time['pass'], time[f'rest{q}'], time[f'equations{q}'], time[f'jackknife{q}']
            body.append(row(*first, q, *map(seconds, times), two_digits(root),
                            *bold([percent(ratio[k]) for k in CORRECTIONS], ratio[1:])))
    return tabular(f'lrrc{space}rrrr{space}crrr', head, body)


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


def choice_table():
    """Pooled losses for three cutoffs in both equations, and for three brackets [t_c, t_(1/c)] of the size-matched equation"""
    head = [row('', '', '', across(3, 'unit, $i_1$', space=GAP), across(3, 'size-matched, $i_1$', space=GAP),
                across(3, 'size-matched, $c$')),
            r'\cmidrule(r{1.4em}){4-6}\cmidrule(r{1.4em}){7-9}\cmidrule{10-12}',
            row('matrices', '$q$', '$m$', *('$i$', '$i{+}1$', '$i{+}2$') * 2, '$1.5$', '$2$', '$3$')]
    body = []
    for group, name in enumerate(('kernel', 'other')):
        for q in PASSES:
            cutoffs, brackets = (pooled(x(q)[group])[0] for x in (cutoff_losses, bracket_losses))
            cells = [name if q == 1 else '', q, single(q).width]
            for ratio in (cutoffs[1::2], cutoffs[2::2], brackets[1:]):
                cells += bold([percent(x) for x in ratio], ratio)
            body.append(row(*cells))
        body.append(SPACE)
    return tabular(f'lcc{GAP}rrr{GAP}rrr{GAP}rrr', head, body[:-1])


TABLES = {'main': main_table, 'large': large_table, 'published': published_table, 'choices': choice_table}


def write(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in TABLES.items():
        (folder / f'tab_{name}.tex').write_bytes(('\n'.join(table()) + '\n').encode('utf8'))


if __name__ == '__main__':
    write(Path(sys.argv[1]))
