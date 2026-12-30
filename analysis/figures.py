"""The five figures of the paper as PDF files, from the result files.

    python -m analysis.figures FOLDER               writes products.pdf, gaps.pdf, matrices.pdf, rates.pdf, pairs.pdf

The text is in Arial, or in the next font of the list below if Arial is not installed.
"""
import logging
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
logging.getLogger('fontTools').setLevel(logging.ERROR)                  # notes on the dates in the font files
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator  # noqa: E402

from analysis.estimates import (JACKKNIFE, MATCHED, ORDINARY, PASSES, SMALLEST_LOSS, UNIT, controlled, decay_groups,  # noqa: E402
                                median_spread, one_pass_conditions, pairs, product_losses, single, spectra, ties)

INK, MUTED = '#222222', '#6B6B6B'
ORANGE, BLUE, GREEN = '#D55E00', '#0072B2', '#009E73'                   # jackknife, unit equation, size-matched equation
PURPLES = ('#CDB5E3', '#9C6FC4', '#6A3A9C', '#33115C')                  # one to four passes
MARKER = {ORANGE: '^', BLUE: 'o', GREEN: 's', INK: 'D'}
SIZE = {ORANGE: 3.2, BLUE: 3.2, GREEN: 3.2, INK: 2.7}
THEORY = dict(lw=.8, ls='--', dashes=(3, 2))
STYLE = {
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'mathtext.fontset': 'cm',
    'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.frameon': False, 'axes.linewidth': .6, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
    'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.1, 'pdf.fonttype': 42, 'ps.fonttype': 42}


# Layout -------------------------------------------------------------------------------------------------------------------------

def ticks(axis, at, minor=False):
    axis.set_major_locator(FixedLocator(at))
    axis.set_major_formatter(FixedFormatter([f'{x:g}' for x in at]))
    if not minor:
        axis.set_minor_locator(NullLocator())


def scales(ax, title, xlabel, x='log', y='log'):
    ax.set_xscale(x)
    ax.set_yscale(y)
    ax.set_title(title, loc='left', pad=5)
    ax.set_xlabel(xlabel)


def entry(color, label, **options):
    """Legend entry for a line with the marker of its color"""
    return Line2D([], [], **{**dict(color=color, marker=MARKER[color], ms=SIZE[color], lw=1.1, label=label), **options})


def finish(fig, entries, space, column_space, handle_length):
    """One legend above all panels"""
    fig.tight_layout(pad=.3, w_pad=space, rect=(0, 0, 1, .92))
    fig.legend(handles=entries, loc='upper center', ncol=len(entries), columnspacing=column_space, handlelength=handle_length,
               bbox_to_anchor=(.5, 1.02))
    return fig


# Figures ------------------------------------------------------------------------------------------------------------------------

def products():
    """Median root mean loss against the number of products of A with a vector, by the decay of the spectrum"""
    number = (48, 96, 144, 192)
    more_columns, more_passes = [(1, m) for m in number], [(q, 48) for q in PASSES]
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 2.35), sharey=True)
    for ax, letter, (name, group) in zip(axes, 'abc', decay_groups().items()):
        loss = {setting: x[group] for setting, x in product_losses().items()}
        for k, color in enumerate((INK, BLUE, GREEN)):
            for settings, style in ((more_columns, dict(ls=(0, (3, 2)), mfc='white', lw=.8)),
                                    (more_passes, dict(ls='-', mfc=color, lw=1.1))):
                points = [(n, np.sqrt(np.median(loss[s][:, k]))) for n, s in zip(number, settings)
                          if (loss[s][:, ORDINARY] >= SMALLEST_LOSS).any()]
                ax.plot(*zip(*points), color=color, marker=MARKER[color], ms=SIZE[color], mew=.8, clip_on=False, **style)
        scales(ax, f'({letter}) {name} decay', 'matrix-vector products', x='linear')
        ticks(ax.xaxis, number)
        ax.set_xlim(38, 202)
        ax.yaxis.set_major_locator(FixedLocator([10. ** -k for k in (0, 2, 4, 6, 8)]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(3e-9, 3)
    axes[0].set_ylabel('root mean loss')
    entries = [entry(INK, 'ordinary Nyström'), entry(BLUE, 'unit equation'), entry(GREEN, 'size-matched equation'),
               Line2D([], [], color=MUTED, lw=1.1, label='more passes'),
               Line2D([], [], color=MUTED, lw=.8, ls=(0, (3, 2)), label='more columns')]
    return finish(fig, entries, 1.1, 1.3, 2.2)


def scaled_gaps(q):
    """m^(1/2) (theta_i - theta_(i+1)) / (ordinary root mean squared error) of the eigenvalues in the figure, and which they are"""
    s = single(q)
    group = one_pass_conditions() if q == 1 else s.used
    gap = np.array([a[:20] - a[1:21] for a in spectra()])
    return (np.sqrt(s.width) * gap / np.sqrt(s.ordinary))[group], group


def gaps():
    """Error ratio of single eigenvalues by the scaled gap: median, and the range from the 5 to the 95 percent quantile"""
    edges = np.array([0, .1, .3, 1, 3, 10, 30, np.inf])
    middle = np.r_[.055, np.sqrt(edges[1:-2] * edges[2:-1]), 55]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.1), sharey=True)
    for ax, q, title in zip(axes, (1, 2), ('(a) one pass, conditions of setting (O)', '(b) two passes, all eigenvalues')):
        x, group = scaled_gaps(q)
        interval = np.digitize(x, edges) - 1
        ax.axhline(1, color=MUTED, lw=.6)
        for equation, color in ((UNIT, BLUE), (MATCHED, GREEN)):
            ratio = single(q).ratio[equation][group]
            low, median, high = np.array([np.quantile(ratio[interval == j], (.05, .5, .95)) for j in range(len(middle))]).T
            ax.fill_between(middle, low, high, color=color, alpha=.16, lw=0)
            ax.plot(middle, median, color=color, marker=MARKER[color], ms=SIZE[color])
        scales(ax, title, 'scaled gap')
        ticks(ax.xaxis, (.1, 1, 10))
        ticks(ax.yaxis, (.001, .01, .1, 1))
        ax.set_xlim(.045, 67)
        ax.set_ylim(.00018, 2)
    axes[0].set_ylabel('error ratio')
    return finish(fig, [entry(BLUE, 'unit equation'), entry(GREEN, 'size-matched equation')], 1.6, 1.8, 2.)


def matrices():
    """Separated eigenvalues: error ratio of the unit equation, and size of the jackknife correction, against the spread"""
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.8, 2.1))
    for q in PASSES[::-1]:
        s = single(q)
        spread = median_spread(q)[s.separated]
        for ax, x, y in ((left, 2 * spread / s.width, s.ratio[UNIT]), (right, spread, s.jackknife_multiple)):
            ax.plot(x, y[s.separated], '.', color=PURPLES[q - 1], ms=2.2, mew=0, alpha=.7)
    left.plot((.03, 1.1), (.03, 1.1), color=INK, lw=.7)
    right.plot((1, 24), (1, 24), color=INK, lw=.7)
    right.axhline(2, color=MUTED, lw=.6, ls=':')
    scales(left, '(a) unit equation and spread', r'$2\kappa_i/m$')
    left.set_ylabel('error ratio')
    ticks(left.xaxis, (.05, .1, .2, .5, 1))
    ticks(left.yaxis, (.02, .05, .1, .2, .5, 1))
    left.set_xlim(.035, 1.1)
    left.set_ylim(.018, 1.1)
    scales(right, '(b) jackknife and spread', r'spread $\kappa_i$')
    right.set_ylabel('jackknife correction /\nmissing amount')
    ticks(right.xaxis, (1, 2, 5, 10, 20))
    ticks(right.yaxis, (1, 2, 5, 10, 20))
    right.set_xlim(.9, 24)
    right.set_ylim(.8, 40)
    entries = [Line2D([], [], color=PURPLES[q - 1], marker='o', ms=3, lw=0, label=f'{q} pass' + 'es' * (q > 1)) for q in PASSES]
    return finish(fig, entries, 1.6, 1.4, 1.2)


def rates():
    """Error ratio against the width for three known spectra, with bars of two standard errors, and the constants of the theorems"""
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 1.95))
    for ax, design, title in zip(axes, ('q1_a1.5', 'q2_a1.2', 'q2_broad'), (
            r'(a) $q=1$, $\theta_j=j^{-1.5}$', r'(b) $q=2$, $\theta_j=j^{-1.2}$', r'(c) $q=2$, broad background')):
        width, x = np.array(list(controlled(design))), list(controlled(design).values())
        ax.axhline(1, color=MUTED, lw=.6)
        for method, color in ((JACKKNIFE, ORANGE), (UNIT, BLUE), (MATCHED, GREEN)):
            ax.errorbar(width, [v.ratio[method] for v in x], [2 * v.standard_error[method] for v in x], color=color,
                        marker=MARKER[color], ms=SIZE[color], lw=1.1, elinewidth=.6, capsize=0, clip_on=False)
        ax.plot(width, [2 * v.spread / m for m, v in zip(width, x)], color=BLUE, **THEORY)
        ax.plot(width, [2 * v.matched_spread / m for m, v in zip(width, x)], color=GREEN, **THEORY)
        if design != 'q2_broad':
            ax.plot(width, [v.jackknife_bound for v in x], color=ORANGE, **THEORY)
        scales(ax, title, r'width $m$')
        ticks(ax.xaxis, (16, 32, 64, 128))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(14.5, 141)
    axes[0].set_ylabel('error ratio')
    entries = [entry(ORANGE, 'jackknife'), entry(BLUE, 'unit equation'), entry(GREEN, 'size-matched equation'),
               Line2D([], [], color=INK, label='theory', **THEORY)]
    return finish(fig, entries, 1.1, 1.6, 2.2)


def two_eigenvalues():
    """Two leading eigenvalues after one pass: error ratio by their distance, and m times the ratio if they are equal"""
    def line(ax, x, results, k, color, factor=1, **style):
        """The ratios number k (larger, smaller, mean for the unit equation, then for the size-matched one)"""
        ratio, error = factor * np.array([r.ratios[k] for r in results]).T
        ax.errorbar(x, ratio, 2 * error, color=color, marker=MARKER[color], ms=SIZE[color], elinewidth=.6, clip_on=False, **style)

    fig, axes = plt.subplots(1, 3, figsize=(5.8, 1.95))
    distances = pairs('power1', (0, .5, 1, 1.5, 2, 3, 4, 6, 8))
    for ax, k, title in ((axes[0], 0, '(a) larger eigenvalue'), (axes[1], 1, '(b) smaller eigenvalue')):
        ax.axhline(distances[0].prediction, color=BLUE, **THEORY)
        line(ax, list(distances), distances.values(), k, BLUE, lw=1.1)
        line(ax, list(distances), distances.values(), k + 3, GREEN, lw=1.1)
        scales(ax, title, r'distance / $s$', x='linear')
        ax.set_ylim(.0078, .1)
        ax.set_xlim(-.25, 8.2)
        ax.xaxis.set_major_locator(FixedLocator((0, 2, 4, 6, 8)))
        ticks(ax.yaxis, (.01, .02, .05, .1))
    axes[0].set_ylabel('error ratio')
    ax, width = axes[2], np.array((16, 32, 64, 128, 256, 512, 1024))
    hollow = dict(lw=1.1 - .3, mfc='white', mew=.8)
    for k, color, style in ((0, BLUE, dict(lw=1.1, mew=.8)), (3, GREEN, dict(lw=1.1, mew=.8)), (2, BLUE, hollow), (5, GREEN, hollow)):
        line(ax, width, [ties(int(m)) for m in width], k, color, factor=width, **style)
    scales(ax, '(c) equal eigenvalues', r'width $m$')
    ax.set_ylabel(r'$m\,\times$ error ratio')
    ticks(ax.xaxis, (16, 64, 256, 1024))
    ax.set_xlim(14, 1180)
    ax.set_ylim(.22, 6.5)
    ticks(ax.yaxis, (.25, .5, 1, 2, 5))
    entries = [entry(BLUE, 'unit', mew=.8), entry(GREEN, 'size-matched', mew=.8), entry(BLUE, 'unit, mean of the pair', **hollow),
               entry(GREEN, 'size-matched, mean of the pair', **hollow)]
    return finish(fig, entries, 1.1, 1.5, 2.)


FIGURES = {'products': products, 'gaps': gaps, 'matrices': matrices, 'rates': rates, 'pairs': two_eigenvalues}


def write(folder, names=tuple(FIGURES), kind='pdf', **options):
    """The files have no date, so that the same data give the same file"""
    folder.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        for name in names:
            fig = FIGURES[name]()
            fig.savefig(folder / f'{name}.{kind}', metadata={'CreationDate': None} if kind == 'pdf' else None, **options)
            plt.close(fig)


if __name__ == '__main__':
    write(Path(sys.argv[1]))
