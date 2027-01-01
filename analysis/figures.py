"""The four figures of the paper as PDF files, from the result files.

    python -m analysis.figures FOLDER               writes typical.pdf, rates.pdf, products.pdf and gaps.pdf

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

from analysis.estimates import (MATCHED, ORDINARY, PASSES, SMALLEST_LOSS, UNIT, decay_groups, known_spectrum, limits,  # noqa: E402
                                main_run, one_pass_conditions, product_losses, single, spectra, typical_matrix)

INK, MUTED = '#222222', '#6B6B6B'
ORANGE, BLUE, GREEN = '#D55E00', '#0072B2', '#009E73'                   # jackknife, unit equation, size-matched equation
MARKER = {ORANGE: '^', BLUE: 'o', GREEN: 's', INK: 'D'}
SIZE = {ORANGE: 3.2, BLUE: 3.2, GREEN: 3.2, INK: 2.7}
THIN, LINE = 1.15, 1.3                                                  # line widths; one point or more on the journal page
STYLE = {
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'mathtext.fontset': 'cm',
    'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.frameon': False, 'axes.linewidth': THIN, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
    'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': THIN, 'ytick.major.width': THIN,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.minor.width': THIN, 'ytick.minor.width': THIN, 'lines.linewidth': LINE, 'lines.markeredgewidth': THIN,
    'pdf.fonttype': 42, 'ps.fonttype': 42}


# Layout -------------------------------------------------------------------------------------------------------------------------

def ticks(axis, at):
    axis.set_major_locator(FixedLocator(at))
    axis.set_major_formatter(FixedFormatter([f'{x:g}' for x in at]))
    axis.set_minor_locator(NullLocator())


def scales(ax, title, xlabel, x='log', y='log'):
    ax.set_xscale(x)
    ax.set_yscale(y)
    ax.set_title(title, loc='left', pad=5)
    ax.set_xlabel(xlabel)


def entry(color, label):
    """Legend entry for a line with the marker of its color"""
    return Line2D([], [], color=color, marker=MARKER[color], ms=SIZE[color], lw=LINE, label=label)


def finish(fig, entries, space, column_space, handle_length):
    """One legend above all panels"""
    fig.tight_layout(pad=.3, w_pad=space, rect=(0, 0, 1, .92))
    fig.legend(handles=entries, loc='upper center', ncol=len(entries), columnspacing=column_space, handlelength=handle_length,
               bbox_to_anchor=(.5, 1.02))
    return fig


# Figures ------------------------------------------------------------------------------------------------------------------------

def typical():
    """The 20 leading eigenvalues of one kernel matrix after one pass: means of the estimates, and the estimates divided by the true
    eigenvalues with their mean and the range from the 5 to the 95 percent quantile"""
    matrix, index = typical_matrix(), np.arange(1, 21)
    theta, estimates = main_run(1)['theta'][matrix, :20], main_run(1)['estimates'][matrix]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 1.9), gridspec_kw=dict(width_ratios=(1, 1.35)))
    axes[0].plot(index, theta, color=MUTED, lw=THIN)
    for method, color in ((ORDINARY, INK), (MATCHED, GREEN)):
        axes[0].plot(index, estimates[:, method].mean(0), color=color, marker=MARKER[color], ms=SIZE[color] - .5, lw=0, clip_on=False)
    scales(axes[0], '(a) mean estimates', 'index $i$', x='linear')
    axes[0].set_ylabel('eigenvalue')
    axes[1].axhline(1, color=MUTED, lw=THIN)
    for method, color in ((ORDINARY, INK), (UNIT, BLUE), (MATCHED, GREEN)):
        ratio = estimates[:, method] / theta
        axes[1].fill_between(index, *np.quantile(ratio, (.05, .95), axis=0), color=color, alpha=.15, lw=0)
        axes[1].plot(index, ratio.mean(0), color=color, marker=MARKER[color], ms=SIZE[color] - .3, clip_on=False)
    scales(axes[1], '(b) estimate divided by the true eigenvalue', 'index $i$', x='linear', y='linear')
    axes[1].set_ylabel('ratio')
    axes[1].set_ylim(0, 1.5)
    for ax in axes:
        ticks(ax.xaxis, (1, 5, 10, 15, 20))
        ax.set_xlim(.4, 20.4)
    entries = [Line2D([], [], color=MUTED, lw=THIN, label='true eigenvalue'), entry(INK, 'ordinary Nyström'),
               entry(BLUE, 'unit equation'), entry(GREEN, 'size-matched equation')]
    return finish(fig, entries, 1.6, 1.6, 2.2)


def rates():
    """Error ratio of the largest eigenvalue against the width for three known spectra, with bars of two standard errors.

    All dashed lines have the slope of 1/m. In (a) they are the limits divided by m, and in (b) and (c) their level has no meaning."""
    slope = dict(color=MUTED, lw=THIN, ls='--', dashes=(3, 2))
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 1.95))
    for ax, design, title, widths, guide, levels in zip(
            axes, ('q1_a1.5', 'q2_a1.2', 'ties'),
            (r'(a) $q=1$, $\theta_j=j^{-1.5}$', r'(b) $q=2$, $\theta_j=j^{-1.2}$', r'(c) $q=1$, three equal eigenvalues'),
            ((16, 32, 64, 128), (16, 32, 64, 128), (32, 64, 128, 256, 512)), ((16, 128), (24, 96), (64, 256)),
            (limits(1.5), (11,), (14,))):
        x = known_spectrum(design)
        ax.axhline(1, color=MUTED, lw=THIN)
        for method, color in (('jackknife', ORANGE), ('unit', BLUE), ('matched', GREEN)):
            if method in x[32]:
                ratio, error = np.array([x[m][method] for m in x]).T
                ax.errorbar(list(x), ratio, 2 * error, color=color, marker=MARKER[color], ms=SIZE[color], lw=LINE, elinewidth=THIN,
                            capsize=0, clip_on=False)
        for level in levels:
            ax.plot(guide, level / np.array(guide), zorder=3, **slope)
        scales(ax, title, r'width $m$')
        ticks(ax.xaxis, widths)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(.9 * widths[0], 1.12 * widths[-1])
    axes[0].set_ylabel('error ratio')
    entries = [entry(ORANGE, 'jackknife'), entry(BLUE, 'unit equation'), entry(GREEN, 'size-matched equation'),
               Line2D([], [], label=r'slope of $1/m$', **slope)]
    return finish(fig, entries, 1.1, 1.6, 2.2)


def products():
    """Median root mean loss against the number of products of A with a vector, by the decay of the spectrum"""
    number = (48, 96, 144, 192)
    more_columns, more_passes = [(1, m) for m in number], [(q, 48) for q in PASSES]
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 2.35), sharey=True)
    for ax, letter, (name, group) in zip(axes, 'abc', decay_groups().items()):
        loss = {setting: x[group] for setting, x in product_losses().items()}
        for k, color in enumerate((INK, BLUE, GREEN)):
            for settings, style in ((more_columns, dict(ls=(0, (3, 2)), mfc='white', lw=THIN)),
                                    (more_passes, dict(ls='-', mfc=color, lw=LINE))):
                points = [(n, np.sqrt(np.median(loss[s][:, k]))) for n, s in zip(number, settings)
                          if (loss[s][:, ORDINARY] >= SMALLEST_LOSS).any()]
                ax.plot(*zip(*points), color=color, marker=MARKER[color], ms=SIZE[color], mew=THIN, clip_on=False, **style)
        scales(ax, f'({letter}) {name} decay', 'matrix-vector products', x='linear')
        ticks(ax.xaxis, number)
        ax.set_xlim(38, 202)
        ax.yaxis.set_major_locator(FixedLocator([10. ** -k for k in (0, 2, 4, 6, 8)]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(3e-9, 3)
    axes[0].set_ylabel('root mean loss')
    entries = [entry(INK, 'ordinary Nyström'), entry(BLUE, 'unit equation'), entry(GREEN, 'size-matched equation'),
               Line2D([], [], color=MUTED, lw=LINE, label='more passes'),
               Line2D([], [], color=MUTED, lw=THIN, ls=(0, (3, 2)), label='more columns')]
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
    for ax, q, title in zip(axes, (1, 2), ('(a) one pass, conditions (C1)–(C3)', '(b) two passes, all eigenvalues')):
        x, group = scaled_gaps(q)
        interval = np.digitize(x, edges) - 1
        ax.axhline(1, color=MUTED, lw=THIN)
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


FIGURES = {'typical': typical, 'rates': rates, 'products': products, 'gaps': gaps}
CROPPED = {'typical': dict(bbox_inches='tight', pad_inches=.02)}        # the paper has this figure without the outer margin


def write(folder, names=tuple(FIGURES), kind='pdf', **options):
    """The files have no date, so that the same data give the same file"""
    folder.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        for name in names:
            fig = FIGURES[name]()
            fig.savefig(folder / f'{name}.{kind}', metadata={'CreationDate': None} if kind == 'pdf' else None,
                        **CROPPED.get(name, {}), **options)
            plt.close(fig)


if __name__ == '__main__':
    write(Path(sys.argv[1]))
