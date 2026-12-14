"""Static PNG charts (matplotlib, Agg). Palette: reference categorical order, fixed per entity."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
TEXT, MUTED, GRID = '#191919', '#666666', '#e5e5e5'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': GRID, 'axes.labelcolor': TEXT,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlesize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def group_panels(table, path, title=''):
    """One small panel per grouping: MRR with bootstrap CI, molecule count as label."""
    groups = list(dict.fromkeys(table.group))
    cols = 3
    rows = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), squeeze=False)
    for ax, group in zip(axes.flat, groups):
        part = table[table.group == group]
        y = np.arange(len(part))
        err = np.vstack([part.mrr - part.mrr_ci_low, part.mrr_ci_high - part.mrr]).clip(0)
        ax.barh(y, part.mrr, height=.6, color=SERIES[0], xerr=err,
                error_kw={'ecolor': MUTED, 'elinewidth': .8, 'capsize': 0})
        ax.set_yticks(y, [f'{v} (n={n})' for v, n in zip(part.value, part.molecules)])
        ax.set_xlim(0, 1.05)
        ax.invert_yaxis()
        ax.grid(axis='x', color=GRID, linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_title(group, loc='left', color=TEXT)
        ax.set_xlabel('MRR@25 (95% bootstrap CI)')
    for ax in list(axes.flat)[len(groups):]:
        ax.axis('off')
    fig.suptitle(title, x=.01, ha='left', color=TEXT, fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def rank_histogram(frame, path, title=''):
    labels = ['1', '2-5', '6-10', '11-25', 'not found']
    r = frame['rank']
    counts = [(r == 1).sum(), ((r >= 2) & (r <= 5)).sum(), ((r >= 6) & (r <= 10)).sum(),
              ((r >= 11) & (r <= 25)).sum(), (r == 0).sum()]
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.bar(labels, counts, width=.6, color=SERIES[0])
    for i, c in enumerate(counts):
        ax.text(i, c, str(int(c)), ha='center', va='bottom', color=TEXT)
    ax.set_ylabel('molecules')
    ax.set_xlabel('rank of true structure')
    ax.grid(axis='y', color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', color=TEXT)
    _save(fig, path)


def compare_methods(summary, path, metric='mrr', title=''):
    """Horizontal bars of one metric per run, with CI where available."""
    summary = summary.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, .35 * len(summary) + 1))
    y = np.arange(len(summary))
    xerr = None
    if metric == 'mrr' and {'mrr_ci_low', 'mrr_ci_high'} <= set(summary):
        xerr = np.vstack([summary.mrr - summary.mrr_ci_low, summary.mrr_ci_high - summary.mrr]).clip(0)
    ax.barh(y, summary[metric], height=.6, color=SERIES[0], xerr=xerr,
            error_kw={'ecolor': MUTED, 'elinewidth': .8, 'capsize': 0})
    for i, v in enumerate(summary[metric]):
        ax.text(v + .01, i, f'{v:.3f}', va='center', color=TEXT)
    ax.set_yticks(y, summary.label)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1.0, float(summary[metric].max()) + .1))
    ax.set_xlabel(metric)
    ax.grid(axis='x', color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', color=TEXT)
    _save(fig, path)


def compare_groups(long, group, path, title=''):
    """Grouped bars: MRR per group value, one fixed colour per run (legend + order kept)."""
    part = long[long.group == group]
    runs = list(dict.fromkeys(part.label))[:len(SERIES)]
    values = list(dict.fromkeys(part.value))
    width = .8 / max(len(runs), 1)
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(values) * max(1, len(runs) / 2)), 3))
    for i, run in enumerate(runs):
        sub = part[part.label == run].set_index('value').reindex(values)
        ax.bar(np.arange(len(values)) + (i - (len(runs) - 1) / 2) * width, sub.mrr.fillna(0),
               width=width * .9, color=SERIES[i], label=run)
    ax.set_xticks(np.arange(len(values)), values)
    ax.set_ylabel('MRR@25')
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
    ax.set_title(title or group, loc='left', color=TEXT)
    _save(fig, path)


def ablation_delta(table, path, metric='mrr', title=''):
    """Difference from the base run per variant (zero line), on the selection split."""
    base = float(table.loc[table.variant == 'base', metric].iloc[0])
    part = table[table.variant != 'base'].reset_index(drop=True)
    delta = part[metric] - base
    fig, ax = plt.subplots(figsize=(7, .32 * len(part) + 1))
    y = np.arange(len(part))
    ax.barh(y, delta, height=.6, color=[SERIES[0] if d >= 0 else SERIES[1] for d in delta])
    for i, d in enumerate(delta):
        ax.text(d, i, f' {d:+.4f}' if d >= 0 else f'{d:+.4f} ', va='center',
                ha='left' if d >= 0 else 'right', color=TEXT)
    ax.axvline(0, color=MUTED, linewidth=.8)
    ax.set_yticks(y, part.variant)
    ax.invert_yaxis()
    lim = max(float(abs(delta).max()) * 1.6, 1e-3)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f'{metric} minus base ({base:.4f}); blue = better, orange = worse')
    ax.grid(axis='x', color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', color=TEXT)
    _save(fig, path)
