"""Draws the README figures from out/learning/*.csv. usage: python plot.py"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT, DOCS = ROOT / 'out' / 'learning', ROOT / 'docs'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.edgecolor': GRID, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True})


def series(rows, key, x):
    """{name: {x: [success of every seed]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[r[key]][float(r[x])].append(100 * int(r['ok']) / int(r['n']))
    return out


def draw(ax, data, names, scale=1.0):
    for name, color, marker in names:
        xs = np.array(sorted(data[name])) * scale
        ys = [data[name][x] for x in sorted(data[name])]
        ax.plot(xs, [np.mean(y) for y in ys], color=color, marker=marker, ms=7, lw=2, label=name,
                markeredgecolor='white', markeredgewidth=1)
        for x, y in zip(xs, ys):                          # every training run
            if len(y) > 1:
                ax.scatter([x] * len(y), y, s=12, color=color, alpha=0.6, linewidths=0, zorder=3)
    ax.set_ylim(0, 103)
    ax.set_ylabel('landings inside all limits [%]')
    ax.legend(frameon=False, loc='lower left')


def summary():
    data = series(csv.DictReader((OUT / 'summary.csv').open()), 'controller', 'level')
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    draw(ax, data, [('BC+PPO', BLUE, 'o'), ('PPO scratch', ORANGE, 's'), ('BC', AQUA, '^'),
                    ('SCvx+PD 20%', YELLOW, 'D'), ('SCvx replanning+PD 20%', MAGENTA, 'v')])
    ax.set_xticks([0, 1, 2, 3], ['none', '1x', '2x', '3x'])
    ax.set_xlabel('size of the engine errors (PPO trained up to 2x)')
    fig.savefig(DOCS / 'learning_robustness.png', dpi=180, bbox_inches='tight')


def margin():
    rows = [r for r in csv.DictReader((OUT / 'margin_sweep.csv').open())]
    label = {'teacher': 'teacher (SCvx + PD)', 'round0': 'network, cloning only', 'round4': 'network, after DAgger'}
    for r in rows:
        r['who'] = label[r['who']]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    for ax, level, title in zip(axes, (0.0, 1.0), ('perfect engine', 'engine errors 1x')):
        data = series([r for r in rows if float(r['level']) == level], 'who', 'margin')
        draw(ax, data, [(label['teacher'], YELLOW, 'D'), (label['round4'], BLUE, 'o'), (label['round0'], AQUA, '^')], 100)
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xlabel('thrust the teacher keeps in reserve [%]')
    axes[0].get_legend().remove()
    axes[1].set_ylabel('')
    axes[1].legend(frameon=False, loc='lower right')
    fig.savefig(DOCS / 'learning_margin.png', dpi=180, bbox_inches='tight')


def training():
    """Every training run is one line: DAgger rounds, then the PPO reward and landings."""
    number = r"(-?[\d.]+)"
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5))
    for s in range(3):
        rounds = re.findall(r"'success': " + number, (OUT / 'logs' / f'bc-{s}.log').read_text())
        axes[0].plot(range(len(rounds)), [float(v) for v in rounds], color=AQUA, lw=2, marker='^', ms=7,
                     markeredgecolor='white', markeredgewidth=1)
        for name, color, label in (('scratch', ORANGE, 'PPO from scratch'), ('ppo', BLUE, 'PPO after cloning')):
            rows = re.findall(rf"^it (\d+) train {number}% reward {number}", (OUT / 'logs' / f'{name}-{s}.log').read_text(), re.M)
            it, landed, reward = np.array(rows, float).T
            axes[1].plot(it, reward, color=color, lw=1.8, label=label if s == 0 else None)
            axes[2].plot(it, landed, color=color, lw=1.8)
    axes[1].axhline(0, color=MUTED, lw=0.8)
    for ax, title, xlabel in zip(axes, ('a) cloning, then DAgger: landings [%]', 'b) PPO: mean reward per flight', 'c) PPO: landings in training [%]'),
                                 ('DAgger round (0 = cloning only)', 'PPO update (1024 flights each)', 'PPO update (1024 flights each)')):
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xlabel(xlabel)
    axes[0].set_xticks(range(5))
    axes[0].set_ylim(0, 103)
    axes[2].set_ylim(0, 103)
    axes[1].legend(frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(DOCS / 'learning_training.png', dpi=180, bbox_inches='tight')


if __name__ == '__main__':
    summary()
    training()
    if (OUT / 'margin_sweep.csv').exists():
        margin()
