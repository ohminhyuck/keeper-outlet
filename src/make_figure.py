"""Figure 1: passing to an open keeper vs the estimated outcome had the same scenes gone elsewhere
(cross-fitted AIPW, ATT). Labels above each pair: adjusted difference in percentage points with
95% match-bootstrap CI."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def pts(v, one_decimal=False):
    v *= 100
    return f'{v:+.1f}' if one_decimal or abs(v) < 1 else f'{v:+.0f}'


r = json.load(open('outputs/keeper_choice.json'))['all_scenes']
panels = [
    ('Lost the ball within ...', [('loss_5s', '5 s'), ('loss_10s_ev', '10 s'), ('loss_20s_ev', '20 s')]),
    ('Later in the same attack', [('escape_10s', 'Left own third\nwithin 10 s'), ('att_third', 'Reached the\nattacking third'),
                                  ('shot', 'Ended in\na shot')]),
]
BLUE, GREY, INK, INK2, GRID = '#257de0', '#b5b5b5', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, (title, items) in zip(axes, panels):
    x = np.arange(len(items)); w = 0.36
    k = [r[y]['treated_rate'] for y, _ in items]; c = [r[y]['counterfactual_rate'] for y, _ in items]
    ax.bar(x - w/2 - 0.01, k, w, color=BLUE, label='Passed to the keeper')
    ax.bar(x + w/2 + 0.01, c, w, color=GREY, label='Similar scenes passed elsewhere (adjusted)')
    for xi, (y, _) in zip(x, items):
        a = r[y]; top = max(a['treated_rate'], a['counterfactual_rate'])
        ax.text(xi, top + 0.025, f"{pts(a['att'], y == 'shot')} pts\n[{pts(a['ci95'][0], y == 'shot')}, {pts(a['ci95'][1], y == 'shot')}]",
                ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(x, [l for _, l in items]); ax.tick_params(axis='x', length=0); ax.tick_params(axis='y', length=0)
    ax.set_title(title, fontsize=10.5, color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ['top', 'right', 'left']: ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
axes[0].set_ylim(0, 0.85)
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig('figures/fig1_keeper_tradeoff.png', dpi=200, facecolor='white')
