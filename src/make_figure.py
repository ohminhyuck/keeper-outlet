"""Figure 1: passing to an open keeper vs the estimated outcome had the same scenes gone elsewhere (AIPW, ATT).
Labels above each pair: adjusted difference in percentage points with 95% match-bootstrap CI."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

r = json.load(open('outputs/keeper_choice.json'))
bands = [('opp_within_5m', 'Opponent\nwithin 5 m'), ('opp_5_10m', 'Opponent\n5-10 m'), ('opp_over_10m', 'Opponent\n> 10 m'), ('all_pressure', 'All')]
BLUE, GREY, INK, INK2, GRID = '#257de0', '#b5b5b5', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, (y, title) in zip(axes, [('loss_5s', 'Lost the ball within 5 s'), ('escape_10s', 'Escaped the defensive third within 10 s')]):
    x = np.arange(len(bands)); w = 0.36
    k = [r[b][y]['treated_rate'] for b, _ in bands]; c = [r[b][y]['counterfactual_rate'] for b, _ in bands]
    ax.bar(x - w/2 - 0.01, k, w, color=BLUE, label='Passed to the keeper')
    ax.bar(x + w/2 + 0.01, c, w, color=GREY, label='Similar scenes passed elsewhere (adjusted)')
    for xi, (b, _) in zip(x, bands):
        a = r[b][y]; top = max(a['treated_rate'], a['counterfactual_rate'])
        ax.text(xi, top + 0.025, f"{a['att']*100:+.0f} pts\n[{a['ci95'][0]*100:+.0f}, {a['ci95'][1]*100:+.0f}]",
                ha='center', va='bottom', fontsize=8.5, color=INK)
        ax.text(xi, -0.03, f"n={r[b]['n_keeper_passes']}", ha='center', va='top', fontsize=8, color=INK2)
    ax.set_xticks(x, [l for _, l in bands]); ax.tick_params(axis='x', pad=16, length=0); ax.tick_params(axis='y', length=0)
    ax.set_title(title, fontsize=10.5, color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ['top', 'right', 'left']: ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
axes[0].set_ylim(0, 0.75)
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig('figures/fig1_keeper_tradeoff.png', dpi=200, facecolor='white')
