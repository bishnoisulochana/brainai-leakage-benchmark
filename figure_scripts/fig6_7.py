import os
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
Z = RESULTS + '/'
INK, MUTED, GRID = '#2b2b2a', '#6b6a64', '#d9d8d2'
BLUE, ORANGE = '#2a78d6', '#eb6834'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED})
# ---------- Figure 6 ----------
sets = [('alzheimer', "Kaggle Alzheimer's MRI"), ('tumor', 'Brain tumor MRI'), ('stroke', 'Stroke CT'),
        ('oasis', 'OASIS-1'), ('tumor_figshare', 'Figshare tumor MRI'), ('cq500', 'CQ500 vs Kaggle stroke')]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True)
bins = np.arange(0, 86, 2)
for ax, (t, title) in zip(axes.flat, sets):
    if t == 'cq500':
        x = pd.read_csv(Z + 'manifests/cq500_external.csv').nearest_kaggle_stroke_bits.values
    else:
        x = pd.read_csv(Z + f'tables/nearest_dev_distance_{t}.csv').hash_distance.values
    w = np.ones_like(x, dtype=float) / len(x) * 100
    ax.hist(x[x <= 10], bins=bins, weights=w[x <= 10], color=ORANGE, edgecolor='white', linewidth=0.4)
    ax.hist(x[x > 10], bins=bins, weights=w[x > 10], color=BLUE, edgecolor='white', linewidth=0.4)
    for thr in (5, 10, 20):
        ax.axvline(thr, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    n10 = (x <= 10).sum()
    ax.set_title(title, fontsize=8.5, color=INK, loc='left', fontweight='bold', pad=14)
    ax.text(0, 1.015, f'n = {len(x):,} · within 10 bits: {n10:,} ({100*n10/len(x):.1f}%)', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=7, color=MUTED)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlim(0, 86)
for ax in axes[:, 0]: ax.set_ylabel('Test images (%)')
fig.supxlabel('Hamming distance to the nearest development image (bits of 256); dashed lines at 5, 10 and 20 bits', fontsize=8, color=INK)
fig.tight_layout(h_pad=1.6, w_pad=0.8)
fig.savefig('Fig6_nearest_distance.png', dpi=300); fig.savefig('Fig6_nearest_distance.pdf')
# ---------- Figure 7 ----------
e = pd.read_csv(Z + 'tables/test_metrics_ensemble_bootstrap_ci.csv').set_index(['task', 'model'])
models = [('cnn', 'CNN (scratch)'), ('resnet50', 'ResNet50'), ('neurofuse', 'NeuroFuse')]
dsets = [('tumor', 'Brain tumor MRI'), ('alzheimer', "Kaggle Alzheimer's MRI"), ('stroke', 'Stroke CT')]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for ax, (t, title) in zip(axes, dsets):
    for i, (m, lab) in enumerate(models):
        y = len(models) - 1 - i
        a, b = e.loc[(t + '_naive', m)], e.loc[(t, m)]
        ax.plot([a.accuracy, b.accuracy], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle='round')
        for r, c, mk in ((a, ORANGE, 'o'), (b, BLUE, 'o')):
            ax.errorbar(r.accuracy, y, xerr=[[r.accuracy - r.accuracy_ci_low], [r.accuracy_ci_high - r.accuracy]],
                        fmt=mk, ms=6.5, color=c, ecolor=c, elinewidth=1, capsize=0, zorder=3,
                        markeredgecolor='white', markeredgewidth=0.8)
        d = 100 * (a.accuracy - b.accuracy)
        ax.text(1.05, y, f'{d:+.1f}'.replace('-', '\u2212'), transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=7.4, color=INK)
    ax.set_yticks(range(len(models))); ax.set_yticklabels([l for _, l in models][::-1], color=INK)
    ax.set_title(title, fontsize=8.5, color=INK, loc='left', fontweight='bold')
    ax.set_xlim(0.5, 1.0); ax.set_ylim(-0.6, 2.6); ax.set_xlabel('Test accuracy')
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
for ax in axes: ax.text(1.05, 2.45, 'Gap (pp)', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=6.8, color=MUTED)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=ORANGE, label='Naive split'),
                    Line2D([], [], marker='o', ls='', color=BLUE, label='Controlled split')],
           loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=7.8)
fig.tight_layout(rect=(0, 0, 0.99, 0.92), w_pad=4.6)
fig.savefig('Fig7_naive_vs_controlled.png', dpi=300); fig.savefig('Fig7_naive_vs_controlled.pdf')
print('ok')
