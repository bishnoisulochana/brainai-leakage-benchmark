import os
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, json
from matplotlib.patches import Patch
Z = RESULTS + '/'
INK, MUTED, GRID = '#2b2b2a', '#6b6a64', '#e3e2dc'
BLUE, ORANGE = '#2a78d6', '#eb6834'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})
DS = [('tumor', 'Brain tumor MRI', {'glioma': 'Glioma', 'meningioma': 'Meningioma', 'notumor': 'No tumor', 'pituitary': 'Pituitary'}),
      ('tumor_figshare', 'Figshare tumor MRI', {'glioma': 'Glioma', 'meningioma': 'Meningioma', 'pituitary': 'Pituitary'}),
      ('stroke', 'Stroke CT', {'normal': 'Normal', 'stroke': 'Stroke'}),
      ('oasis', 'OASIS-1', {'non_demented': 'Non-\ndemented', 'very_mild': 'Very\nmild', 'mild_or_moderate': 'Mild or\nmoderate'})]
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True, gridspec_kw=dict(width_ratios=[4, 3, 2, 3]))
for ax, (t, title, names) in zip(axes, DS):
    d = pd.read_csv(Z + f'tables/gate_{t}_per_image.csv')
    cls = json.load(open(Z + f'manifests/{t}_audit.json'))['classes']
    order = [c for c in names if c in cls]
    for i, c in enumerate(order):
        k = cls.index(c); s = d[d.y == k]
        for off, mask, col in ((-0.18, s.pred == s.y, BLUE), (0.18, s.pred != s.y, ORANGE)):
            v = s.gate_attention_share[mask].values
            if len(v) < 3:
                if len(v): ax.plot([i + off] * len(v), v, 'o', ms=2.5, color=col)
                continue
            bp = ax.boxplot(v, positions=[i + off], widths=0.3, patch_artist=True, showfliers=False,
                            medianprops=dict(color='white', lw=1.2), whiskerprops=dict(color=col, lw=0.9),
                            capprops=dict(color=col, lw=0.9), boxprops=dict(facecolor=col, edgecolor=col))
            ax.text(i + off, 0.333 if off < 0 else 0.347, f'{len(v)}', ha='center', fontsize=5.6, color=col)
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([names[c].replace('-\n', '-').replace('\n', ' ') for c in order], fontsize=6.8, color=INK, rotation=30, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.6, len(order) - 0.4); ax.set_ylim(0.32, 0.62)
    ax.set_title(title, loc='left', fontsize=8.2, fontweight='bold', color=INK)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis='x', length=0)
axes[0].set_ylabel('Gate share to attention branch')
fig.legend(handles=[Patch(color=BLUE, label='Correctly classified'), Patch(color=ORANGE, label='Misclassified')],
           loc='upper center', ncol=2, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.0)
fig.savefig('Fig11_gate.png', dpi=300); fig.savefig('Fig11_gate.pdf'); print('ok')
