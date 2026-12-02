import os
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.metrics import roc_curve
from matplotlib.lines import Line2D
Z = RESULTS + '/'
INK, MUTED, GRID = '#2b2b2a', '#6b6a64', '#e3e2dc'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})
SCR = [('cnn', 'CNN'), ('cnn_lstm', 'CNN-LSTM'), ('cnn_transformer', 'CNN-Transformer'), ('cnn_mamba', 'CNN-Mamba')]
PRE = [('resnet50', 'ResNet50', '#2a78d6'), ('efficientnet_b0', 'EfficientNet-B0', '#1baf7a'), ('convnext_tiny', 'ConvNeXt-T', '#eda100'),
       ('swin_t', 'Swin-T', '#8a5cd1'), ('mambavision_t', 'MambaVision-T', '#eb6834'), ('neurofuse', 'NeuroFuse', '#1f1f1f')]
GREY = '#b9b8b1'
P = pd.read_csv(Z + 'tables/external_cq500_slice_prob.csv'); P = P[P.label.isin(['ich', 'normal'])]
X = pd.read_csv(Z + 'tables/external_cq500.csv'); X = X[(X.subset == 'ich_vs_normal') & (X.aggregation == 'mean')].set_index('model')
S = pd.read_csv(Z + 'tables/test_metrics_subject_level.csv'); S = S[S.task == 'stroke'].set_index('model')
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1.15]))
for k, *_ in SCR:
    g = P.groupby('pid').agg(v=(k, 'mean'), l=('label', 'first')); f, t, _ = roc_curve(g.l == 'ich', g.v)
    a.plot(f, t, color=GREY, lw=0.8, zorder=1)
for k, n, c in PRE:
    g = P.groupby('pid').agg(v=(k, 'mean'), l=('label', 'first')); f, t, _ = roc_curve(g.l == 'ich', g.v)
    a.plot(f, t, color=c, lw=1.8 if k == 'neurofuse' else 1.1, zorder=3 if k == 'neurofuse' else 2)
a.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=(0, (3, 2)))
a.set_xlim(0, 1); a.set_ylim(0, 1.005); a.set_box_aspect(1)
a.set_xlabel('1 − specificity'); a.set_ylabel('Sensitivity')
a.set_title('(a) CQ500, scan level', loc='left', fontsize=8.2, fontweight='bold', color=INK)
a.text(0.98, 0.04, '459 scans (197 ICH)', transform=a.transAxes, ha='right', fontsize=6.8, color=MUTED)
# (b) slope chart
for k, n in SCR + [(k, n) for k, n, _ in PRE]:
    c = dict((kk, cc) for kk, _, cc in PRE).get(k, GREY)
    i, e = S.loc[k, 'roc_auc'], X.loc[k, 'auc']
    lw = 1.8 if k == 'neurofuse' else 1.1
    b.plot([0, 1], [i, e], color=c, lw=lw, marker='o', ms=3.5, zorder=3 if c != GREY else 1)
lab = sorted([(X.loc[k, 'auc'], n, dict((kk, cc) for kk, _, cc in PRE).get(k, '#8f8e87')) for k, n in SCR + [(k, n) for k, n, _ in PRE]])
ys = [v for v, _, _ in lab]
for j in range(1, len(ys)):                     # spread labels so they do not overlap
    ys[j] = max(ys[j], ys[j - 1] + 0.028)
for (v, n, c), y in zip(lab, ys):
    b.text(1.07, y, f'{n}  {v:.2f}', va='center', fontsize=6.8, color=INK if c != '#8f8e87' else MUTED)
    b.plot([1.065], [y], marker='s', ms=0, color=c)
    b.plot([1.005, 1.05], [v, y], color=GRID, lw=0.5)
b.plot([-0.15, 1.0], [0.5, 0.5], color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
b.spines['left'].set_bounds(0.35, 1.0); b.set_xticks([0, 1]); b.set_xticklabels(['Internal test\n(16 scans)', 'CQ500\n(459 scans)'], color=INK)
b.set_xlim(-0.15, 1.85); b.set_ylim(0.35, 1.0); b.set_ylabel('Scan-level AUC')
b.set_title('(b) Internal against external AUC', loc='left', fontsize=8.2, fontweight='bold', color=INK)
for ax in (a, b):
    ax.spines[['top', 'right']].set_visible(False); ax.grid(color=GRID, lw=0.5, axis='y' if ax is b else 'both'); ax.set_axisbelow(True)
b.spines['bottom'].set_visible(False); b.tick_params(axis='x', length=0)
h = [Line2D([], [], color=c, lw=1.8 if k == 'neurofuse' else 1.2, label=n) for k, n, c in PRE] + [Line2D([], [], color=GREY, lw=1, label='Scratch models (4)')]
fig.legend(handles=h, loc='upper center', ncol=7, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
fig.savefig('Fig10_cq500_external.png', dpi=300); fig.savefig('Fig10_cq500_external.pdf'); print('ok')
