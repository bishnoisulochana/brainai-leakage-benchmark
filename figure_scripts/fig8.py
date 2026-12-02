import os
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, json
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score
from matplotlib.lines import Line2D
Z = Path(RESULTS) / 'runs'
INK, MUTED, GRID = '#2b2b2a', '#6b6a64', '#e3e2dc'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})
SCR = ['cnn', 'cnn_lstm', 'cnn_transformer', 'cnn_mamba']
PRE = [('resnet50', 'ResNet50', '#2a78d6'), ('efficientnet_b0', 'EfficientNet-B0', '#1baf7a'), ('convnext_tiny', 'ConvNeXt-T', '#eda100'),
       ('swin_t', 'Swin-T', '#8a5cd1'), ('mambavision_t', 'MambaVision-T', '#eb6834'), ('neurofuse', 'NeuroFuse', '#1f1f1f')]
DS = [('tumor', 'Brain tumor MRI'), ('tumor_figshare', 'Figshare tumor MRI'), ('stroke', 'Stroke CT'), ('oasis', 'OASIS-1')]
def ens(t, m):
    zs = [np.load(f, allow_pickle=True) for f in sorted((Z / t / m).glob('fold*/preds.npz'))]
    return zs[0]['test_y'].astype(int), np.mean([z['test_prob'] for z in zs], 0)
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9))
for j, (t, title) in enumerate(DS):
    a, b = axes[0, j], axes[1, j]
    for m in SCR + [p[0] for p in PRE]:
        y, p = ens(t, m); C = p.shape[1]; Y = np.eye(C)[y]
        fpr, tpr, _ = roc_curve(Y.ravel(), p.ravel())
        if m in SCR:
            a.plot(fpr, tpr, color='#b9b8b1', lw=0.8, zorder=1); continue
        col = dict((k, c) for k, _, c in PRE)[m]; lw = 1.8 if m == 'neurofuse' else 1.1
        a.plot(fpr, tpr, color=col, lw=lw, zorder=3 if m == 'neurofuse' else 2)
        conf, corr = p.max(1), (p.argmax(1) == y); xs, ys = [], []
        for lo in np.arange(0.3, 1.0, 0.1):
            mk = (conf > lo) & (conf <= lo + 0.1)
            if mk.sum() >= 20: xs.append(conf[mk].mean()); ys.append(corr[mk].mean())
        b.plot(xs, ys, color=col, lw=lw, marker='o', ms=2.6, zorder=3 if m == 'neurofuse' else 2)
    a.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=(0, (3, 2))); b.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=(0, (3, 2)))
    a.set_title(f'({"abcd"[j]}) {title}', fontsize=8.2, loc='left', color=INK, fontweight='bold')
    zoom = t in ('tumor', 'tumor_figshare')
    a.set_xlim(0, 0.2 if zoom else 1); a.set_ylim(0.8 if zoom else 0, 1.005)
    if zoom: a.text(0.97, 0.05, 'zoomed axes', transform=a.transAxes, ha='right', fontsize=6.5, color=MUTED)
    b.set_xlim(0.3, 1); b.set_ylim(0.3, 1.01)
    a.set_xlabel('False positive rate'); b.set_xlabel('Predicted confidence')
    for ax in (a, b):
        ax.spines[['top', 'right']].set_visible(False); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_box_aspect(1); ax.tick_params(labelsize=7)
    if j == 0: a.set_ylabel('ROC: true positive rate'); b.set_ylabel('Reliability: observed accuracy')
h = [Line2D([], [], color=c, lw=1.8 if k == 'neurofuse' else 1.2, label=l) for k, l, c in PRE] + [Line2D([], [], color='#b9b8b1', lw=1, label='Scratch models (4)')]
fig.legend(handles=h, loc='upper center', ncol=7, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6, h_pad=0.8)
fig.savefig('Fig8_roc_reliability.png', dpi=300); fig.savefig('Fig8_roc_reliability.pdf'); print('ok')
