import os
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Patch
INK, MUTED = '#2b2b2a', '#6b6a64'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5})
m = pd.read_csv(RESULTS + '/tables/mcnemar_pairwise.csv')
M = [('cnn','CNN'),('cnn_lstm','CNN-LSTM'),('cnn_transformer','CNN-Transformer'),('cnn_mamba','CNN-Mamba'),('resnet50','ResNet50'),
     ('efficientnet_b0','EfficientNet-B0'),('convnext_tiny','ConvNeXt-T'),('swin_t','Swin-T'),('mambavision_t','MambaVision-T'),('neurofuse','NeuroFuse')]
keys=[k for k,_ in M]; names=[n for _,n in M]
DS=[('tumor','Brain tumor MRI'),('tumor_figshare','Figshare tumor MRI'),('stroke','Stroke CT'),('oasis','OASIS-1')]
ROW, COL, NS = '#2a78d6', '#eb6834', '#ecebe6'
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
for ax, (t, title) in zip(axes.flat, DS):
    s = m[m.task == t]; n = len(keys)
    for i in range(n):
        for j in range(n):
            if j >= i: continue
            r = s[((s.model_a == keys[i]) & (s.model_b == keys[j])) | ((s.model_a == keys[j]) & (s.model_b == keys[i]))].iloc[0]
            ri = r.a_right_b_wrong if r.model_a == keys[i] else r.a_wrong_b_right
            rj = r.a_wrong_b_right if r.model_a == keys[i] else r.a_right_b_wrong
            p = r.p_holm
            c = NS if p >= 0.05 else (ROW if ri > rj else COL)
            ax.add_patch(plt.Rectangle((j, i), 0.94, 0.94, color=c, lw=0))
            lab = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            if lab: ax.text(j + 0.47, i + 0.52, lab, ha='center', va='center', color='white', fontsize=7, fontweight='bold')
    ax.set_xlim(0, n - 1); ax.set_ylim(n, 1); ax.set_aspect('equal')
    ax.set_xticks(np.arange(n - 1) + 0.47); ax.set_xticklabels(names[:-1], rotation=60, ha='right', fontsize=6.8, color=INK)
    ax.set_yticks(np.arange(1, n) + 0.47); ax.set_yticklabels(names[1:], fontsize=6.8, color=INK)
    ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title(f'({"abcd"[DS.index((t, title))]}) {title}', loc='left', fontsize=8.2, fontweight='bold', color=INK)
fig.legend(handles=[Patch(color=ROW, label='Row model more accurate'), Patch(color=COL, label='Column model more accurate'),
                    Patch(color=NS, label='No significant difference (Holm p ≥ 0.05)')],
           loc='upper center', ncol=3, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, 'Exact McNemar test, Holm-corrected within each dataset.  * p < 0.05   ** p < 0.01   *** p < 0.001',
         ha='center', fontsize=6.8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 0.96), h_pad=1.0, w_pad=1.5)
fig.savefig('Fig9_mcnemar.png', dpi=300); fig.savefig('Fig9_mcnemar.pdf'); print('ok')
