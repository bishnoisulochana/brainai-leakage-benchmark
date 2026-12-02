import os
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
Z = os.path.join(RESULTS, 'manifests') + '/'
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
INK, MUTED = '#2b2b2a', '#6b6a64'
def from_audit(task, order, names):
    fc = json.load(open(Z + f'{task}_audit.json'))['final_counts']
    return {s: [fc.get(f'{s}/{c}', 0) for c in order] for s in ('dev', 'test')}, names
data = [
    ('Brain tumor MRI', *from_audit('tumor', ['glioma', 'meningioma', 'pituitary', 'notumor'],
                                    ['Glioma', 'Meningioma', 'Pituitary', 'No tumor'])),
    ("Alzheimer's MRI (Kaggle)", *from_audit('alzheimer', ['no_impairment', 'very_mild_impairment', 'mild_impairment', 'moderate_impairment'],
                                             ['No impairment', 'Very mild', 'Mild', 'Moderate'])),
    ('OASIS-1', {'dev': [4473, 966, 378], 'test': [1113, 252, 105]}, ['Non-demented', 'Very mild', 'Mild or moderate']),
    ('Stroke CT', *from_audit('stroke', ['normal', 'stroke'], ['Normal', 'Stroke'])),
    ('Figshare tumor MRI', {'dev': [1208, 562, 696], 'test': [218, 146, 234]}, ['Glioma', 'Meningioma', 'Pituitary']),
]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})
fig, axes = plt.subplots(len(data), 1, figsize=(7.2, 6.9), gridspec_kw=dict(hspace=0.75))
for ax, (title, d, names) in zip(axes, data):
    for row, (s, lab) in enumerate([('dev', 'Development'), ('test', 'Test')]):
        v = d[s]; n = sum(v); left = 0
        for i, x in enumerate(v):
            w = x / n
            ax.barh(1 - row, w - 0.004, left=left + 0.002, height=0.62, color=PAL[i], edgecolor='white', linewidth=0)
            if w >= 0.055:
                ax.text(left + w / 2, 1 - row, f'{100 * w:.0f}%', ha='center', va='center', fontsize=7.5,
                        color='white' if PAL[i] in ('#2a78d6', '#eb6834') else INK)
            left += w
        ax.text(-0.01, 1 - row, lab, ha='right', va='center', color=INK)
        ax.text(1.01, 1 - row, f'n = {n:,}', ha='left', va='center', color=MUTED, fontsize=7.5)
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, 1.5); ax.axis('off')
    ax.text(-0.215, 1.0, title, transform=ax.transAxes, ha='left', va='bottom', fontsize=9, fontweight='bold', color=INK)
    ax.legend(handles=[Patch(color=PAL[i], label=nm) for i, nm in enumerate(names)], loc='lower right',
              bbox_to_anchor=(1.0, 0.97), ncol=len(names), frameon=False, fontsize=7.5, handlelength=1, handleheight=0.8,
              columnspacing=1.2, borderaxespad=0.1)
fig.subplots_adjust(left=0.17, right=0.9, top=0.93, bottom=0.03)
fig.savefig('class_balance.png', dpi=300); fig.savefig('class_balance.pdf')
print('ok')
