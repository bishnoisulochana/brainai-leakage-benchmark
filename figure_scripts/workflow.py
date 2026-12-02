import os
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family'] = 'DejaVu Sans'
INK, SUB, EDGE = '#1f2a37', '#4b5563', '#6b7a8c'
C = dict(data='#e8eef7', audit='#e6f2ec', test='#e8eef7', dev='#efeaf8', out='#f8f1e4', naive='#fdecea')
W_IN, H_IN = 7.2, 8.6
YMAX = 100 * H_IN / W_IN                              # equal units in x and y
fig = plt.figure(figsize=(W_IN, H_IN)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, YMAX); ax.axis('off')
LS, TS, BS = 2.75, 8.0, 7.0                           # line step (units), title and body font sizes
def hgt(n): return 3.4 + 3.1 + LS * n + 1.2
def box(x, ytop, w, title, lines, kind, dashed=False, ts=TS, n=None):
    h = hgt(n or len(lines)); y = ytop - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=C[kind], ec=EDGE,
                                lw=0.9, ls=(0, (4, 2)) if dashed else '-'))
    ax.text(x + w / 2, ytop - 2.4, title, ha='center', va='top', fontsize=ts, fontweight='bold', color=INK)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, ytop - 2.4 - 3.4 - LS * i, l, ha='center', va='top', fontsize=BS, color=SUB)
    return y
def arrow(x0, y0, x1, y1, dashed=False):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, color=EDGE, lw=0.9,
                                 ls=(0, (4, 2)) if dashed else '-', shrinkA=0, shrinkB=0))
def line(xs, ys, dashed=False):
    ax.plot(xs, ys, color=EDGE, lw=0.9, ls=(0, (4, 2)) if dashed else '-', solid_capstyle='butt')

# datasets
dw, gap = 18.2, 1.75; xs = [1 + i * (dw + gap) for i in range(5)]
ds = [('Brain tumor MRI', ['7,200 images', 'official test folder']),
      ("Alzheimer's MRI", ['Kaggle, 11,519 images', 'subject-overlap example']),
      ('Stroke CT', ['2,501 slices, 82 scans', 'no test folder']),
      ('OASIS-1', ['7,287 slices', '347 subjects']),
      ('Figshare tumor', ['3,064 slices', '233 patients'])]
ytop = YMAX - 1.5
yd = min(box(x, ytop, dw, t, l, 'data') for x, (t, l) in zip(xs, ds))
mx, mw, nx, nw = 1, 70, 74, 25; cx = mx + mw / 2; ncx = nx + nw / 2
yb = yd - 3.5
for x in xs: line([x + dw / 2] * 2, [yd, yb])
line([xs[0] + dw / 2, max(xs[4] + dw / 2, ncx)], [yb, yb])
y = yb - 4.0; arrow(cx, yb, cx, y)
# naive branch
arrow(ncx, yb, ncx, y, dashed=True)
yn = box(nx, y, nw, 'Naive comparison', ["tumor, Kaggle Alzheimer's", 'and stroke images', 'pooled; no audit,', 'no grouping', 'random 80/20 split', 'by image', 'CNN, ResNet50,', 'NeuroFuse; 1 fold'], 'naive', dashed=True)
# audit and leakage control
y = box(mx, y, mw, 'Data audit', ['MD5 and 256-bit difference hash (16 × 16) of every image',
                                  'unreadable files, label conflicts and exact duplicates removed'], 'audit')
arrow(cx, y, cx, y - 3.5); y = box(mx, y - 3.5, mw, 'Leakage control and grouping',
                                   ['test copy kept; development copies of test images removed',
                                    'groups: identical hash, scan series or patient ID'], 'audit')
# test sets
bw = 34; lx, rx = mx + bw / 2, mx + mw - bw / 2
yj = y - 3.0; line([cx, cx], [y, yj]); line([lx, rx], [yj, yj]); arrow(lx, yj, lx, yj - 3.0); arrow(rx, yj, rx, yj - 3.0)
y1 = box(mx, yj - 3.0, bw, 'Official test folder', ['tumor: 1,584 images', "Kaggle Alzheimer's: 1,279 images"], 'test', n=3)
y2 = box(mx + mw - bw, yj - 3.0, bw, 'Grouped 20% hold-out', ['stroke: 510 slices, 16 scans', 'OASIS-1: 1,470 slices', 'Figshare: by patient'], 'test')
y = min(y1, y2)
yj = y - 3.0
for x_, yy in ((lx, y1), (rx, y2)): line([x_, x_], [yy, yj])
line([lx, rx], [yj, yj]); arrow(cx, yj, cx, yj - 3.0)
# development and models
y1 = box(mx, yj - 3.0, bw, 'Development pool', ['five-fold stratified group partition', '3 folds: main models and ablations', "1 fold: Kaggle Alzheimer's, naive split", 'early stopping: validation macro-F1'], 'dev', n=5)
y2 = box(mx + mw - bw, yj - 3.0, bw, 'Models', ['scratch: CNN, CNN-LSTM,', 'CNN-Transformer, CNN-Mamba', 'pretrained: ResNet50, EfficientNet-B0,', 'ConvNeXt-T, Swin-T, MambaVision-T', 'hybrid: NeuroFuse and its ablations'], 'dev')
y = min(y1, y2)
yj = y - 3.0
for x_, yy in ((lx, y1), (rx, y2)): line([x_, x_], [yy, yj])
line([lx, rx], [yj, yj]); arrow(cx, yj, cx, yj - 3.0)
# outputs
yo = yj - 3.0
y1 = box(mx, yo, bw, 'Held-out test predictions', ['mean class probability', 'of the fold models'], 'out', n=3)
y2 = box(mx + mw - bw, yo, bw, 'Evaluation', ['95% bootstrap CI; McNemar with Holm', 'calibration; clean subset; patient level', 'Grad-CAM; gate; FLOPs and latency'], 'out')
ax.plot([lx, lx], [yo, yo], alpha=0)
mid = yo - hgt(3) / 2
arrow(mx + bw, mid, mx + mw - bw, mid)
# naive branch into evaluation
ye = yo - hgt(3) / 2
line([ncx, ncx], [yn, ye], dashed=True); arrow(ncx, ye, mx + mw, ye, dashed=True)
ye2 = min(y1, y2) - 4.0
arrow(cx, min(y1, y2), cx, ye2)
C['ext'] = '#fdf3dc'
y3 = box(mx, ye2, mw, 'External test on CQ500 (stroke models only)', ['491 non-contrast head CT scans read by three radiologists; 459 haemorrhage or normal scans used', 'three fold models applied without retraining; scan-level AUC, sensitivity and specificity'], 'ext')
bottom = y3 - 1.5
ax.set_ylim(bottom, YMAX); fig.set_size_inches(W_IN, W_IN * (YMAX - bottom) / 100)
fig.savefig('Fig2_workflow.png', dpi=300); fig.savefig('Fig2_workflow.pdf')
print('ok', bottom)
