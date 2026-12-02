"""Scan-level AUC on CQ500 under the alternative analyses of Table S5.

Reads results/tables/external_cq500_slice_prob.csv (slice probabilities written by
brainai_rerun.py) and results/manifests/cq500_external.csv, and writes
results/tables/cq500_sensitivity.csv.
"""
import os
import pandas as pd
from sklearn.metrics import roc_auc_score

RESULTS = os.environ.get('RESULTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
MODELS = ['cnn', 'cnn_lstm', 'cnn_transformer', 'cnn_mamba', 'resnet50', 'efficientnet_b0',
          'convnext_tiny', 'swin_t', 'mambavision_t', 'neurofuse']
JPEG_LOSSLESS = '1.2.840.10008.1.2.4.70'

p = pd.read_csv(os.path.join(RESULTS, 'tables', 'external_cq500_slice_prob.csv'))
m = pd.read_csv(os.path.join(RESULTS, 'manifests', 'cq500_external.csv'))
p = p.merge(m[['path', 'thickness', 'transfer_syntax']], on='path')

first = {'label': 'first', 'thickness': 'first', 'transfer_syntax': 'first'}
mean_ = p.groupby('pid').agg({**{k: 'mean' for k in MODELS}, **first})
max_ = p.groupby('pid')[MODELS].max()


def auc(df, model, scores):
    return roc_auc_score((df.label == 'ich').astype(int), scores.loc[df.index, model])


base = mean_[mean_.label.isin(['ich', 'normal'])]
rows = []
for k in MODELS:
    rows.append({
        'model': k,
        'main_mean_459': auc(base, k, mean_),
        'max_slice_459': auc(base, k, max_),
        'ich_vs_all_other_472': auc(mean_, k, mean_),
        'thickness_5mm_378': auc(base[base.thickness == 5.0], k, mean_),
        'jpeg_lossless_150': auc(base[base.transfer_syntax == JPEG_LOSSLESS], k, mean_),
        'other_formats_309': auc(base[base.transfer_syntax != JPEG_LOSSLESS], k, mean_),
    })
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RESULTS, 'tables', 'cq500_sensitivity.csv'), index=False)
print(out.round(3).to_string(index=False))
