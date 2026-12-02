# %% [markdown]
# # Neuroimaging classification rerun, version 9.2 (Kaggle and Colab)
#
# Brain tumor MRI, stroke CT, Alzheimer's MRI (OASIS-1 with subject IDs, and the earlier Kaggle set kept as
# an example of subject overlap), and the Figshare tumor set with patient IDs.
# Models: CNN, CNN-LSTM, CNN-Transformer, CNN-Mamba, ResNet50, EfficientNet-B0, ConvNeXt-T, Swin-T,
# MambaVision-T, the proposed NeuroFuse model, its ablations, and a naive-split comparison.
#
# **On Kaggle** (runs in the background):
# 1. Settings panel: Accelerator = GPU T4, Internet = On.
# 2. Add Input: the three Kaggle datasets, `ninadaithal/imagesoasis`, your uploaded `brainai_rerun` folder,
#    `crawford/qureai-headct` (CQ500, new in version 9), and the output of this notebook's latest finished version.
# 3. Click **Save Version > Save & Run All (Commit)**. The browser can be closed.
# 4. No new run starts after 9 hours, so the results are saved before Kaggle's 12 hour limit.
#    Repeat steps 2 and 3 (attaching the newest output each time) until the log says all runs are complete.
#
# Every finished run is kept. Runs that already match this protocol are never trained again.
#
# Version 9 adds two things: the four ablation models now run on three folds (as the main models do), and the
# stroke models are tested on CQ500 without retraining. For the external test the weights of every stroke run
# are needed, so stroke runs saved without weights are trained once more (about 26 short runs).
#
# Version 9.1 changes only the CQ500 step (extra DICOM decoders, files read whatever their name, a fallback
# series when the first choice cannot be decoded, and tables/cq500_skipped.csv with the reason for every
# scan not used). With the version 9 output attached, no model is trained again.
# Version 9.2 fixes the remaining CQ500 failures: the decoders are now installed before pydicom is imported.

# %% [markdown]
# ## 1. Configuration

# %%
import os, sys, re, json, time, math, random, hashlib, shutil, subprocess, warnings, zipfile
from pathlib import Path

IN_COLAB = 'google.colab' in sys.modules
IN_KAGGLE = Path('/kaggle/working').exists() and not IN_COLAB
NB_START = time.time()

# ---------------------------------------------------------------------------------------------
# Protocol of version 7 (the "middle" plan)
#   main comparison : 3 folds on tumor, stroke, OASIS-1 and Figshare; 1 fold on the earlier Kaggle
#                     Alzheimer's set, which is kept only as an example of probable subject overlap
#   ablations       : 3 folds on tumor, stroke and OASIS-1 (version 9; version 8 had 1 fold)
#   external test   : stroke models (all 3 folds, weights kept) tested on CQ500 head CT (version 9;
#                     version 9.1 reads the CQ500 files more robustly and logs every skipped scan)
#   naive split     : 1 fold; CNN, ResNet50 and NeuroFuse on a careless random image-level split
#   training budget : up to 50 epochs (patience 10) for models trained from scratch,
#                     up to 25 epochs (patience 6) for ImageNet-pretrained models
# ---------------------------------------------------------------------------------------------
QUICK_TEST = os.environ.get('BRAINAI_QUICK', '0') == '1'   # leave as is; used only for a smoke test

CFG = dict(
    img=224, batch=32, epochs=25, patience=6, epochs_scratch=50, patience_scratch=10,
    lr_scratch=1e-3, lr_pretrained=1e-4, weight_decay=1e-4,
    folds=5, seed=42, workers=2, n_boot=1000,      # folds = number of partitions in the split files
    pretrained=True, save_ckpt_folds=[0],
)

TASKS = {
    'tumor':     dict(slug='masoudnickparvar/brain-tumor-mri-dataset',         n_classes=4),
    'alzheimer': dict(slug='lukechugh/best-alzheimer-mri-dataset-99-accuracy', n_classes=4),
    'stroke':    dict(slug='afridirahman/brain-stroke-ct-image-dataset',       n_classes=2),
    # Figshare set of J. Cheng: 3 tumor classes, 233 patients, patient IDs available.
    # Used for the patient-level experiment. Skipped automatically if the download fails.
    'tumor_figshare': dict(figshare=True, n_classes=3),
    # OASIS-1 (Marcus et al., 2007), sliced copy on Kaggle; subject IDs in the file names.
    # Classes: non-demented (CDR 0), very mild (CDR 0.5), mild or moderate (CDR 1 and 2).
    'oasis': dict(oasis=True, n_classes=3),
    # Naive protocol for comparison: all images pooled, no duplicate removal, random image-level split
    'tumor_naive':     dict(naive_of='tumor', n_classes=4),
    'alzheimer_naive': dict(naive_of='alzheimer', n_classes=4),
    'stroke_naive':    dict(naive_of='stroke', n_classes=2),
}

# Version 2 of the model list. Runs saved by version 1 are reused, not repeated.
ORIGINAL  = ['cnn', 'cnn_lstm', 'cnn_transformer']            # the three models of the earlier draft
SCRATCH_X = ['cnn_mamba']                                     # same backbone, state-space head
REFERENCE = ['resnet50', 'efficientnet_b0', 'convnext_tiny', 'swin_t', 'mambavision_t']
PROPOSED  = 'neurofuse'                                       # ConvNeXt trunk + attention and Mamba branches, gated
ABLATIONS = ['neurofuse_attn', 'neurofuse_mamba', 'neurofuse_sum', 'cnn_transformer_noaug']
MAIN_MODELS = ORIGINAL + SCRATCH_X + REFERENCE + [PROPOSED]
MODELS = MAIN_MODELS + ABLATIONS
ABLATION_TASKS = ['tumor', 'stroke', 'oasis']                 # ablations: datasets with trustworthy splits
NAIVE_MODELS = ['cnn', 'resnet50', 'neurofuse']                 # models trained on the naive split
MAIN_FOLDS = {'tumor': 3, 'stroke': 3, 'oasis': 3, 'tumor_figshare': 3, 'alzheimer': 1}
CKPT_MODELS = {'neurofuse', 'cnn_transformer', 'convnext_tiny', 'resnet50'}   # weights kept (fold 0) for Grad-CAM and gate analysis
ABLATION_FOLDS = 3                                            # version 9: ablations on the same 3 folds as the main models
EXTERNAL_TASKS = {'stroke'}                                   # version 9: weights of every main model and fold kept for CQ500

if QUICK_TEST:
    CFG.update(img=64, batch=16, epochs=2, patience=2, folds=2, n_boot=50, pretrained=False, workers=0)
    REFERENCE = ['resnet50', 'convnext_tiny']
    MAIN_MODELS = ORIGINAL + SCRATCH_X + REFERENCE + [PROPOSED]; MODELS = MAIN_MODELS + ABLATIONS
    CFG['epochs'] = int(os.environ.get('BRAINAI_EPOCHS', 2)); CFG['patience'] = CFG['epochs']
    CFG['epochs_scratch'] = CFG['epochs'] + 1; CFG['patience_scratch'] = CFG['epochs'] + 1
    MAIN_FOLDS = {t: min(v, 2) for t, v in MAIN_FOLDS.items()}; ABLATION_FOLDS = 2

import numpy as np
def is_scratch(name): return name.startswith('cnn')
def ep_budget(name):
    """(maximum epochs, early-stopping patience) for a model."""
    return (CFG['epochs_scratch'], CFG['patience_scratch']) if is_scratch(name) else (CFG['epochs'], CFG['patience'])
def run_budget(run_dir):
    meta = json.loads((run_dir / 'meta.json').read_text())
    return meta.get('epochs_budget', meta['cfg']['epochs']), meta['model']
def run_current(run_dir):
    """True if a finished run was trained with the epoch budget of this protocol."""
    if not (run_dir / 'preds.npz').exists(): return False
    e, m = run_budget(run_dir)
    if e != ep_budget(m)[0]: return False
    if needs_weights(run_dir) and not (run_dir / 'best.pt').exists(): return False   # v9: stroke weights needed for CQ500
    z = np.load(run_dir / 'preds.npz')                     # a run whose predictions contain NaN is trained again
    return not (np.isnan(z['test_prob']).any() or np.isnan(z['val_prob']).any())
def needs_weights(run_dir):
    """Runs whose weights must be kept: every fold of every main model on a task with an external test set."""
    p = Path(run_dir).parts
    return len(p) >= 3 and p[-3] in EXTERNAL_TASKS and p[-2] in MAIN_MODELS
def archive_dest(run_dir, rel):
    """Archive folder for a run that is no longer current (older epoch budget, or stroke run without weights)."""
    e, m = run_budget(run_dir)
    tag = f'epochs{e}' if e != ep_budget(m)[0] else 'no_weights'
    return OUT / 'archive' / tag / rel

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = Path('/content/drive/MyDrive/brainai_rerun')
    DATA = Path('/content/data')
elif IN_KAGGLE:
    OUT = Path('/kaggle/working/brainai_rerun')      # saved as the notebook output
    DATA = Path('/tmp/brainai_data')                 # working copy of the images, not saved
    CFG['workers'] = 4
else:
    OUT = Path(os.environ.get('BRAINAI_OUT', './brainai_rerun'))
    DATA = Path(os.environ.get('BRAINAI_DATA', './data'))
INPUT = Path(os.environ.get('BRAINAI_INPUT', '/kaggle/input'))

# Kaggle ends a session after 12 hours and keeps the output only if the notebook finishes.
# No new run starts after SOFT_H hours; a run still going at HARD_H hours is abandoned (it is
# repeated next session). The tables and figures are then built from what is complete.
# >>> Each Kaggle session: set this to the GPU hours shown as available in the Accelerator panel. <<<
GPU_HOURS_LEFT = 30.0
SOFT_H = float(os.environ.get('BRAINAI_SOFT_H', min(9.0, GPU_HOURS_LEFT - 2.8) if IN_KAGGLE else 1e9))
HARD_H = float(os.environ.get('BRAINAI_HARD_H', min(11.0, GPU_HOURS_LEFT - 1.8) if IN_KAGGLE else 1e9))
if IN_KAGGLE: print(f'Session plan: no new run after {SOFT_H:.1f} h; a run still going at {HARD_H:.1f} h is stopped.')
def hours_used(): return (time.time() - NB_START) / 3600

for d in ['manifests', 'runs', 'tables', 'figures']:
    (OUT / d).mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
print('Outputs :', OUT)
print('Data    :', DATA)

def input_dirs(depth=4):
    """Folders below the Kaggle input folder, down to a fixed depth (fast, no full scan)."""
    out, level = [], [INPUT] if INPUT.is_dir() else []
    for _ in range(depth):
        level = [c for p in level for c in sorted(p.iterdir()) if c.is_dir()]
        out += level
    return out

# Bring back results of earlier sessions: any attached input that holds a `runs` folder next to a
# `manifests` folder (the uploaded Drive folder, or the output of an earlier version of this notebook).
if IN_KAGGLE or os.environ.get('BRAINAI_INPUT'):
    n_runs = n_man = 0
    n_old = 0
    for root in [p for p in input_dirs(5) if (p / 'runs').is_dir() and (p / 'manifests').is_dir()]:
        for f in sorted((root / 'manifests').iterdir()):
            if f.is_file() and not (OUT / 'manifests' / f.name).exists():
                shutil.copy(f, OUT / 'manifests' / f.name); n_man += 1
        for pz in sorted((root / 'runs').glob('*/*/fold*/preds.npz')):
            rel = pz.relative_to(root / 'runs').parent
            if run_current(pz.parent):
                dest = OUT / 'runs' / rel
            else:                                   # trained under an earlier budget: kept for the record only
                dest = archive_dest(pz.parent, rel)
            if not (dest / 'preds.npz').exists():
                shutil.rmtree(dest, ignore_errors=True); shutil.copytree(pz.parent, dest)
                if dest.parts[-5] == 'archive' or 'archive' in dest.parts: n_old += 1
                else: n_runs += 1
        for pz in sorted((root / 'archive').glob('*/*/*/fold*/preds.npz')) if (root / 'archive').is_dir() else []:
            dest = OUT / 'archive' / pz.relative_to(root / 'archive').parent
            if not (dest / 'preds.npz').exists():
                shutil.copytree(pz.parent, dest); n_old += 1
        if (root / 'figshare_png.zip').is_file() and not (OUT / 'figshare_png.zip').exists():
            shutil.copy(root / 'figshare_png.zip', OUT / 'figshare_png.zip')
        print(f'Earlier results found in {root}')
    print(f'Restored {n_runs} finished runs and {n_man} split files from the attached inputs '
          f'({n_old} runs that are no longer current, from an older epoch budget or stroke runs without saved weights, were put in the archive folder and will be trained again).')
    if n_runs == 0: print('NOTE: no earlier runs were found among the inputs. Training starts from the first run.')

# %% [markdown]
# ## 2. Get the datasets
#
# On Kaggle the three datasets are read from the attached inputs and no token is needed.
# On Colab the cell asks for your Kaggle API token; it is kept in memory for the session only.

# %%
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
def canon(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')
import pandas as pd

def have_images(folder):
    return folder.exists() and any(p.suffix.lower() in {'.jpg', '.jpeg', '.png'} for p in folder.rglob('*'))

need = [t for t in TASKS if 'slug' in TASKS[t] and not have_images(DATA / t)]
if need and IN_KAGGLE:
    for t in need:
        slug = TASKS[t]['slug']; name = slug.split('/')[-1]
        src = next((p for p in input_dirs(3) if p.name == name and have_images(p)), None)
        if src is None:                       # not attached: let Kaggle attach it
            import kagglehub
            src = Path(kagglehub.dataset_download(slug))
        print(f'Using {slug} from {src}')
        shutil.rmtree(DATA / t, ignore_errors=True)
        os.symlink(src, DATA / t, target_is_directory=True)      # read in place: no copying
        assert have_images(DATA / t), f'No images found for {slug}. Add it with Add Input and run again.'
elif need:
    if not os.environ.get('KAGGLE_API_TOKEN'):
        from getpass import getpass
        os.environ['KAGGLE_API_TOKEN'] = getpass('Paste your Kaggle API token and press Enter: ').strip()
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle', 'kagglehub'], check=False)
    for t in need:
        slug, dest = TASKS[t]['slug'], DATA / t
        dest.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {slug} ...')
        r = subprocess.run(['kaggle', 'datasets', 'download', '-d', slug, '-p', str(dest), '--unzip'],
                           capture_output=True, text=True)
        if r.returncode != 0 or not have_images(dest):
            print('  kaggle CLI did not work, trying kagglehub ...')
            import kagglehub
            src = Path(kagglehub.dataset_download(slug))
            shutil.copytree(src, dest, dirs_exist_ok=True)
        assert have_images(dest), f'Download failed for {slug}. Check the token and that you accepted the dataset terms on Kaggle.'

# Figshare brain tumor set of J. Cheng (3 classes, 233 patients, patient IDs available).
# Order of attempts: images converted in an earlier session, a zip you supplied, a fresh download.
import io, requests
from PIL import Image
import numpy as np
FS_DIR, FS_CACHE, FS_MANUAL = DATA / 'tumor_figshare', OUT / 'figshare_png.zip', OUT / 'figshare.zip'
FS_NAMES = {1: 'meningioma', 2: 'glioma', 3: 'pituitary'}
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36'}

def fs_read_mat(raw):
    """Return (label, patient id, image) from one .mat file, MATLAB v7.3 (HDF5) or older."""
    try:
        import h5py
        with h5py.File(io.BytesIO(raw), 'r') as h:
            cj = h['cjdata']
            return (int(np.array(cj['label']).squeeze()),
                    ''.join(chr(int(c)) for c in np.array(cj['PID']).flatten()),
                    np.array(cj['image'], dtype=np.float32).T)
    except OSError:
        from scipy.io import loadmat
        cj = loadmat(io.BytesIO(raw))['cjdata'][0, 0]
        return int(np.squeeze(cj['label'])), str(np.squeeze(cj['PID'])), np.asarray(cj['image'], dtype=np.float32)

def fs_save(nm, raw, stats):
    label, pid, img = fs_read_mat(raw)
    pid = re.sub(r'[^A-Za-z0-9]', '', pid) or 'unknown'
    lo, hi = np.percentile(img, [0.5, 99.5]); img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    out = FS_DIR / FS_NAMES[label]; out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((img * 255).astype(np.uint8)).save(out / f"pid{pid}__{nm.split('/')[-1][:-4]}.png")
    stats['n'] += 1; stats['pids'].add(pid)

def fs_convert_dir(folder, stats):
    """Kaggle unpacks an uploaded zip: convert the .mat files, and any inner zips, found in the folder."""
    for f in sorted(folder.rglob('*')):
        low = f.name.lower()
        if low.endswith('.mat') and 'cvind' not in low: fs_save(f.name, f.read_bytes(), stats)
        elif low.endswith('.zip') and fs_is_source(f): fs_convert(zipfile.ZipFile(f), stats)

def fs_convert(zf, stats):
    for nm in zf.namelist():
        low = nm.lower()
        if low.endswith('.zip'):
            fs_convert(zipfile.ZipFile(io.BytesIO(zf.read(nm))), stats)
        elif low.endswith('.mat') and 'cvind' not in low:
            fs_save(nm, zf.read(nm), stats); continue
            label, pid, img = fs_read_mat(zf.read(nm))
            pid = re.sub(r'[^A-Za-z0-9]', '', pid) or 'unknown'
            lo, hi = np.percentile(img, [0.5, 99.5]); img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
            out = FS_DIR / FS_NAMES[label]; out.mkdir(parents=True, exist_ok=True)
            Image.fromarray((img * 255).astype(np.uint8)).save(out / f"pid{pid}__{nm.split('/')[-1][:-4]}.png")
            stats['n'] += 1; stats['pids'].add(pid)

def fs_download(url, dest):
    with requests.get(url, headers=UA, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, 'wb') as f:
            for chunk in r.iter_content(1 << 20): f.write(chunk)
    return dest

def fs_count(): return sum(1 for _ in FS_DIR.rglob('*.png')) if FS_DIR.exists() else 0


def fs_is_source(p):
    """True if the zip holds the Figshare .mat files, directly or inside nested zips."""
    try:
        names = [n.lower() for n in zipfile.ZipFile(p).namelist()]
    except Exception:
        return False
    return any(n.endswith('.mat') and 'cvind' not in n for n in names) or any('braintumordatapublic' in n for n in names)

FS_MIN = 100 if QUICK_TEST else 3000
if 'tumor_figshare' in TASKS and fs_count() < FS_MIN:
    shutil.rmtree(FS_DIR, ignore_errors=True); FS_DIR.mkdir(parents=True)
    stats = {'n': 0, 'pids': set()}
    try:
        png_dir = next((p for p in input_dirs(6) if p.name.startswith('figshare_png') and any(p.glob('*/pid*__*.png'))), None)
        deep = input_dirs(6)
        zips = sorted(set(OUT.glob('*.zip')) | (set(OUT.parent.glob('*.zip')) | set(OUT.parent.glob('*/*.zip')) if IN_COLAB else set())
                      | {z for p in deep for z in p.glob('*.zip')})
        mat_dirs = [p for p in deep if any(f.suffix.lower() == '.mat' for f in p.glob('*.mat'))]
        manual = [p for p in zips if p.name not in {'figshare_png.zip'} and not p.name.startswith('brainai_results') and fs_is_source(p)]
        manual = list({(p.name, p.stat().st_size): p for p in manual}.values())          # the same file seen in two places counts once
        if FS_CACHE.exists():
            zipfile.ZipFile(FS_CACHE).extractall(FS_DIR); print('Figshare images restored from an earlier session.')
        elif png_dir is not None:
            shutil.copytree(png_dir, FS_DIR, dirs_exist_ok=True); print('Figshare images copied from', png_dir)
        elif manual:
            for p in manual:
                print('Converting', p.name, '...'); fs_convert(zipfile.ZipFile(p), stats)
        elif mat_dirs:
            for p in mat_dirs:
                print('Converting the .mat files in', p, '...'); fs_convert_dir(p, stats)
        else:
            files = requests.get('https://api.figshare.com/v2/articles/1512427', headers=UA, timeout=60).json()['files']
            for f in files:
                if not f['name'].lower().endswith('.zip'): continue
                print('Downloading', f['name'], f"({f['size'] / 1e6:.0f} MB)")
                p = fs_download(f['download_url'], DATA / f['name'])
                if not zipfile.is_zipfile(p): raise RuntimeError(f"{f['name']} did not arrive as a zip file")
                fs_convert(zipfile.ZipFile(p), stats); p.unlink()
        if stats['n']: print(f"Converted {stats['n']} images from {len(stats['pids'])} patients.")
        if fs_count() >= FS_MIN and not FS_CACHE.exists():
            with zipfile.ZipFile(FS_CACHE, 'w', zipfile.ZIP_STORED) as z:      # kept with the results for later sessions
                for p in sorted(FS_DIR.rglob('*.png')): z.write(p, p.relative_to(FS_DIR))
    except Exception as e:
        print(f'  Figshare problem ({type(e).__name__}: {str(e)[:200]})')
if 'tumor_figshare' in TASKS and fs_count() < FS_MIN:
    shutil.rmtree(FS_DIR, ignore_errors=True); del TASKS['tumor_figshare']
    print('  NOTE: the Figshare patient-level experiment is skipped because its images are not available. '
          'Everything else runs normally. Send this line back.')
# OASIS-1, sliced JPEG copy on Kaggle (ninadaithal/imagesoasis). File names hold the subject ID, the scan
# and the slice number, for example OAS1_0001_MR1_mpr-1_100.jpg. Per subject one scan (the first) is used
# and every OASIS_STEP-th slice, so that subjects contribute equally and training stays affordable.
OASIS_SLUG, OASIS_STEP = 'ninadaithal/imagesoasis', 3
OASIS_MAP = {'non_demented': 'non_demented', 'very_mild_dementia': 'very_mild',
             'mild_dementia': 'mild_or_moderate', 'moderate_dementia': 'mild_or_moderate'}

def find_oasis_root():
    bases = [p for p in input_dirs(4) if p.name == OASIS_SLUG.split('/')[-1] or p.name.lower().startswith('oasis')]
    if not bases and IN_KAGGLE:
        try:
            import kagglehub; bases = [Path(kagglehub.dataset_download(OASIS_SLUG))]
        except Exception as e:
            print('  kagglehub could not fetch OASIS-1:', type(e).__name__)
    for base in bases:
        for root, dirs, files in os.walk(base):
            if sum(canon(d) in OASIS_MAP for d in dirs) >= 3: return Path(root)
    return None

def prepare_oasis(dest):
    src = find_oasis_root()
    if src is None: raise RuntimeError(f'OASIS-1 images not found. Attach {OASIS_SLUG} with Add Input.')
    rows = []
    for cdir in sorted(src.iterdir()):
        if not cdir.is_dir() or canon(cdir.name) not in OASIS_MAP: continue
        for f in cdir.iterdir():
            if f.suffix.lower() not in IMG_EXT: continue
            m = re.search(r'(OAS1_\d{4})_MR(\d+)_mpr-(\d+)_(\d+)', f.name)
            if m: rows.append((m[1], int(m[2]), int(m[3]), int(m[4]), OASIS_MAP[canon(cdir.name)], f))
            else:
                m2 = re.search(r'(OAS1_\d{4})', f.name); k = re.findall(r'(\d+)', f.stem)
                rows.append((m2[1] if m2 else None, 1, 1, int(k[-1]) if k else 0, OASIS_MAP[canon(cdir.name)], f))
    df = pd.DataFrame(rows, columns=['subject', 'session', 'scan', 'slice', 'label', 'file'])
    assert len(df) and df.subject.notna().mean() > 0.95, (
        'OASIS-1: subject IDs could not be read from the file names, for example '
        f'{[r[-1].name for r in rows[:3]]}. Send this message back.')
    df = df[df.subject.notna()]
    lab = df.groupby('subject').label.nunique()
    assert (lab == 1).all(), f'OASIS-1: subjects with more than one class: {list(lab[lab > 1].index[:5])}'
    first = df.groupby('subject')[['session', 'scan']].min().reset_index()
    df = df.merge(first, on=['subject', 'session', 'scan']).sort_values(['subject', 'slice'])
    df = df[df.groupby('subject').cumcount() % OASIS_STEP == 0]
    for r in df.itertuples():
        out = dest / r.label; out.mkdir(parents=True, exist_ok=True)
        shutil.copy(r.file, out / f"pid{r.subject.replace('_', '')}__{r.file.stem}{r.file.suffix.lower()}")
    subj = df.groupby('label').subject.nunique().to_dict()
    print(f'  OASIS-1: {len(df)} slices from {df.subject.nunique()} subjects, subjects per class {subj}')

for t in [t for t in TASKS if TASKS[t].get('oasis')]:
    if not have_images(DATA / t):
        try:
            shutil.rmtree(DATA / t, ignore_errors=True); (DATA / t).mkdir(parents=True); prepare_oasis(DATA / t)
        except Exception as e:
            shutil.rmtree(DATA / t, ignore_errors=True); del TASKS[t]
            print(f'  NOTE: the OASIS-1 experiment is skipped ({type(e).__name__}: {str(e)[:300]}). Send this line back.')

for t in [t for t in TASKS if not TASKS[t].get('naive_of')]:
    n = sum(1 for p in (DATA / t).rglob('*') if p.is_file())
    print(f'{t:15s} {n:6d} files')

# %% [markdown]
# ## 3. Inventory, duplicate removal and leakage-safe splits
#
# For every image this cell records the class folder, an exact file hash and a perceptual hash.
# It then
# - removes exact duplicates and images whose copies carry conflicting labels,
# - removes from the development pool any image that also appears in the test set,
# - keeps perceptual near-duplicates (and, where file names encode a scan series, whole series)
#   inside the same fold,
# - uses the dataset's own test folder as the held-out test set when one exists,
#   otherwise holds out 20% by stratified group sampling.
#
# The result is saved once and reused on every later run, so the folds never change.

# %%
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
TEST_DIRS = {'test', 'testing'}

def dhash(img, size=16):
    g = np.asarray(img.convert('L').resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten()).tobytes().hex()

def canon(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')

class UnionFind:
    def __init__(self, n): self.p = list(range(n))
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[rb] = ra

def build_manifest(task):
    root, info, audit = DATA / task, TASKS[task], {'task': task}
    rows, bad = [], 0
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        parts = [s.lower() for s in p.relative_to(root).parts[:-1]]
        try:
            with Image.open(p) as im:
                im.load(); w, h = im.size; dh = dhash(im)
        except Exception:
            bad += 1; continue
        rows.append(dict(path=str(p.relative_to(DATA)), label=canon(p.parent.name),
                         origin='test' if any(s in TEST_DIRS for s in parts) else 'train',
                         md5=hashlib.md5(p.read_bytes()).hexdigest(), dhash=dh, width=w, height=h,
                         stem=p.stem))
    df = pd.DataFrame(rows)
    audit['files_read'], audit['unreadable'] = len(df), bad
    audit['folder_counts'] = {f'{o}/{l}': int(n) for (o, l), n in df.groupby(['origin', 'label']).size().items()}
    classes = sorted(df.label.unique())
    assert len(classes) == info['n_classes'], (
        f'{task}: expected {info["n_classes"]} classes but found folders {classes}. '
        'Send this message back so the folder mapping can be fixed.')
    df['y'] = df.label.map({c: i for i, c in enumerate(classes)})
    audit['classes'] = classes

    # conflicting labels on byte-identical files
    conflict = df.groupby('md5').label.nunique()
    conflict = set(conflict[conflict > 1].index)
    audit['removed_label_conflict'] = int(df.md5.isin(conflict).sum())
    df = df[~df.md5.isin(conflict)]
    # exact duplicates: keep the test copy if there is one, otherwise the first
    df = df.sort_values(['origin', 'path'], ascending=[True, True])           # 'test' sorts before 'train'
    n0 = len(df); df = df.drop_duplicates('md5', keep='first'); audit['removed_exact_duplicates'] = n0 - len(df)
    # perceptual copies of test images must not stay in the development pool
    test_hashes = set(df.loc[df.origin == 'test', 'dhash'])
    leak = (df.origin == 'train') & df.dhash.isin(test_hashes)
    audit['removed_dev_copies_of_test_images'] = int(leak.sum())
    df = df[~leak].reset_index(drop=True)

    # groups: identical perceptual hash, plus scan series if file names look like "123 (4)"
    uf = UnionFind(len(df)); first = {}
    for i, k in enumerate(df.dhash):
        if k in first: uf.union(first[k], i)
        else: first[k] = i
    m = df.stem.str.extract(r'^\s*(\d+)\s*\((\d+)\)\s*$')
    rule = 'perceptual_hash'
    if m[0].notna().mean() > 0.9:
        series = df.label + '|' + m[0].fillna(df.stem)
        if series.nunique() < 0.6 * len(df):
            rule = 'perceptual_hash+filename_series'; first = {}
            for i, k in enumerate(series):
                if k in first: uf.union(first[k], i)
                else: first[k] = i
    pid = df.stem.str.extract(r'^pid([A-Za-z0-9]+)__')[0]
    if pid.notna().all():
        rule = 'patient_id'; first = {}
        for i, k in enumerate(pid):
            if k in first: uf.union(first[k], i)
            else: first[k] = i
        audit['n_patients'] = int(pid.nunique())
    df['group'] = [uf.find(i) for i in range(len(df))]
    audit['group_rule'], audit['n_groups'] = rule, int(df.group.nunique())
    audit['largest_groups'] = [int(v) for v in df.group.value_counts().head(5)]
    audit['filename_examples'] = df.stem.sample(min(8, len(df)), random_state=0).tolist()

    # held-out test set
    df['split'] = np.where(df.origin == 'test', 'test', 'dev')
    if (df.split == 'test').sum() == 0:
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=CFG['seed'])
        _, te = next(sg.split(df, df.y, df.group))
        df.loc[df.index[te], 'split'] = 'test'
        audit['test_source'] = 'stratified group hold-out, 20%'
    else:
        audit['test_source'] = 'official test folder of the dataset'
    # cross-validation folds on the development pool
    df['fold'] = -1
    dev = df[df.split == 'dev']
    sg = StratifiedGroupKFold(n_splits=CFG['folds'], shuffle=True, random_state=CFG['seed'])
    for k, (_, va) in enumerate(sg.split(dev, dev.y, dev.group)):
        df.loc[dev.index[va], 'fold'] = k
    assert not set(df[df.split == 'dev'].group) & set(df[df.split == 'test'].group) or audit['test_source'].startswith('official')
    audit['final_counts'] = {f'{s}/{l}': int(n) for (s, l), n in df.groupby(['split', 'label']).size().items()}
    audit['image_size_mode'] = f"{int(df.width.mode()[0])}x{int(df.height.mode()[0])}"
    return df.drop(columns=['stem']), audit

def build_naive_manifest(task):
    """The careless protocol used for comparison: every image file of the collection, no duplicate
    removal, no grouping, and a random stratified 80/20 split at the level of single images."""
    from sklearn.model_selection import train_test_split, StratifiedKFold
    root, info = DATA / info_base(task), TASKS[task]
    rows = [dict(path=str(p.relative_to(DATA)), label=canon(p.parent.name)) for p in sorted(root.rglob('*'))
            if p.is_file() and p.suffix.lower() in IMG_EXT]
    df = pd.DataFrame(rows); classes = sorted(df.label.unique())
    assert len(classes) == info['n_classes'], f'{task}: expected {info["n_classes"]} classes, found {classes}'
    df['y'] = df.label.map({c: i for i, c in enumerate(classes)})
    _, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=df.y, random_state=CFG['seed'])
    df['split'] = 'dev'; df.loc[te, 'split'] = 'test'; df['group'] = np.arange(len(df)); df['fold'] = -1
    dev = df[df.split == 'dev']
    for k, (_, va) in enumerate(StratifiedKFold(CFG['folds'], shuffle=True, random_state=CFG['seed']).split(dev, dev.y)):
        df.loc[dev.index[va], 'fold'] = k
    audit = dict(task=task, classes=classes, files_read=len(df), unreadable=0,
                 folder_counts={f'all/{l}': int(n) for l, n in df.label.value_counts().sort_index().items()},
                 removed_label_conflict=0, removed_exact_duplicates=0, removed_dev_copies_of_test_images=0,
                 test_source='naive: random image-level 20%, no duplicate removal', group_rule='none', n_groups=len(df),
                 final_counts={f'{s_}/{l}': int(n) for (s_, l), n in df.groupby(['split', 'label']).size().items()})
    return df, audit

def info_base(task): return TASKS[task].get('naive_of', task)

MAN, AUDIT = {}, {}
for t in TASKS:
    f_csv, f_js = OUT / 'manifests' / f'{t}.csv', OUT / 'manifests' / f'{t}_audit.json'
    if f_csv.exists() and f_js.exists():
        MAN[t], AUDIT[t] = pd.read_csv(f_csv), json.loads(f_js.read_text())
        miss = [p for p in MAN[t].path if not (DATA / p).exists()]
        assert not miss, (f'{len(miss)} of {len(MAN[t])} images listed in the saved split of {t} are not in the data folder, '
                          f'for example {miss[0]}. Send this message back; do not delete the split files.')
    else:
        print(f'Indexing {t} ...')
        MAN[t], AUDIT[t] = build_naive_manifest(t) if TASKS[t].get('naive_of') else build_manifest(t)
        MAN[t].to_csv(f_csv, index=False); f_js.write_text(json.dumps(AUDIT[t], indent=2))
    a = AUDIT[t]
    print(f"\n=== {t} ===  classes: {a['classes']}")
    print('  folders as downloaded :', a['folder_counts'])
    print(f"  removed: {a['removed_exact_duplicates']} exact duplicates, {a['removed_label_conflict']} label conflicts, "
          f"{a['removed_dev_copies_of_test_images']} development copies of test images")
    print(f"  test set: {a['test_source']} | grouping: {a['group_rule']} ({a['n_groups']} groups)")
    print('  final counts          :', a['final_counts'])

# %% [markdown]
# ## 4. Models and training code

# %%
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import f1_score

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEV, '|', torch.cuda.get_device_name(0) if DEV == 'cuda' else 'no GPU: choose the T4 GPU in the runtime or accelerator settings')
if IN_KAGGLE and not QUICK_TEST: assert DEV == 'cuda', 'No GPU in this session. Set Accelerator to GPU T4 in the Settings panel and run again.'
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def make_tf(train, augment=True):
    s = CFG['img']
    if train and augment:
        return T.Compose([T.Resize((s, s)),
                          T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                          T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.15, contrast=0.15),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(MEAN, STD)])

class ImgDS(Dataset):
    def __init__(self, df, tf): self.p, self.y, self.tf = df.path.tolist(), df.y.tolist(), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        with Image.open(DATA / self.p[i]) as im:
            return self.tf(im.convert('RGB')), self.y[i]

def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))

class Backbone(nn.Module):
    """Five conv blocks; a 224x224 image becomes a 7x7 map with 256 channels."""
    def __init__(self, width=(32, 64, 128, 256, 256)):
        super().__init__()
        ch = (3,) + tuple(width)
        self.blocks = nn.Sequential(*[conv_block(ch[i], ch[i + 1]) for i in range(5)])
        self.dim = width[-1]
    def forward(self, x): return self.blocks(x)

class MambaBlock(nn.Module):
    """Selective state-space (Mamba) block written in plain PyTorch, so that it needs no compiled
    CUDA extension. Follows Gu and Dao (2023): input projection, depthwise conv, selective scan, gate."""
    def __init__(self, d, d_state=16, expand=2, d_conv=4):
        super().__init__()
        self.di, self.n, self.r = expand * d, d_state, math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * self.di, bias=False)
        self.conv = nn.Conv1d(self.di, self.di, d_conv, groups=self.di, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.di, self.r + 2 * self.n, bias=False)
        self.dt_proj = nn.Linear(self.r, self.di)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.n + 1, dtype=torch.float)).repeat(self.di, 1))
        self.D = nn.Parameter(torch.ones(self.di)); self.out_proj = nn.Linear(self.di, d, bias=False)
    def forward(self, x):                                      # B, L, d
        # The whole block runs in float32. Under half precision the input projection could overflow on
        # large activations (it did once, for CNN-Mamba on OASIS-1), which turned predictions into NaN.
        with torch.autocast(x.device.type, enabled=False):
            L = x.shape[1]; x = x.float()
            x, res = self.in_proj(x).chunk(2, -1)
            x = F.silu(self.conv(x.transpose(1, 2))[..., :L].transpose(1, 2))
            A = -torch.exp(self.A_log.float())
            dt, Bm, Cm = self.x_proj(x).split([self.r, self.n, self.n], -1)
            dt = F.softplus(self.dt_proj(dt))                  # B, L, di
            dA = torch.exp(dt.unsqueeze(-1) * A)               # B, L, di, n
            dBu = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
            h = x.new_zeros(x.shape[0], self.di, self.n); ys = []
            # unbind, not dA[:, i]: indexing inside the loop makes the backward pass write a full-size
            # zero tensor at every step. Same arithmetic, many times faster.
            for a, b, c in zip(dA.unbind(1), dBu.unbind(1), Cm.unsqueeze(2).unbind(1)):
                h = a * h + b
                ys.append((h * c).sum(-1))
            y = torch.stack(ys, 1) + x * self.D
            return self.out_proj(y * F.silu(res))

class BiMambaLayer(nn.Module):
    """Pre-norm residual layer that scans the token sequence forwards and backwards."""
    def __init__(self, d):
        super().__init__(); self.norm, self.fwd, self.bwd = nn.LayerNorm(d), MambaBlock(d), MambaBlock(d)
    def forward(self, x):
        z = self.norm(x)
        return x + self.fwd(z) + self.bwd(z.flip(1)).flip(1)

class NeuroFuse(nn.Module):
    """ConvNeXt-Tiny trunk up to stage 3 (stride 16, 384 channels), then two parallel branches over
    the token grid, self-attention and bidirectional Mamba, merged by a learned per-token gate.
    mode: 'gate' (proposed), 'sum', 'attn' (attention branch only), 'mamba' (Mamba branch only)."""
    def __init__(self, n_classes, mode='gate', d=256, depth=2):
        super().__init__()
        cn = torchvision.models.convnext_tiny(weights='IMAGENET1K_V1' if CFG['pretrained'] else None)
        self.trunk, self.mode = cn.features[:6], mode
        self.proj = nn.Sequential(nn.Linear(384, d), nn.LayerNorm(d))
        self.pos = nn.Parameter(torch.zeros(1, (CFG['img'] // 16) ** 2, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        if mode != 'mamba':
            layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.1,
                                               activation='gelu', batch_first=True, norm_first=True)
            self.attn = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        if mode != 'attn':
            self.mamba = nn.Sequential(*[BiMambaLayer(d) for _ in range(depth)])
        if mode == 'gate':
            self.gate = nn.Linear(2 * d, d)
        self.norm, self.drop, self.fc = nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, n_classes)
    def forward(self, x):
        tok = self.proj(self.trunk(x).flatten(2).transpose(1, 2)) + self.pos
        a = self.attn(tok) if self.mode != 'mamba' else None
        m = self.mamba(tok) if self.mode != 'attn' else None
        if self.mode == 'gate':
            g = torch.sigmoid(self.gate(torch.cat([a, m], -1))); z = g * a + (1 - g) * m
        elif self.mode == 'sum': z = 0.5 * (a + m)
        else: z = a if m is None else m
        return self.fc(self.drop(self.norm(z).mean(1)))

class HybridNet(nn.Module):
    """Same backbone, three heads. The 'sequence' is the grid of spatial positions of the
    final feature map (49 tokens at 224 px), read in raster order."""
    def __init__(self, n_classes, head):
        super().__init__()
        self.backbone, self.head = Backbone(), head
        d = self.backbone.dim
        if head == 'lstm':
            self.lstm = nn.LSTM(d, d // 2, batch_first=True, bidirectional=True)
        if head == 'mamba':
            self.mamba = nn.Sequential(BiMambaLayer(d), BiMambaLayer(d)); self.norm = nn.LayerNorm(d)
        if head == 'transformer':
            n_tok = (CFG['img'] // 32) ** 2
            self.cls = nn.Parameter(torch.zeros(1, 1, d)); self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, d))
            nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
            layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.1,
                                               activation='gelu', batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False); self.norm = nn.LayerNorm(d)
        self.drop, self.fc = nn.Dropout(0.3), nn.Linear(d, n_classes)
    def forward(self, x):
        f = self.backbone(x)                                   # B, d, h, w
        if self.head == 'gap':
            z = f.mean((2, 3))
        else:
            tok = f.flatten(2).transpose(1, 2)                 # B, h*w, d
            if self.head == 'lstm':
                z = self.lstm(tok)[0].mean(1)
            elif self.head == 'mamba':
                z = self.norm(self.mamba(tok)).mean(1)
            else:
                tok = torch.cat([self.cls.expand(len(tok), -1, -1), tok], 1) + self.pos
                z = self.norm(self.enc(tok)[:, 0])
        return self.fc(self.drop(z))

def build_model(name, n_classes):
    base = name.replace('_noaug', '')
    w = CFG['pretrained']
    if base == 'cnn': return HybridNet(n_classes, 'gap')
    if base == 'cnn_lstm': return HybridNet(n_classes, 'lstm')
    if base == 'cnn_transformer': return HybridNet(n_classes, 'transformer')
    if base == 'cnn_mamba': return HybridNet(n_classes, 'mamba')
    if base.startswith('neurofuse'):
        return NeuroFuse(n_classes, {'neurofuse': 'gate', 'neurofuse_sum': 'sum', 'neurofuse_attn': 'attn', 'neurofuse_mamba': 'mamba'}[base])
    if base == 'convnext_tiny':
        m = torchvision.models.convnext_tiny(weights='IMAGENET1K_V1' if w else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes); return m
    if base == 'mambavision_t':
        from mambavision import create_model
        _tl = torch.load          # the package loads its official checkpoint without weights_only=False
        torch.load = lambda *a, **k: _tl(*a, **{**k, 'weights_only': False})
        try: m = create_model('mamba_vision_T', pretrained=bool(w), model_path=MV_WEIGHTS)
        finally: torch.load = _tl
        m.head = nn.Linear(m.head.in_features, n_classes); return m
    if base == 'resnet50':
        m = torchvision.models.resnet50(weights='IMAGENET1K_V2' if w else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes); return m
    if base == 'efficientnet_b0':
        m = torchvision.models.efficientnet_b0(weights='IMAGENET1K_V1' if w else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes); return m
    if base == 'swin_t':
        m = torchvision.models.swin_t(weights='IMAGENET1K_V1' if w else None)
        m.head = nn.Linear(m.head.in_features, n_classes); return m
    raise ValueError(name)

# MambaVision (NVIDIA, CVPR 2025) is a published Mamba-Transformer hybrid used as an external reference.
# Its package depends on mamba-ssm, a compiled CUDA extension that does not build on current Colab
# (Python 3.13, CUDA 13). The only thing MambaVision takes from it is one function, the selective scan.
# The function below is the same recurrence in plain PyTorch, so the official model code and the
# official ImageNet weights are used unchanged; only the scan runs slower.
MV_WEIGHTS = '/tmp/mambavision_tiny_1k.pth.tar'

def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, return_last_state=False):
    """u, delta: (b, d, L); A: (d, n); B, C: (b, n, L); D, delta_bias: (d)."""
    dtype = u.dtype
    with torch.autocast(u.device.type, enabled=False):
        u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
        if delta_bias is not None: delta = delta + delta_bias.float()[None, :, None]
        if delta_softplus: delta = F.softplus(delta)
        dA = torch.exp(delta.unsqueeze(-1) * A[None, :, None, :])
        dBu = (delta * u).unsqueeze(-1) * B.permute(0, 2, 1).unsqueeze(1)
        h = u.new_zeros(u.shape[0], u.shape[1], A.shape[1]); ys = []
        for a, b, c in zip(dA.unbind(2), dBu.unbind(2), C.unbind(2)):     # unbind: see MambaBlock
            h = a * h + b
            ys.append((h * c[:, None, :]).sum(-1))
        y = torch.stack(ys, 2)
        if D is not None: y = y + u * D.float()[None, :, None]
        if z is not None: y = y * F.silu(z.float())
    y = y.to(dtype)
    return (y, h) if return_last_state else y

if 'mambavision_t' in MODELS:
    try:
        import types
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _compiled   # use it if it exists
            MV_SCAN = 'compiled mamba-ssm'
        except Exception:
            _a, _b, _c = types.ModuleType('mamba_ssm'), types.ModuleType('mamba_ssm.ops'), types.ModuleType('mamba_ssm.ops.selective_scan_interface')
            _c.selective_scan_fn = selective_scan_fn
            sys.modules.update({'mamba_ssm': _a, 'mamba_ssm.ops': _b, 'mamba_ssm.ops.selective_scan_interface': _c})
            MV_SCAN = 'plain PyTorch scan'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'mambavision==1.2.0'], check=True, capture_output=True, timeout=600)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'einops', 'timm'], check=False, capture_output=True, timeout=600)
        _m = build_model('mambavision_t', 2)
        if CFG['pretrained']:      # confirm that the ImageNet weights really went into the model
            _ck = torch.load(MV_WEIGHTS, map_location='cpu', weights_only=False)
            _sd = _ck.get('state_dict', _ck.get('model', _ck)); _ms = _m.state_dict()
            _hit = sum(k in _ms and _ms[k].shape == v.shape and torch.equal(_ms[k], v) for k, v in _sd.items() if not k.startswith('head.'))
            _tot = sum(not k.startswith('head.') for k in _ms)
            assert _hit >= 0.95 * _tot, f'only {_hit} of {_tot} pretrained tensors were loaded'
            print(f'MambaVision-T: {_hit} of {_tot} pretrained tensors loaded.')
        _m = _m.to(DEV).eval()
        with torch.no_grad(): assert _m(torch.zeros(2, 3, CFG['img'], CFG['img'], device=DEV)).shape == (2, 2)
        del _m; print(f'MambaVision-T is available ({MV_SCAN}) and will be trained.')
    except Exception as e:
        for L_ in (MODELS, MAIN_MODELS, REFERENCE):
            if 'mambavision_t' in L_: L_.remove('mambavision_t')
        print(f'NOTE: MambaVision-T is left out ({type(e).__name__}: {str(e)[:300]}). Everything else runs normally. Send this line back.')

@torch.no_grad()
def predict(model, df):
    dl = DataLoader(ImgDS(df, make_tf(False)), batch_size=CFG['batch'] * 2, num_workers=CFG['workers'])
    model.eval(); out = []; t0 = time.time()
    for x, _ in dl:
        with torch.autocast(DEV, enabled=DEV == 'cuda'):
            out.append(F.softmax(model(x.to(DEV)).float(), 1).cpu())
    return torch.cat(out).numpy(), (time.time() - t0) / max(len(df), 1) * 1000

def run_one(task, name, fold):
    rd = OUT / 'runs' / task / name / f'fold{fold}'
    if run_current(rd): return False
    shutil.rmtree(rd, ignore_errors=True); rd.mkdir(parents=True, exist_ok=True)
    E, P = ep_budget(name)
    seed = CFG['seed'] + fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    df = MAN[task]; C = TASKS[task]['n_classes']
    tr, va, te = df[(df.split == 'dev') & (df.fold != fold)], df[(df.split == 'dev') & (df.fold == fold)], df[df.split == 'test']
    dl = DataLoader(ImgDS(tr, make_tf(True, augment=not name.endswith('_noaug'))), batch_size=CFG['batch'],
                    shuffle=True, num_workers=CFG['workers'], drop_last=True, pin_memory=DEV == 'cuda')
    model = build_model(name, C).to(DEV)
    cw = torch.tensor(len(tr) / (C * np.bincount(tr.y, minlength=C)), dtype=torch.float, device=DEV)
    lr = CFG['lr_scratch'] if is_scratch(name) else CFG['lr_pretrained']
    if name.startswith('neurofuse'):          # pretrained trunk at the low rate, new layers five times higher
        trunk = [p for n_, p in model.named_parameters() if n_.startswith('trunk.')]
        head = [p for n_, p in model.named_parameters() if not n_.startswith('trunk.')]
        groups = [dict(params=trunk, lr=lr), dict(params=head, lr=5 * lr)]
    else:
        groups = [dict(params=model.parameters(), lr=lr)]
    opt = torch.optim.AdamW(groups, weight_decay=CFG['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda')
    best, best_state, best_ep, bad, hist, t0 = -1, None, 0, 0, [], time.time()
    for ep in range(E):
        model.train(); tl = n = 0
        for x, y in dl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, enabled=DEV == 'cuda'):
                loss = F.cross_entropy(model(x).float(), y, weight=cw)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); n += len(y)
        sched.step()
        pv, _ = predict(model, va)
        vl = float(-np.log(np.clip(pv[np.arange(len(va)), va.y.values], 1e-7, 1)).mean())
        vf = f1_score(va.y, pv.argmax(1), average='macro'); va_acc = float((pv.argmax(1) == va.y.values).mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, val_loss=vl, val_acc=va_acc, val_macro_f1=vf))
        if vf > best + 1e-4:
            best, bad, best_ep = vf, 0, ep + 1; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P: break
        if hours_used() > HARD_H:               # out of session time: give this run up, it is repeated next session
            shutil.rmtree(rd, ignore_errors=True); return None
    train_min = (time.time() - t0) / 60
    model.load_state_dict(best_state)
    pv, _ = predict(model, va); pt, ms = predict(model, te)
    pd.DataFrame(hist).to_csv(rd / 'history.csv', index=False)
    (rd / 'meta.json').write_text(json.dumps(dict(
        task=task, model=name, fold=fold, n_train=len(tr), n_val=len(va), n_test=len(te),
        epochs_run=len(hist), best_epoch=best_ep, epochs_budget=E, patience=P, protocol='v9',
        best_val_macro_f1=float(best), train_minutes=train_min, infer_ms_per_image=ms, device=DEV,
        params_million=sum(p.numel() for p in model.parameters()) / 1e6, cfg=CFG), indent=2))
    if ((fold in CFG['save_ckpt_folds'] and name in CKPT_MODELS and not TASKS[task].get('naive_of'))
            or (task in EXTERNAL_TASKS and name in MAIN_MODELS)):
        torch.save(best_state, rd / 'best.pt')
    np.savez_compressed(rd / 'preds.npz', val_prob=pv, val_y=va.y.values, val_path=va.path.values,
                        test_prob=pt, test_y=te.y.values, test_path=te.path.values)   # written last = run complete
    return True

# %% [markdown]
# ## 5. Train everything
#
# This is the long cell. Each finished run prints one line. If the session disconnects,
# run all cells again; completed runs are skipped.

# %%
def models_for(t):
    if TASKS[t].get('naive_of'): return NAIVE_MODELS
    return MAIN_MODELS + (ABLATIONS if t in ABLATION_TASKS else [])
def folds_needed(t, m):
    if TASKS[t].get('naive_of'): return 1
    if m in MAIN_MODELS: return MAIN_FOLDS.get(t, 1)
    if m in ABLATIONS and t in ABLATION_TASKS: return ABLATION_FOLDS
    return 1

# runs trained under an earlier epoch budget are moved to the archive folder (kept, not used)
for meta_f in sorted((OUT / 'runs').glob('*/*/fold*/meta.json')):
    rd = meta_f.parent
    if (rd / 'preds.npz').exists() and not run_current(rd):
        dest = archive_dest(rd, rd.relative_to(OUT / 'runs'))
        if (dest / 'preds.npz').exists(): shutil.rmtree(rd)
        else: dest.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(rd), str(dest))

core = [t for t in ['tumor', 'alzheimer', 'stroke', 'oasis'] if t in TASKS]
todo  = [(t, m, 0) for t in core for m in MAIN_MODELS]                                          # 1. fold 0, main comparison
todo += [(t, m, 0) for t in TASKS if TASKS[t].get('naive_of') for m in NAIVE_MODELS]           # 2. naive split
todo += [(t, m, 0) for t in ABLATION_TASKS if t in TASKS for m in ABLATIONS]                   # 3. ablations
todo += [(t, m, 0) for t in TASKS if TASKS[t].get('figshare') for m in MAIN_MODELS]            # 4. Figshare, fold 0
todo += [(t, m, k) for k in range(1, max(MAIN_FOLDS.values())) for t in TASKS                  # 5. folds 1 and 2
         if k < MAIN_FOLDS.get(t, 1) for m in MAIN_MODELS]
todo += [(t, m, k) for k in range(1, ABLATION_FOLDS) for t in ABLATION_TASKS if t in TASKS     # 6. ablations, folds 1 and 2
         for m in ABLATIONS]
done0 = sum(run_current(OUT / 'runs' / t / m / f'fold{k}') for t, m, k in todo)
print(f'{done0} of {len(todo)} runs already complete')
t_start, n_new, stopped = time.time(), 0, False
for i, (t, m, k) in enumerate(todo):
    if run_current(OUT / 'runs' / t / m / f'fold{k}'): continue
    if hours_used() > SOFT_H: stopped = True; break
    r = run_one(t, m, k)
    if r is None: stopped = True; break
    n_new += 1
    meta = json.loads((OUT / 'runs' / t / m / f'fold{k}' / 'meta.json').read_text())
    left = len(todo) - done0 - n_new
    eta = (time.time() - t_start) / n_new * left / 3600
    print(f"[{done0 + n_new:3d}/{len(todo)}] {t:14s} {m:22s} fold {k}  val F1 {meta['best_val_macro_f1']:.4f}  "
          f"{meta['epochs_run']:2d} ep  {meta['train_minutes']:5.1f} min  | about {eta:.1f} h left", flush=True)
if stopped:
    print(f'SESSION TIME USED UP: {done0 + n_new} of {len(todo)} runs are complete. The results so far are saved below. '
          'Start the next session with this output attached as an input.')
else:
    print('All training runs are complete.')

# %% [markdown]
# ## 6. Metrics, statistics and figures
#
# Everything here is computed from the saved predictions.

# %%
try:      # a problem in this cell must not stop the notebook: the trained runs have to be saved
    import matplotlib; matplotlib.use('Agg') if not IN_COLAB else None
    import matplotlib.pyplot as plt
    from scipy.stats import binomtest
    from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, roc_auc_score,
                                 average_precision_score, matthews_corrcoef, cohen_kappa_score,
                                 balanced_accuracy_score, roc_curve, precision_recall_curve)
    from sklearn.preprocessing import label_binarize
    plt.rcParams.update({'font.size': 9, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.spines.top': False, 'axes.spines.right': False})
    NICE = {'cnn': 'CNN', 'cnn_lstm': 'CNN-LSTM', 'cnn_transformer': 'CNN-Transformer', 'cnn_mamba': 'CNN-Mamba',
            'resnet50': 'ResNet50', 'efficientnet_b0': 'EfficientNet-B0', 'convnext_tiny': 'ConvNeXt-T', 'swin_t': 'Swin-T',
            'mambavision_t': 'MambaVision-T', 'neurofuse': 'NeuroFuse (gated)', 'neurofuse_sum': 'NeuroFuse (sum)',
            'neurofuse_attn': 'NeuroFuse (attention only)', 'neurofuse_mamba': 'NeuroFuse (Mamba only)',
            'cnn_transformer_noaug': 'CNN-Transformer (no aug.)'}

    def onehot(y, C): return np.eye(C)[y]

    def ece(y, p, bins=15):
        conf, corr = p.max(1), (p.argmax(1) == y).astype(float); e = 0.0
        for lo in np.linspace(0, 1, bins + 1)[:-1]:
            m = (conf > lo) & (conf <= lo + 1 / bins)
            if m.any(): e += m.mean() * abs(corr[m].mean() - conf[m].mean())
        return e

    def metrics(y, p):
        C, yh = p.shape[1], p.argmax(1)
        cm = confusion_matrix(y, yh, labels=range(C))
        pr, rc, f1, _ = precision_recall_fscore_support(y, yh, labels=range(C), zero_division=0)
        tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm); spec = tn / (tn + cm.sum(0) - np.diag(cm))
        Y = onehot(y, C)
        try:
            auc = roc_auc_score(y, p[:, 1]) if C == 2 else roc_auc_score(y, p, multi_class='ovr', average='macro')
            ap = average_precision_score(Y, p, average='macro')
        except ValueError:
            auc = ap = float('nan')
        return dict(accuracy=(yh == y).mean(), balanced_accuracy=balanced_accuracy_score(y, yh),
                    macro_precision=pr.mean(), macro_recall=rc.mean(), macro_f1=f1.mean(), macro_specificity=spec.mean(),
                    mcc=matthews_corrcoef(y, yh), kappa=cohen_kappa_score(y, yh), roc_auc=auc, pr_auc=ap,
                    ece=ece(y, p), brier=((p - Y) ** 2).sum(1).mean())

    def load(task, model):
        runs = []
        for k in range(folds_needed(task, model)):
            f = OUT / 'runs' / task / model / f'fold{k}' / 'preds.npz'
            if run_current(f.parent):
                z = np.load(f, allow_pickle=True)
                runs.append((k, z, json.loads((f.parent / 'meta.json').read_text())))
        return runs

    per_fold, cv_rows, ens_rows, cls_rows, eff_rows, ENS, partial = [], [], [], [], [], {}, []
    rng = np.random.default_rng(CFG['seed'])
    for t in TASKS:
        classes = AUDIT[t]['classes']
        for m in models_for(t):
            runs = load(t, m)
            if not runs: continue
            if len(runs) < folds_needed(t, m): partial.append(f'{t}/{m} ({len(runs)} of {folds_needed(t, m)})')
            for k, z, meta in runs:
                per_fold.append(dict(task=t, model=m, fold=k, **metrics(z['test_y'], z['test_prob'])))
            yv = np.concatenate([z['val_y'] for _, z, _ in runs]); pv = np.concatenate([z['val_prob'] for _, z, _ in runs])
            cv_rows.append(dict(task=t, model=m, n=len(yv), **metrics(yv, pv)))
            y = runs[0][1]['test_y']; p = np.mean([z['test_prob'] for _, z, _ in runs], 0)
            ENS[(t, m)] = (y, p, runs[0][1]['test_path'])
            point = metrics(y, p); boot = {k: [] for k in ['accuracy', 'macro_f1', 'roc_auc']}
            for _ in range(CFG['n_boot']):
                ix = rng.integers(0, len(y), len(y))
                if len(np.unique(y[ix])) < p.shape[1]: continue
                mb = metrics(y[ix], p[ix])
                for k2 in boot: boot[k2].append(mb[k2])
            row = dict(task=t, model=m, n_folds=len(runs), n_test=len(y), **point)
            for k2, v in boot.items():
                row[f'{k2}_ci_low'], row[f'{k2}_ci_high'] = np.nanpercentile(v, [2.5, 97.5])
            ens_rows.append(row)
            yh = p.argmax(1); cm = confusion_matrix(y, yh, labels=range(len(classes)))
            pr, rc, f1, sup = precision_recall_fscore_support(y, yh, labels=range(len(classes)), zero_division=0)
            tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm); spec = tn / (tn + cm.sum(0) - np.diag(cm))
            for i, c in enumerate(classes):
                cls_rows.append(dict(task=t, model=m, cls=c, precision=pr[i], recall=rc[i], f1=f1[i], specificity=spec[i], support=int(sup[i])))
            eff_rows.append(dict(task=t, model=m, params_million=runs[0][2]['params_million'],
                                 train_minutes_per_fold=np.mean([r[2]['train_minutes'] for r in runs]),
                                 epochs_run_mean=np.mean([r[2]['epochs_run'] for r in runs]),
                                 infer_ms_per_image=np.mean([r[2]['infer_ms_per_image'] for r in runs]), device=runs[0][2]['device'],
                                 note='inference time includes image loading; see efficiency_model_only.csv'))

    if not per_fold: raise RuntimeError('no finished runs to evaluate yet')
    PF = pd.DataFrame(per_fold); PF.to_csv(OUT / 'tables' / 'test_metrics_per_fold.csv', index=False)
    num = [c for c in PF.columns if c not in ('task', 'model', 'fold')]
    agg = PF.groupby(['task', 'model'], sort=False)[num].agg(['mean', 'std']); agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    agg.reset_index().to_csv(OUT / 'tables' / 'test_metrics_mean_sd.csv', index=False)
    pd.DataFrame(cv_rows).to_csv(OUT / 'tables' / 'cv_out_of_fold_metrics.csv', index=False)
    ENSDF = pd.DataFrame(ens_rows); ENSDF.to_csv(OUT / 'tables' / 'test_metrics_ensemble_bootstrap_ci.csv', index=False)
    pd.DataFrame(cls_rows).to_csv(OUT / 'tables' / 'test_per_class_ensemble.csv', index=False)

    # --- Near-copy sensitivity: test images whose closest development image (by difference hash) lies within
    # thr of 256 bits are set aside, and the metrics are recomputed on the remaining "clean" test images.
    def hash_bits(hexes):
        return np.unpackbits(np.array([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in hexes]), axis=1).astype(np.float32)
    NEAR_T, NEAR_MAIN, near_rows, NEAREST = (5, 10, 20), 10, [], {}
    for t in [t for t in TASKS if not TASKS[t].get('naive_of')]:
        m_ = MAN[t]; te_, dv_ = m_[m_.split == 'test'], m_[m_.split == 'dev']
        q, r = hash_bits(te_.dhash), hash_bits(dv_.dhash); dmin = []
        for i in range(0, len(q), 512):
            dmin.append((q[i:i + 512].sum(1, keepdims=True) + r.sum(1)[None] - 2 * q[i:i + 512] @ r.T).min(1))
        NEAREST[t] = dict(zip(te_.path.values, np.concatenate(dmin).astype(int)))
        pd.DataFrame(dict(test=list(NEAREST[t]), hash_distance=list(NEAREST[t].values()))).to_csv(
            OUT / 'tables' / f'nearest_dev_distance_{t}.csv', index=False)
    for (t, m), (y, p, paths) in ENS.items():
        if t not in NEAREST: continue
        d = np.array([NEAREST[t][x] for x in paths])
        for thr in NEAR_T:
            keep = d > thr
            if keep.sum() < 20 or len(np.unique(y[keep])) < p.shape[1]:
                near_rows.append(dict(task=t, model=m, threshold_bits=thr, n_removed=int((~keep).sum()), n_clean=int(keep.sum()))); continue
            row = dict(task=t, model=m, threshold_bits=thr, n_removed=int((~keep).sum()), n_clean=int(keep.sum()),
                       accuracy_on_removed=float((p[~keep].argmax(1) == y[~keep]).mean()) if (~keep).any() else float('nan'),
                       **metrics(y[keep], p[keep]))
            if thr == NEAR_MAIN:
                bs = []
                for _ in range(CFG['n_boot']):
                    ix = rng.choice(np.where(keep)[0], keep.sum())
                    if len(np.unique(y[ix])) == p.shape[1]: bs.append((p[ix].argmax(1) == y[ix]).mean())
                row['accuracy_ci_low'], row['accuracy_ci_high'] = np.percentile(bs, [2.5, 97.5])
            near_rows.append(row)
    NEAR = pd.DataFrame(near_rows); NEAR.to_csv(OUT / 'tables' / 'test_metrics_clean_subset.csv', index=False)
    if len(NEAR):
        show = NEAR[NEAR.threshold_bits == NEAR_MAIN]
        print(f'\nTest images with a development image within {NEAR_MAIN}/256 hash bits set aside (clean test subset):')
        print(show[[c for c in ['task', 'model', 'n_removed', 'n_clean', 'accuracy', 'accuracy_ci_low', 'accuracy_ci_high',
                                'balanced_accuracy', 'macro_f1', 'accuracy_on_removed'] if c in show]].round(4).to_string(index=False))

    # --- Subject-level results: the slice probabilities of each patient or scan are averaged.
    subj_rows = []
    for (t, m), (y, p, paths) in ENS.items():
        if t not in TASKS or TASKS[t].get('naive_of') or AUDIT[t]['group_rule'] in ('perceptual_hash', 'none'): continue
        g = MAN[t].set_index('path').loc[list(paths), 'group'].values
        df_ = pd.DataFrame(p); df_['y'] = y; df_['g'] = g
        agg = df_.groupby('g').agg({**{c: 'mean' for c in range(p.shape[1])}, 'y': 'first'})
        ps, ys = agg[list(range(p.shape[1]))].values, agg.y.values
        subj_rows.append(dict(task=t, model=m, n_subjects=len(ys), **metrics(ys, ps)))
    SUBJ = pd.DataFrame(subj_rows); SUBJ.to_csv(OUT / 'tables' / 'test_metrics_subject_level.csv', index=False)
    if len(SUBJ):
        print('\nSubject-level test results (slice probabilities averaged per patient or scan):')
        print(SUBJ[['task', 'model', 'n_subjects', 'accuracy', 'balanced_accuracy', 'macro_f1', 'roc_auc']].round(4).to_string(index=False))
    pd.DataFrame(eff_rows).to_csv(OUT / 'tables' / 'efficiency.csv', index=False)

    # exact McNemar test for every pair of models on the same test images, Holm-corrected within task
    mc = []
    for t in TASKS:
        ms = [m for m in MODELS if (t, m) in ENS]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                (y, pa, _), (_, pb, _) = ENS[(t, ms[i])], ENS[(t, ms[j])]
                a, b = pa.argmax(1) == y, pb.argmax(1) == y
                n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
                pval = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                mc.append(dict(task=t, model_a=ms[i], model_b=ms[j], a_right_b_wrong=n10, a_wrong_b_right=n01, p_value=pval))
    MC = pd.DataFrame(mc)
    if len(MC):
        MC['p_holm'] = np.nan
        for t, g in MC.groupby('task'):
            order = g.p_value.sort_values().index; k = len(order); run = 0.0
            for r, ix in enumerate(order):
                run = max(run, min(1.0, (k - r) * MC.loc[ix, 'p_value'])); MC.loc[ix, 'p_holm'] = run
    MC.to_csv(OUT / 'tables' / 'mcnemar_pairwise.csv', index=False)

    if partial:
        print('\nNOT YET COMPLETE (results below use the finished folds only):', ', '.join(partial))
    show = ENSDF[['task', 'model', 'n_folds', 'n_test', 'accuracy', 'accuracy_ci_low', 'accuracy_ci_high', 'macro_f1', 'roc_auc', 'ece']].copy()
    print("\nHeld-out test set, ensemble of the finished folds (95% bootstrap interval for accuracy):")
    print(show.round(4).to_string(index=False))

    # ---------- figures ----------
    for t in TASKS:
        classes = AUDIT[t]['classes']; C = len(classes); ms = [m for m in MODELS if (t, m) in ENS]
        if not ms: continue
        short = [c.replace('_', ' ') for c in classes]
        # confusion matrices
        cols = min(4, len(ms)); rows_ = math.ceil(len(ms) / cols)
        fig, ax = plt.subplots(rows_, cols, figsize=(3.6 * cols, 3.3 * rows_), squeeze=False)
        for a in ax.flat: a.axis('off')
        for a, m in zip(ax.flat, ms):
            y, p, _ = ENS[(t, m)]; cm = confusion_matrix(y, p.argmax(1), labels=range(C)); a.axis('on')
            a.imshow(cm, cmap='Blues'); a.set_title(f'{NICE[m]}  (n={len(y)})', fontsize=9)
            a.set_xticks(range(C)); a.set_yticks(range(C)); a.set_xticklabels(short, rotation=40, ha='right', fontsize=7); a.set_yticklabels(short, fontsize=7)
            for i in range(C):
                for j in range(C):
                    a.text(j, i, cm[i, j], ha='center', va='center', fontsize=8, color='white' if cm[i, j] > cm.max() / 2 else 'black')
            a.set_xlabel('Predicted'); a.set_ylabel('True')
        fig.tight_layout(); fig.savefig(OUT / 'figures' / f'{t}_confusion_matrices.png'); plt.close(fig)
        # ROC, PR (micro-averaged over classes) and reliability
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
        for m in ms:
            y, p, _ = ENS[(t, m)]; Y = onehot(y, C)
            fpr, tpr, _ = roc_curve(Y.ravel(), p.ravel()); ax[0].plot(fpr, tpr, lw=1.3, label=NICE[m])
            pr_, rc_, _ = precision_recall_curve(Y.ravel(), p.ravel()); ax[1].plot(rc_, pr_, lw=1.3, label=NICE[m])
            conf, corr = p.max(1), (p.argmax(1) == y); xs, ys = [], []
            for lo in np.linspace(0, 1, 11)[:-1]:
                mk = (conf > lo) & (conf <= lo + 0.1)
                if mk.sum() >= 5: xs.append(conf[mk].mean()); ys.append(corr[mk].mean())
            ax[2].plot(xs, ys, marker='o', ms=3, lw=1.2, label=NICE[m])
        ax[0].plot([0, 1], [0, 1], 'k--', lw=0.7); ax[0].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC (micro-average)', xlim=(0, 1), ylim=(0, 1.01))
        ax[1].set(xlabel='Recall', ylabel='Precision', title='Precision-recall (micro-average)', xlim=(0, 1), ylim=(0, 1.01))
        ax[2].plot([0, 1], [0, 1], 'k--', lw=0.7); ax[2].set(xlabel='Mean predicted confidence', ylabel='Observed accuracy', title='Reliability', xlim=(0, 1), ylim=(0, 1.01))
        ax[0].legend(fontsize=7, loc='lower right'); fig.tight_layout(); fig.savefig(OUT / 'figures' / f'{t}_roc_pr_reliability.png'); plt.close(fig)
        # per-class ROC of the proposed model
        if (t, PROPOSED) in ENS:
            y, p, _ = ENS[(t, PROPOSED)]; fig, a = plt.subplots(figsize=(4.2, 3.8))
            for i in (range(C) if C > 2 else [1]):
                fpr, tpr, _ = roc_curve((y == i).astype(int), p[:, i]); a.plot(fpr, tpr, lw=1.3, label=f'{short[i]} (AUC {roc_auc_score((y == i).astype(int), p[:, i]):.3f})')
            a.plot([0, 1], [0, 1], 'k--', lw=0.7); a.set(xlabel='False positive rate', ylabel='True positive rate', title=f'{NICE[PROPOSED]}: one-vs-rest ROC'); a.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(OUT / 'figures' / f'{t}_roc_per_class_proposed.png'); plt.close(fig)
        # training curves, fold 0
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for m in ms:
            f = OUT / 'runs' / t / m / 'fold0' / 'history.csv'
            if f.exists():
                h = pd.read_csv(f); ax[0].plot(h.epoch, h.val_loss, lw=1.2, label=NICE[m]); ax[1].plot(h.epoch, h.val_macro_f1, lw=1.2, label=NICE[m])
        ax[0].set(xlabel='Epoch', ylabel='Validation loss'); ax[1].set(xlabel='Epoch', ylabel='Validation macro-F1'); ax[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(OUT / 'figures' / f'{t}_training_curves_fold0.png'); plt.close(fig)
    print('Tables and figures written to', OUT)
except Exception:
    import traceback; traceback.print_exc()
    print('NOTE: this cell stopped early (see the message above). The training results are unaffected. Send this output back.')

# %% [markdown]
# ## 7. Grad-CAM on held-out test images
#
# Gradient-weighted class activation maps from the last convolutional feature map, computed with
# the fold-0 weights of the proposed model, the CNN-Transformer, ConvNeXt-T and ResNet50.

# %%
try:      # a problem in this cell must not stop the notebook: the trained runs have to be saved
    def grad_cam(model, layer, x, cls):
        store = {}
        def keep(m, i, o):
            o.retain_grad(); store['a'] = o
        h = layer.register_forward_hook(keep)
        model.zero_grad(); out = model(x); out[0, cls].backward()
        h.remove()
        a, g = store['a'], store['a'].grad
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
        cam = cam - cam.min(); return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()

    for t in [t for t in TASKS if not TASKS[t].get('naive_of')]:
        classes = AUDIT[t]['classes']; C = len(classes); picks = {}
        for m in [PROPOSED, 'cnn_transformer', 'convnext_tiny', 'resnet50']:
            ck = OUT / 'runs' / t / m / 'fold0' / 'best.pt'
            if not ck.exists() or (t, m) not in ENS: continue
            model = build_model(m, C); model.load_state_dict(torch.load(ck, map_location='cpu')); model.to(DEV).eval()
            layer = {PROPOSED: lambda: model.trunk, 'cnn_transformer': lambda: model.backbone.blocks[-1][-2],
                     'convnext_tiny': lambda: model.features[-1], 'resnet50': lambda: model.layer4[-1]}[m]()
            y, p, paths = ENS[(t, m)]
            if not picks:      # same images for both models: per class, two correct and one error if any
                r = np.random.default_rng(0)
                for c in range(C):
                    ok = np.where((y == c) & (p.argmax(1) == c))[0]; er = np.where((y == c) & (p.argmax(1) != c))[0]
                    picks[c] = list(r.choice(ok, min(2, len(ok)), replace=False)) + list(r.choice(er, min(1, len(er)), replace=False))
            n = max(len(v) for v in picks.values())
            fig, ax = plt.subplots(C, 2 * n, figsize=(2.1 * 2 * n, 2.2 * C), squeeze=False)
            for a in ax.flat: a.axis('off')
            tf = make_tf(False)
            for c in range(C):
                for j, ix in enumerate(picks[c]):
                    with Image.open(DATA / paths[ix]) as im: im = im.convert('RGB').resize((CFG['img'], CFG['img']))
                    x = tf(im).unsqueeze(0).to(DEV)
                    with torch.enable_grad():
                        pr_ = F.softmax(model(x), 1)[0].detach().cpu().numpy(); pc = int(pr_.argmax())
                        cam = grad_cam(model, layer, x, pc)
                    ax[c, 2 * j].imshow(im); ax[c, 2 * j].set_title(f'true: {classes[c]}'.replace('_', ' '), fontsize=7)
                    ax[c, 2 * j + 1].imshow(im); ax[c, 2 * j + 1].imshow(cam, cmap='jet', alpha=0.4)
                    ax[c, 2 * j + 1].set_title(f'pred: {classes[pc]} ({pr_[pc]:.2f})'.replace('_', ' '), fontsize=7, color='black' if pc == c else 'crimson')
            fig.suptitle(f'{t}: Grad-CAM, {NICE[m]} (fold 0)', fontsize=9); fig.tight_layout()
            fig.savefig(OUT / 'figures' / f'{t}_gradcam_{m}.png'); plt.close(fig)
            del model
    print('Grad-CAM figures written.')
except Exception:
    import traceback; traceback.print_exc()
    print('NOTE: this cell stopped early (see the message above). The training results are unaffected. Send this output back.')

# %% [markdown]
# ## 7b. Examples of leakage found by the audit (figure for the Introduction)
#
# Pairs of a test image and its closest training image, by perceptual hash: tumor test images with an
# identical copy in the training folder (removed by the audit), tumor test images with a near copy that
# remains in the development pool, and Kaggle Alzheimer's test images beside their nearest training image.

# %%
try:
    f_fig = OUT / 'figures' / 'leakage_examples.png'
    if not f_fig.exists() and all(t in TASKS for t in ['tumor', 'alzheimer']):
        def bits(hexes): return np.unpackbits(np.array([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in hexes]), axis=1).astype(np.float32)
        def nearest(q, r):
            out_j, out_d = [], []
            for i in range(0, len(q), 512):
                d = q[i:i + 512].sum(1, keepdims=True) + r.sum(1)[None] - 2 * q[i:i + 512] @ r.T
                out_j.append(d.argmin(1)); out_d.append(d.min(1))
            return np.concatenate(out_j), np.concatenate(out_d).astype(int)
        rng_ = np.random.default_rng(0); pairs = []
        # tumor: copies in the training folder that the audit removed (identical hash, not in the manifest)
        mt = MAN['tumor']; te = mt[mt.split == 'test']; kept = set(mt.path)
        raw = [p for p in sorted((DATA / 'tumor').rglob('*')) if p.suffix.lower() in IMG_EXT
               and not any(s_.lower() in TEST_DIRS for s_ in p.relative_to(DATA / 'tumor').parts[:-1])
               and str(p.relative_to(DATA)) not in kept]
        hx = {}
        for p in raw:
            with Image.open(p) as im: hx[str(p.relative_to(DATA))] = dhash(im)
        th = dict(zip(te.dhash, zip(te.path, te.label)))
        same = [(th[h][0], th[h][1], q, canon(Path(q).parent.name), 0) for q, h in hx.items() if h in th]
        for k in rng_.choice(len(same), min(3, len(same)), replace=False): pairs.append(('Tumor, removed copy',) + same[k])
        # tumor and Alzheimer's: nearest development image of each test image (still in the pool)
        for t, lab, lo, hi in [('tumor', 'Tumor, near copy kept', 1, 10), ('alzheimer', "Alzheimer's, nearest", 0, 10)]:
            m_ = MAN[t]; te_, dv_ = m_[m_.split == 'test'], m_[m_.split == 'dev']
            j, d = nearest(bits(te_.dhash), bits(dv_.dhash))
            ok = np.where((d >= lo) & (d <= hi))[0]
            pd.DataFrame(dict(test=te_.path.values, test_label=te_.label.values, nearest_dev=dv_.path.values[j],
                              nearest_label=dv_.label.values[j], hash_distance=d)).to_csv(OUT / 'tables' / f'nearest_dev_{t}.csv', index=False)
            for k in rng_.choice(ok, min(3, len(ok)), replace=False):
                pairs.append((lab, te_.path.values[k], te_.label.values[k], dv_.path.values[j[k]], dv_.label.values[j[k]], int(d[k])))
        pd.DataFrame(pairs, columns=['kind', 'test', 'test_label', 'train', 'train_label', 'hash_distance']).to_csv(
            OUT / 'tables' / 'leakage_examples.csv', index=False)
        cols = 3; rows_ = math.ceil(len(pairs) / cols)
        wr = ([1, 1, 0.22] * cols)[:-1]                    # two images per pair, a narrow gap between pairs
        fig, ax = plt.subplots(rows_, len(wr), figsize=(7.2, 1.55 * rows_ + 0.2), squeeze=False,
                               gridspec_kw=dict(width_ratios=wr, wspace=0.04, hspace=0.5))
        for a in ax.flat: a.axis('off')
        for i, (kind, tp, tl, rp, rl, d) in enumerate(pairs):
            r_, c_ = divmod(i, cols)
            for k, (p, l, who) in enumerate([(tp, tl, 'test'), (rp, rl, 'training')]):
                a = ax[r_, 3 * c_ + k]
                with Image.open(DATA / p) as im: a.imshow(im.convert('L').resize((224, 224)), cmap='gray')
                a.set_title(who, fontsize=6.5, pad=2)
            ax[r_, 3 * c_].text(0, -0.08, f"{kind}, distance {d}/256\nclass: {tl.replace('_', ' ')} / {rl.replace('_', ' ')}",
                                transform=ax[r_, 3 * c_].transAxes, fontsize=6.3, va='top', linespacing=1.3)
        fig.savefig(f_fig, dpi=300, bbox_inches='tight'); plt.close(fig)
        print('Leakage examples written:', len(pairs), 'pairs')
except Exception:
    import traceback; traceback.print_exc()
    print('NOTE: this cell stopped early (see the message above). The training results are unaffected. Send this output back.')

# %% [markdown]
# ## 7c. Sample images (Figure 3a)
#
# One held-out test image per class for each dataset, picked at random with a fixed seed.

# %%
try:
    f_fig = OUT / 'figures' / 'fig3a_sample_images.png'
    NAMES = {'tumor': 'Brain tumor MRI', 'alzheimer': "Alzheimer's MRI (Kaggle)", 'oasis': 'OASIS-1',
             'stroke': 'Stroke CT', 'tumor_figshare': 'Figshare tumor MRI'}
    tasks_ = [t for t in NAMES if t in TASKS]
    if tasks_ and not f_fig.exists():
        ncol = max(len(AUDIT[t]['classes']) for t in tasks_)
        fig, ax = plt.subplots(len(tasks_), ncol, figsize=(1.8 * ncol, 2.0 * len(tasks_)), squeeze=False)
        picked = []
        for r, t in enumerate(tasks_):
            df_, classes = MAN[t], AUDIT[t]['classes']
            for c in range(ncol):
                a = ax[r, c]; a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values(): sp.set_visible(False)
                if c >= len(classes): continue
                row = df_[(df_.label == classes[c]) & (df_.split == 'test')].sample(1, random_state=7).iloc[0]
                with Image.open(DATA / row.path) as im: a.imshow(im.convert('L'), cmap='gray')
                a.set_title(classes[c].replace('_', ' '), fontsize=8)
                picked.append(dict(dataset=t, cls=classes[c], path=row.path))
            ax[r, 0].set_ylabel(NAMES[t], fontsize=8, fontweight='bold')
        fig.tight_layout(); fig.savefig(f_fig, dpi=300, bbox_inches='tight'); plt.close(fig)
        pd.DataFrame(picked).to_csv(OUT / 'tables' / 'fig3a_sample_images.csv', index=False)
        print('Sample images written.')
except Exception:
    import traceback; traceback.print_exc()
    print('NOTE: this cell stopped early (see the message above). The training results are unaffected. Send this output back.')

# %% [markdown]
# ## 8. Model cost and gate analysis
#
# Parameters, FLOPs and GPU latency of every model, measured on fixed random inputs so that image loading
# does not count. Then the gate of NeuroFuse on the test images: the share given to the attention branch
# (1) versus the Mamba branch (0), per class and per image position.

# %%
try:
    from torch.utils.flop_counter import FlopCounterMode
    f_eff = OUT / 'tables' / 'efficiency_model_only.csv'
    rows = pd.read_csv(f_eff).to_dict('records') if f_eff.exists() else []
    have = {r['model'] for r in rows}
    S = CFG['img']
    if DEV == 'cuda' and hours_used() < 11.3:
        for m in MODELS:
            if m in have: continue
            model = build_model(m, 4).to(DEV).eval()
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                model(torch.randn(1, 3, S, S, device=DEV))
            flops = fc.get_total_flops()
            res = {}
            for bs in (1, 32):
                x = torch.randn(bs, 3, S, S, device=DEV)
                with torch.no_grad(), torch.autocast('cuda'):
                    for _ in range(10): model(x)
                    torch.cuda.synchronize(); t0 = time.time()
                    for _ in range(30): model(x)
                    torch.cuda.synchronize()
                res[bs] = (time.time() - t0) / 30 * 1000
            rows.append(dict(model=m, params_million=sum(p.numel() for p in model.parameters()) / 1e6,
                             gflops=flops / 1e9, gmacs=flops / 2e9, latency_ms_batch1=res[1],
                             ms_per_image_batch32=res[32] / 32, images_per_second_batch32=32000 / res[32],
                             gpu=torch.cuda.get_device_name(0)))
            del model; torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(f_eff, index=False)
        print(pd.DataFrame(rows).round(3).to_string(index=False))

    for t in [t for t in TASKS if not TASKS[t].get('naive_of')]:
        ck = OUT / 'runs' / t / PROPOSED / 'fold0' / 'best.pt'
        if not ck.exists() or (OUT / 'tables' / f'gate_{t}.csv').exists(): continue
        classes = AUDIT[t]['classes']; C = len(classes)
        model = build_model(PROPOSED, C); model.load_state_dict(torch.load(ck, map_location='cpu')); model.to(DEV).eval()
        store = []
        hk = model.gate.register_forward_hook(lambda mod, i, o: store.append(torch.sigmoid(o.float()).mean(-1).cpu()))
        te = MAN[t][MAN[t].split == 'test']; pred = []
        with torch.no_grad(), torch.autocast(DEV, enabled=DEV == 'cuda'):
            for x, _ in DataLoader(ImgDS(te, make_tf(False)), batch_size=64, num_workers=CFG['workers']):
                pred.append(model(x.to(DEV)).float().argmax(1).cpu())
        hk.remove(); G = torch.cat(store).numpy(); pred = torch.cat(pred).numpy(); y = te.y.values
        side = int(round(G.shape[1] ** 0.5))
        per_img = pd.DataFrame(dict(path=te.path.values, y=y, pred=pred, gate_attention_share=G.mean(1)))
        per_img.to_csv(OUT / 'tables' / f'gate_{t}_per_image.csv', index=False)
        summ = []
        for c in range(C):
            for name_, mk in [('all', y == c), ('correct', (y == c) & (pred == c)), ('wrong', (y == c) & (pred != c))]:
                if mk.sum(): summ.append(dict(task=t, cls=classes[c], subset=name_, n=int(mk.sum()),
                                              mean=float(G[mk].mean()), sd=float(G[mk].mean(1).std())))
        pd.DataFrame(summ).to_csv(OUT / 'tables' / f'gate_{t}.csv', index=False)
        fig, ax = plt.subplots(1, C, figsize=(2.6 * C + 0.8, 2.6), squeeze=False)
        for c in range(C):
            im_ = ax[0, c].imshow(G[y == c].mean(0).reshape(side, side), cmap='viridis', vmin=0, vmax=1)
            ax[0, c].set_title(classes[c].replace('_', ' '), fontsize=8); ax[0, c].axis('off')
        fig.colorbar(im_, ax=ax[0, :].tolist(), shrink=0.8, label='share to attention branch')
        fig.suptitle(f'{t}: NeuroFuse gate, mean over test images', fontsize=9)
        fig.savefig(OUT / 'figures' / f'{t}_gate_maps.png', bbox_inches='tight'); plt.close(fig)
        del model
    print('Model cost and gate analysis written.')
except Exception:
    import traceback; traceback.print_exc()
    print('NOTE: this cell stopped early (see the message above). The training results are unaffected. Send this output back.')

# %% [markdown]
# ## 8b. External test on CQ500 (head CT, New Delhi)
#
# The stroke models of all three folds are applied, without any retraining, to CQ500 (Chilamkurthy et al.,
# Lancet 2018; CC BY-NC-SA 4.0). Labels come from the majority vote of three radiologists. Positive scans
# have intracranial haemorrhage; negative scans have no haemorrhage, fracture, mass effect or midline shift.
# Scans with other findings are left out of the main analysis and kept in a secondary one.
# The Kaggle stroke class mixes ischaemic and haemorrhagic stroke, so this is a partial external test.
#
# Input: attach the Kaggle dataset `crawford/qureai-headct` (or any copy holding the CQ500 DICOM folders
# or the qct*.zip archives, plus reads.csv). Nothing has to be unpacked by hand.

# %%
try:
    import io, glob
    # Decoders must be installed BEFORE pydicom is first imported: pydicom checks for its plugins at import
    # time, so installing them afterwards has no effect (this is why 150 JPEG Lossless scans failed in v9.1).
    for pkg in ('pydicom', 'pylibjpeg', 'pylibjpeg-libjpeg', 'pylibjpeg-openjpeg', 'python-gdcm', 'SimpleITK'):
        r_ = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=False, capture_output=True, text=True, timeout=900)
        if r_.returncode: print(f'NOTE: pip could not install {pkg}: {r_.stderr.strip()[-200:]}')
    import importlib; importlib.invalidate_caches()
    import pydicom
    try:
        import SimpleITK as sitk                                  # second decoder (GDCM inside), used if pydicom fails
    except Exception:
        sitk = None
    try:
        from pydicom.pixels import get_decoder
        from pydicom.uid import JPEGLosslessSV1
        jl_ok = get_decoder(JPEGLosslessSV1).is_available
    except Exception:
        jl_ok = 'unknown'
    print('pydicom', pydicom.__version__, '| JPEG Lossless decoder available:', jl_ok, '| SimpleITK:', sitk is not None)
    CQ_CONV = 3                       # v9.2: decoders installed before pydicom import, SimpleITK fallback
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score

    CQ_DIR = DATA / 'cq500'
    f_cq_man = OUT / 'manifests' / 'cq500_external.csv'
    PAT = re.compile(r'CQ500[-_ ]?CT[-_ ]?(\d+)', re.I)

    # ---- 1. find reads.csv and the scans among the inputs ----
    roots = [p for p in input_dirs(4) if re.search(r'cq500|qure|head.?ct', p.name, re.I)]
    roots = [p for p in roots if not any(q != p and q in p.parents for q in roots)] or input_dirs(2)
    reads_f = None
    for r in roots:
        for f in list(r.rglob('*.csv'))[:50]:
            try:
                head = pd.read_csv(f, nrows=2)
                if any(re.fullmatch(r'R1:ICH', c, re.I) for c in head.columns): reads_f = f; break
            except Exception: pass
        if reads_f: break

    def scan_dirs_in(base):
        """Patient folders (named like 'CQ500CT12 CQ500CT12') below base."""
        out = {}
        for d in base.rglob('*'):
            if d.is_dir() and PAT.search(d.name) and not PAT.search(d.parent.name):
                out.setdefault(int(PAT.search(d.name).group(1)), d)
        return out

    def series_candidates(pdir):
        """All series folders of a scan, best first: slice thickness near 5 mm, 'plain' preferred,
        'thin' penalised, bone-kernel series kept only as a last resort."""
        files = [f for f in pdir.rglob('*') if f.is_file() and f.suffix.lower() not in ('.txt', '.csv', '.json', '.xml', '.jpg', '.png')]
        by = {}
        for f in files: by.setdefault(f.parent, []).append(f)
        cands = []
        for sd, fs in by.items():
            if len(fs) < 10: continue
            fs = sorted(fs); th, ts = None, ''
            for f in fs[:5]:                                   # first readable header
                try:
                    h = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
                    th = float(getattr(h, 'SliceThickness', 0) or 0)
                    ts = str(getattr(getattr(h, 'file_meta', None), 'TransferSyntaxUID', ''))
                    break
                except Exception:
                    continue
            if th is None: continue
            nm = sd.name.lower(); bone = 'bone' in nm
            score = abs(th - 5) + (0 if 'plain' in nm else 0.5) + (1 if 'thin' in nm else 0) + (100 if bone else 0)
            cands.append((score, sd, fs, th, ts, bone))
        return sorted(cands, key=lambda c: c[0])

    def to_png(files, pid, label):
        """Returns (png paths, number of slices decoded, first error message)."""
        sl, err = [], ''
        for f in files:
            try:
                d = pydicom.dcmread(str(f), force=True)
                if not hasattr(d, 'PixelData'): continue
                try:
                    hu = d.pixel_array.astype(np.float32) * float(getattr(d, 'RescaleSlope', 1) or 1) + float(getattr(d, 'RescaleIntercept', 0) or 0)
                except Exception:
                    if sitk is None: raise
                    hu = sitk.GetArrayFromImage(sitk.ReadImage(str(f))).astype(np.float32).squeeze()   # SimpleITK already applies the rescale
                if hu.ndim != 2: continue
                z = float(d.ImagePositionPatient[2]) if 'ImagePositionPatient' in d else float(getattr(d, 'InstanceNumber', 0) or 0)
                sl.append((z, hu))
            except Exception as e:
                err = err or f'{type(e).__name__}: {str(e)[:120]}'
        if len(sl) < 10: return [], len(sl), err
        sl.sort(key=lambda a: a[0]); n = len(sl)
        keep = sl[int(0.2 * n): int(0.8 * n)]                      # central 60 % of the slices, as for the Kaggle stroke scans
        out = []
        for k, (_, hu) in enumerate(keep):
            img = np.clip((hu - (40 - 80 / 2)) / 80, 0, 1) * 255   # brain window: width 80, level 40 HU
            rel = Path('cq500') / label / f'CQ500CT{pid}__{k:03d}.png'
            (DATA / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img.astype(np.uint8)).save(DATA / rel)
            out.append(str(rel))
        return out, n, err

    if reads_f is None:
        print('NOTE: CQ500 was not found among the inputs (no reads.csv with R1:ICH columns). '
              'Attach the Kaggle dataset crawford/qureai-headct and run again. This step is skipped.')
    else:
        print('CQ500 reads:', reads_f)
        R = pd.read_csv(reads_f)
        R['pid'] = R.iloc[:, 0].astype(str).str.extract(r'(\d+)\s*$')[0].astype(int)
        def vote(col):
            cs = [c for c in R.columns if re.fullmatch(rf'R[123]:{col}', c, re.I)]
            return (R[cs].fillna(0).astype(float).mean(axis=1) > 0.5) if cs else pd.Series(False, index=R.index)
        ich = vote('ICH')
        other = vote('Fracture') | vote('CalvarialFracture') | vote('OtherFracture') | vote('MassEffect') | vote('MidlineShift')
        R['label'] = np.where(ich, 'ich', np.where(other, 'other_finding', 'normal'))
        print('Reader-majority labels:', R.label.value_counts().to_dict())

        # ---- 2. DICOM to PNG (once; the result is saved with the outputs) ----
        if f_cq_man.exists():
            CQ = pd.read_csv(f_cq_man)
            if not (DATA / CQ.path.iloc[0]).exists() or CQ.get('conv_version', pd.Series([1])).iloc[0] != CQ_CONV:
                CQ = None                              # PNGs live in /tmp, or an older conversion: rebuild
        else:
            CQ = None
        if CQ is None:
            t0 = time.time(); rows = []; skipped = []
            shutil.rmtree(DATA / 'cq500', ignore_errors=True)
            (OUT / 'tables' / 'external_cq500_slice_prob.csv').unlink(missing_ok=True)   # old probabilities are stale
            want = dict(zip(R.pid, R.label))
            dirs = {}
            for r in roots: dirs.update({k: v for k, v in scan_dirs_in(r).items() if k not in dirs})
            zips = sorted({z for r in roots for z in r.rglob('*.zip') if re.search(r'qct\d+', z.name, re.I)})
            print(f'{len(dirs)} unpacked scan folders and {len(zips)} zip archives found')
            def handle(pdir, pid):
                cands = series_candidates(pdir)
                if not cands:
                    skipped.append(dict(pid=pid, label=want[pid], reason='no readable series with 10 or more files',
                                        n_series=0, error='', transfer_syntax='')); return
                tried = []
                for _, sd, files, th, ts, bone in cands:
                    pngs, n_ok, err = to_png(files, pid, want[pid])
                    if pngs:
                        for pth in pngs:
                            rows.append(dict(path=pth, pid=pid, label=want[pid], series=sd.name, thickness=th,
                                             bone_kernel=bone, fallback_rank=len(tried), transfer_syntax=ts, conv_version=CQ_CONV))
                        return
                    tried.append((sd.name, n_ok, err, ts))
                skipped.append(dict(pid=pid, label=want[pid], reason='no series could be decoded', n_series=len(cands),
                                    error=tried[0][2], transfer_syntax=tried[0][3],
                                    tried='; '.join(f'{a} ({b} slices)' for a, b, _, _ in tried)))
            for pid, d in sorted(dirs.items()):
                if pid in want: handle(d, pid)
            done = {r_['pid'] for r_ in rows}
            for zf in zips:                                       # archives are unpacked one at a time in /tmp
                tmp = Path('/tmp/cq500_unzip'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
                with zipfile.ZipFile(zf) as z: z.extractall(tmp)
                for pid, d in sorted(scan_dirs_in(tmp).items()):
                    if pid in want and pid not in done: handle(d, pid); done.add(pid)
                shutil.rmtree(tmp, ignore_errors=True)
            for pid, lab in want.items():
                if pid not in dirs and pid not in done:
                    skipped.append(dict(pid=pid, label=lab, reason='scan folder not in the attached copy',
                                        n_series=0, error='', transfer_syntax=''))
            SK = pd.DataFrame(skipped, columns=['pid', 'label', 'reason', 'n_series', 'error', 'transfer_syntax', 'tried'])
            SK.to_csv(OUT / 'tables' / 'cq500_skipped.csv', index=False)
            if len(SK):
                print('CQ500 scans not used, by reason and label:')
                print(SK.groupby(['reason', 'label']).size().to_string())
                if SK.error.astype(str).str.len().gt(0).any():
                    print('Most common decoding errors:'); print(SK.error[SK.error.astype(str).str.len() > 0].value_counts().head(5).to_string())
            CQ = pd.DataFrame(rows)
            if CQ.empty: raise RuntimeError('no CQ500 scan could be read')
            print(f'Scans that needed a fallback series: {CQ[CQ.fallback_rank > 0].pid.nunique()}; '
                  f'scans using a bone-kernel series: {CQ[CQ.bone_kernel].pid.nunique()}')
            CQ.to_csv(f_cq_man, index=False)
            print(f'CQ500: {CQ.pid.nunique()} scans, {len(CQ)} slices written in {(time.time() - t0) / 60:.1f} min')
        print('Scans per label:', CQ.groupby('label').pid.nunique().to_dict())

        # ---- 3. near-copy check against the Kaggle stroke images ----
        man_s = MAN['stroke']
        def bits(hexes):
            return np.unpackbits(np.array([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in hexes]), axis=1).astype(np.float32)
        hq = bits([dhash(Image.open(DATA / p_)) for p_ in CQ.path]); hs = bits(man_s.dhash)
        dmin = np.full(len(hq), 256.0)
        for i in range(0, len(hq), 2000):
            a = hq[i:i + 2000]
            dmin[i:i + 2000] = (a.sum(1, keepdims=True) + hs.sum(1) - 2 * a @ hs.T).min(1)
        print(f'CQ500 slices within 10 bits of a Kaggle stroke image: {(dmin <= 10).sum()} of {len(dmin)}')
        CQ['nearest_kaggle_stroke_bits'] = dmin

        # ---- 4. inference with every fold of every main model ----
        cls_s = AUDIT['stroke']['classes']
        pos = next(i for i, c in enumerate(cls_s) if re.search(r'stroke|hem|haem|bleed', c, re.I))
        CQ['y'] = (CQ.label == 'ich').astype(int)
        f_prob = OUT / 'tables' / 'external_cq500_slice_prob.csv'
        P = pd.read_csv(f_prob) if f_prob.exists() else CQ[['path', 'pid', 'label']].copy()
        if 'bone_kernel' in CQ.columns: P['bone_kernel'] = P.path.map(dict(zip(CQ.path, CQ.bone_kernel))).fillna(False).astype(bool)
        for m in MAIN_MODELS:
            if m in P.columns: continue
            cks = [OUT / 'runs' / 'stroke' / m / f'fold{k}' / 'best.pt' for k in range(MAIN_FOLDS['stroke'])]
            cks = [c for c in cks if c.exists()]
            if not cks or hours_used() > HARD_H: continue
            probs = []
            for c in cks:
                model = build_model(m, len(cls_s)); model.load_state_dict(torch.load(c, map_location='cpu')); model.to(DEV)
                probs.append(predict(model, CQ)[0][:, pos]); del model
            P[m] = np.mean(probs, 0); P[f'{m}_n_folds'] = len(cks)
            P.to_csv(f_prob, index=False)
            if DEV == 'cuda': torch.cuda.empty_cache()

        # ---- 5. scan-level metrics ----
        rng = np.random.default_rng(CFG['seed']); ext = []
        def scan_metrics(y, s):
            yh = (s >= 0.5).astype(int)
            return dict(auc=roc_auc_score(y, s), sensitivity=yh[y == 1].mean(), specificity=1 - yh[y == 0].mean(),
                        balanced_accuracy=balanced_accuracy_score(y, yh))
        subsets = [('ich_vs_normal', ['ich', 'normal'], False), ('ich_vs_all_other', ['ich', 'normal', 'other_finding'], False)]
        if 'bone_kernel' in P.columns and P.bone_kernel.any():
            subsets.append(('ich_vs_normal_no_bone_kernel', ['ich', 'normal'], True))
        for subset, keep, no_bone in subsets:
            for m in [m for m in MAIN_MODELS if m in P.columns]:
                Ps = P[P.label.isin(keep)]
                if no_bone: Ps = Ps[~Ps.bone_kernel]
                for agg in ('mean', 'max'):
                    g = Ps.groupby('pid').agg(s=(m, agg), lab=('label', 'first'))
                    y, s = (g.lab == 'ich').astype(int).values, g.s.values
                    row = dict(subset=subset, model=m, aggregation=agg, n_scans=len(y), n_ich=int(y.sum()),
                               n_folds=int(P[f'{m}_n_folds'].iloc[0]), **scan_metrics(y, s))
                    bt = {k: [] for k in ('auc', 'sensitivity', 'specificity', 'balanced_accuracy')}
                    for _ in range(CFG['n_boot']):
                        ix = rng.integers(0, len(y), len(y))
                        if y[ix].min() == y[ix].max(): continue
                        for k, v in scan_metrics(y[ix], s[ix]).items(): bt[k].append(v)
                    for k, v in bt.items(): row[f'{k}_ci_low'], row[f'{k}_ci_high'] = np.percentile(v, [2.5, 97.5])
                    ext.append(row)
        EXT = pd.DataFrame(ext); EXT.to_csv(OUT / 'tables' / 'external_cq500.csv', index=False)
        show = EXT[(EXT.subset == 'ich_vs_normal') & (EXT.aggregation == 'mean')]
        print(show[['model', 'n_scans', 'n_ich', 'auc', 'auc_ci_low', 'auc_ci_high', 'sensitivity', 'specificity']].round(3).to_string(index=False))
        CQ.to_csv(f_cq_man, index=False)

        # ---- 6. figure: scan-level ROC curves ----
        from sklearn.metrics import roc_curve
        fig, ax = plt.subplots(figsize=(4.2, 4))
        Ps = P[P.label.isin(['ich', 'normal'])]
        for m in [m for m in MAIN_MODELS if m in P.columns]:
            g = Ps.groupby('pid').agg(s=(m, 'mean'), lab=('label', 'first'))
            fpr, tpr, _ = roc_curve((g.lab == 'ich').astype(int), g.s)
            a = show.loc[show.model == m, 'auc'].iloc[0]
            ax.plot(fpr, tpr, lw=2 if m == PROPOSED else 1, label=f'{NICE.get(m, m)} ({a:.2f})')
        ax.plot([0, 1], [0, 1], color='0.7', lw=0.8, ls='--')
        ax.set_xlabel('1 - specificity'); ax.set_ylabel('Sensitivity')
        ax.set_title('CQ500, scan level (haemorrhage vs normal)', fontsize=9); ax.legend(fontsize=6, frameon=False)
        fig.savefig(OUT / 'figures' / 'external_cq500_roc.png'); fig.savefig(OUT / 'figures' / 'external_cq500_roc.pdf'); plt.close(fig)
        print('CQ500 external test written: tables/external_cq500.csv, figures/external_cq500_roc.png')
except Exception:
    import traceback; traceback.print_exc()
    print('NOTE: the CQ500 step stopped early (see the message above). Everything else is unaffected. Send this output back.')

# %% [markdown]
# ## 9. Package the results
#
# Download the zip file when this cell finishes and send it back.
# It holds the tables, figures, split manifests, audit files and saved predictions (no model weights).

# %%
zip_path = OUT / 'brainai_results.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.suffix not in {'.pt', '.zip'}:
            z.write(p, p.relative_to(OUT))
print(f'{zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)')
if IN_KAGGLE: print('The zip file and the brainai_rerun folder are in the Output tab of this notebook version.')
if IN_COLAB:
    from google.colab import files
    files.download(str(zip_path))
