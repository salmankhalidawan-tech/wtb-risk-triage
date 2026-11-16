# Export the files to share (NO images). Run in the Colab session where Drive is mounted and 'final/' exists
# (the folder unpacked from results.zip). Output: /content/release_data  and  /content/predictions.zip
import os, glob, shutil, zipfile
import pandas as pd

BASE = '/content/drive/MyDrive/wtb'
OUT = '/content/release_data'
for d in ('splits', 'audit', 'ground_truth', 'predictions'):
    os.makedirs(f'{OUT}/{d}', exist_ok=True)

def rel(p):
    """Keep only <class folder>/images/<file name>; drop the machine-specific prefix."""
    parts = str(p).replace('\\', '/').split('/')
    if 'images' not in parts:
        return parts[-1]
    i = len(parts) - 1 - parts[::-1].index('images')
    return '/'.join(parts[max(i - 1, 0):])

# 1. split lists
for name, src in (('train', 'final/train.txt'), ('val', 'final/val.txt'), ('test', 'final/test.txt'),
                  ('valA', f'{BASE}/valA.txt'), ('valB', f'{BASE}/valB.txt')):
    if os.path.exists(src):
        lines = [rel(l.strip()) for l in open(src) if l.strip()]
        open(f'{OUT}/splits/{name}.txt', 'w').write('\n'.join(lines))
        print('split', name, len(lines))
    else:
        print('missing:', src)

# 2. ground truth boxes of val and test
for sp in ('val', 'test'):
    f = f'{BASE}/cache/gt_{sp}.csv.gz'
    if os.path.exists(f):
        g = pd.read_csv(f); g['image'] = g['image'].map(rel)
        g.to_csv(f'{OUT}/ground_truth/gt_{sp}.csv.gz', index=False)

# 3. audit tables and provenance tags: list what exists, copy files whose name looks like an audit table
cands = [p for p in glob.glob('**/*', recursive=True)
         if os.path.isfile(p) and not p.startswith(('wtbs', 'release_data', 'drive', 'sample_data', 'runs'))
         and p.lower().endswith(('.csv', '.csv.gz', '.json', '.txt', '.xlsx'))]
print('Files that may be audit tables (send this list to Claude if the audit/ folder stays empty):')
for p in sorted(cands):
    print('  ', p)
    if any(k in os.path.basename(p).lower() for k in ('audit', 'group', 'dup', 'prov', 'label', 'hash', 'exclude')):
        shutil.copy(p, f'{OUT}/audit/{os.path.basename(p)}')

# 4. saved predictions (image paths shortened), zipped for a GitHub release
caches = ['cache', 'cache_960', 'cache_seed1', 'cache_960_seed1', 'cache_seed2', 'cache_960_seed2', 'cache_rtdetr']
for c in caches:
    for f in glob.glob(f'{BASE}/{c}/preds_*.csv.gz'):
        d = pd.read_csv(f); d['image'] = d['image'].map(rel)
        os.makedirs(f'{OUT}/predictions/{c}', exist_ok=True)
        d.to_csv(f'{OUT}/predictions/{c}/{os.path.basename(f)}', index=False, compression='gzip')
        print('predictions', c, os.path.basename(f), len(d))
with zipfile.ZipFile('/content/predictions.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f'{OUT}/predictions/**/*', recursive=True):
        if os.path.isfile(p): z.write(p, os.path.relpath(p, OUT))
print('predictions.zip size (MB):', round(os.path.getsize('/content/predictions.zip') / 1e6, 1))
shutil.make_archive('/content/release_data_small', 'zip', OUT, 'splits')
print('small files in', OUT, '- download release_data/splits, audit and ground_truth and put them in the repo data/ folder')
