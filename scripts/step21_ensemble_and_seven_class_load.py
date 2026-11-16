# Ensemble of YOLO11s and RT-DETR-l scores, and load over three and seven classes.
# Run inside the Step 20 notebook (notebooks/step20_rtdetr_second_family.ipynb) after Cell 6,
# because it uses SB, cB, ST, cT, Y, thr_fn, NAMES, HEAD, R, TARGET defined there.
def pooled2(S, c, sets):
    n = len(c); CAL = np.random.default_rng(0).random((R, n)) < 0.5
    idx = {k: np.where(c == k)[0] for k in NAMES}
    st = {k: dict(v=0, f=0, rec=[], fl=[]) for k in NAMES}
    uni = {(g, nm): [] for g in ('plain', 'hp') for nm in sets}
    for r in range(R):
        cal = CAL[r]; te = ~cal; flg = {}
        for k in NAMES:
            ik = idx[k]; pc = S[ik[cal[ik]], k]; pt = S[ik[~cal[ik]], k]
            for g in ('plain', 'hp'):
                thr = thr_fn(g, pc); flg[(g, k)] = S[te, k] >= thr
                if g == 'hp' and len(pc) and len(pt):
                    a = st[k]; a['v'] += 1
                    if thr > 0: a['f'] += 1; a['rec'].append((pt >= thr).mean()); a['fl'].append(flg[(g, k)].mean())
        for g in ('plain', 'hp'):
            for nm, cl in sets.items():
                u = np.zeros(te.sum(), bool)
                for k in cl: u |= flg[(g, k)]
                uni[(g, nm)].append(u.mean())
    tab = pd.DataFrame([dict(cls=NAMES[k], n=len(idx[k]), cutoff_exists=round(100 * a['f'] / a['v']) if a['v'] else 0,
        mean_recall=round(100 * float(np.mean(a['rec'])), 1) if a['rec'] else np.nan,
        reach80=round(100 * float((np.array(a['rec']) >= TARGET - 1e-12).mean())) if a['rec'] else np.nan,
        flagged=round(100 * float(np.mean(a['fl'])), 1) if a['fl'] else np.nan) for k, a in st.items()])
    return tab, {f'{g} / {nm}': round(100 * float(np.mean(v)), 1) for (g, nm), v in uni.items()}

SETS = {'3 classes': HEAD, '7 classes': [1, 2, 4, 5, 6, 7, 8]}
Sy = np.vstack([Y['valB'][0], Y['test'][0]]); cy = np.concatenate([Y['valB'][1], Y['test'][1]])
Sr = np.vstack([SB, ST]); cr = np.concatenate([cB, cT]); assert (cy == cr).all()
out21 = []
for nm, S_ in (('YOLO11s merged pair', Sy), ('RT-DETR-l', Sr), ('ENSEMBLE max(YOLO merged, RT-DETR)', np.maximum(Sy, Sr))):
    t_, u_ = pooled2(S_, cr, SETS)
    out21 += [f'=== {nm} (pooled valB+test, 500 splits, high-probability gate per class) ===', t_.to_string(index=False), str(u_), '']
text21 = chr(10).join(out21); print(text21)
open('step21_report.txt', 'w').write(text21)
