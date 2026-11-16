# Gate baselines and class selection on validation only.
# Run inside the Step 17 notebook (step17_three_seed_gate_tables.ipynb) after Cell 4, because it uses
# SC, CAL, idx_c, is_val, cls, NAMES, HEAD, thr_fn, conformal_threshold, seeds, R, ALPHA, TARGET defined there.
import numpy as np, pandas as pd

# --- 19A: choose the headline classes on VALIDATION only, then report them on TEST only
iv = np.where(is_val)[0]; it = np.where(~is_val)[0]

def feas_share(Sm, idx, seed, m='hp'):
    S2 = Sm[idx]; c2 = cls[idx]
    CALh = np.random.default_rng(seed).random((R, len(idx))) < 0.5
    out = {}
    for c in NAMES:
        i = np.where(c2 == c)[0]; ok = tot = 0
        for r in range(R):
            pc = S2[i[CALh[r][i]], c]
            if len(pc) == 0: continue
            tot += 1; ok += thr_fn(m, pc) > 0
        out[c] = ok / tot if tot else 0.0
    return out

rows = []
for s in seeds:
    Sm = SC[(s, 'both merged')]
    fv = feas_share(Sm, iv, 1)
    chosen = [c for c in NAMES if fv[c] >= 0.9]
    for c in NAMES:
        pv = Sm[iv[cls[iv] == c], c]; pt = Sm[it[cls[it] == c], c]
        for m in ('plain', 'hp'):
            thr = thr_fn(m, pv)
            ok = thr > 0 and len(pt) > 0
            rows.append(dict(seed=s, cls=NAMES[c], n_val=len(pv), n_test=len(pt),
                             val_feasible_hp=round(100 * fv[c]), chosen=c in chosen, gate=m,
                             test_recall=round(100 * float((pt >= thr).mean()), 1) if ok else np.nan,
                             test_flagged=round(100 * float((Sm[it, c] >= thr).mean()), 1) if thr > 0 else 100.0))
print(pd.DataFrame(rows).to_string(index=False))

# --- 19B: baselines against the gate (merged scores, same 500 splits, 3 headline classes)
short = {5: 'eros', 6: 'coat', 7: 'film'}
METHODS = ['plain gate', 'high-prob gate', 'empirical quantile (no correction)',
           'one global cutoff', 'fixed confidence 0.25', 'fixed confidence 0.10']

def run_baselines(Sm):
    out = {m: dict(load=[], rec={c: [] for c in HEAD}) for m in METHODS}
    H = Sm[:, HEAD].max(axis=1)
    for r in range(R):
        cal = CAL[r]; te = ~cal
        pooled = H[cal & np.isin(cls, HEAD)]
        taus = {'one global cutoff': conformal_threshold(pooled, ALPHA),
                'fixed confidence 0.25': 0.25, 'fixed confidence 0.10': 0.10}
        for m in METHODS:
            if m in taus:
                tau = taus[m]; fl = H[te] >= tau
                for c in HEAD:
                    t = te & (cls == c)
                    out[m]['rec'][c].append(float((H[t] >= tau).mean()) if t.any() else np.nan)
            else:
                fl = np.zeros(te.sum(), bool)
                for c in HEAD:
                    ic = idx_c[c]; pc = Sm[ic[cal[ic]], c]; pt = Sm[ic[~cal[ic]], c]
                    if m == 'empirical quantile (no correction)':
                        thr = -np.inf if len(pc) == 0 else float(np.quantile(pc, ALPHA, method='lower'))
                    else:
                        thr = thr_fn('plain' if m == 'plain gate' else 'hp', pc)
                    fl |= Sm[te, c] >= thr
                    out[m]['rec'][c].append(float((pt >= thr).mean()) if len(pt) else np.nan)
            out[m]['load'].append(float(fl.mean()))
    return out

rows = []
for s in seeds:
    o = run_baselines(SC[(s, 'both merged')])
    for m in METHODS:
        r = dict(seed=s, method=m, load=round(100 * np.mean(o[m]['load']), 1))
        for c in HEAD:
            v = np.array(o[m]['rec'][c], float)
            r[short[c] + '_recall'] = round(100 * np.nanmean(v), 1)
            r[short[c] + '_reach80'] = round(100 * np.nanmean(v >= TARGET - 1e-12))
        rows.append(r)
    rows.append(dict(seed=s, method='random review at 80% (by construction)', load=80.0))
print(pd.DataFrame(rows).to_string(index=False))
