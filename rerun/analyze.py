"""
Aggregate the per-unit results of rerun/run.py into paper tables.

Outputs (rerun/analysis/*.csv):
  fold_metrics.csv    one row per (seed, arm, window, learner, fold)
  table_main.csv      fold-level mean/SD and seed-level pooled-OOF metrics
  table_paired.csv    paired comparisons, Nadeau-Bengio corrected t-test
  shap_features.csv   per-feature mean |SHAP| with spread across folds x seeds
  shap_groups.csv     grouped (correlated-feature) SHAP credit
"""
import os, json, glob, itertools
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
OUT = os.path.join(HERE, 'analysis')
os.makedirs(OUT, exist_ok=True)
CUT = {'W3': 3, 'W7': 7, 'W14': 14, 'Full': 10**6}
K = 5

GROUPS = {
    'Water / W-B': ['Water', 'W_B'],
    'Binder / cement / SCM': ['Cement', 'Slag', 'FlyAsh', 'Binder', 'GGBS_ratio', 'FlyAsh_ratio', 'SCM_ratio'],
    'Age': ['Age'],
    'Aggregate': ['CoarseAgg', 'FineAgg', 'Total_Agg', 'FineAgg_ratio', 'Agg_Binder'],
    'Admixture': ['SP', 'SP_per_binder'],
}


def load():
    meta, preds, shap = [], [], []
    for fn in glob.glob(os.path.join(RES, 's*_f*.json')):
        r = json.load(open(fn))
        key = dict(seed=r['seed'], arm=r['arm'], window=r['window'], learner=r['learner'], fold=r['fold'])
        m = r['metrics'] or {}
        meta.append(dict(key, n_train=r['n_train'], n_test=r['n_test'], t_total=r['t_total'],
                         trials=r['trials'], **m))
        preds.append(pd.DataFrame(dict(key, row=r['test_idx'], age=r['age'], y=r['y_true'], p=r['y_pred'])))
        if 'shap_rows' in r:
            shap.append((key, r['features'], np.array(r['shap_rows'])))
    meta, preds = pd.DataFrame(meta), pd.concat(preds, ignore_index=True)
    # completeness guard: keep only (seed, arm, window, learner) groups with all K outer folds
    gk = ['seed', 'arm', 'window', 'learner']
    cnt = meta.groupby(gk).fold.nunique()
    bad = cnt[cnt != K]
    if len(bad):
        print(f'GUARD: dropping {len(bad)} incomplete (seed, arm, window, learner) groups:')
        print(bad.to_string())
    good = cnt[cnt == K].index
    meta = meta.set_index(gk).loc[good].reset_index()
    preds = preds.set_index(gk).loc[good].reset_index()
    gset = set(good)
    shap = [s for s in shap if (s[0]['seed'], s[0]['arm'], s[0]['window'], s[0]['learner']) in gset]
    assert len(meta) == K * len(good), 'unit count does not match 5 folds x complete groups'
    manifest = dict(n_units=int(len(meta)), n_groups_complete=int(len(good)), n_groups_dropped=int(len(bad)),
                    seeds=sorted(int(x) for x in meta.seed.unique()),
                    dropped=[list(map(str, i)) for i in bad.index])
    json.dump(manifest, open(os.path.join(OUT, '_manifest.json'), 'w'), indent=1)
    return meta, preds, shap


def holm(p):
    """Holm step-down adjusted p-values (NaN kept as NaN)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def nb(d):
    """Nadeau-Bengio corrected resampled t-test on paired fold-level differences."""
    d = np.asarray(d, float)
    n = len(d)
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan, n
    se = np.sqrt((1.0 / n + 1.0 / (K - 1)) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), n - 1) if se > 0 else np.nan
    return d.mean(), stats.t.ppf(0.975, n - 1) * se, t, p, n


def rmse(g):
    return float(np.sqrt(np.mean((g.p - g.y) ** 2)))


def main():
    meta, preds, shap = load()
    print(f'{len(meta)} units loaded; seeds={sorted(meta.seed.unique())}; arms={sorted(meta.arm.unique())}')
    meta.to_csv(os.path.join(OUT, 'fold_metrics.csv'), index=False)
    keys = ['seed', 'arm', 'window', 'learner']

    # ---- main table: fold-level mean/SD + seed-level pooled OOF
    rows = []
    for (arm, window, learner), g in meta.groupby(['arm', 'window', 'learner']):
        pp = preds[(preds.arm == arm) & (preds.window == window) & (preds.learner == learner)]
        per_seed = []
        for s, gs in pp.groupby('seed'):
            e = gs.p - gs.y
            per_seed.append(dict(rmse=np.sqrt((e ** 2).mean()), mae=e.abs().mean(),
                                 r2=1 - (e ** 2).sum() / ((gs.y - gs.y.mean()) ** 2).sum()))
        ps = pd.DataFrame(per_seed)
        rows.append(dict(arm=arm, window=window, learner=learner, n_seeds=g.seed.nunique(), n_units=len(g),
                         r2_fold_mean=g.r2.mean(), r2_fold_sd=g.r2.std(),
                         rmse_fold_mean=g.rmse.mean(), rmse_fold_sd=g.rmse.std(),
                         mae_fold_mean=g.mae.mean(), mae_fold_sd=g.mae.std(),
                         r2_pooled_mean=ps.r2.mean(), r2_pooled_sd=ps.r2.std(),
                         rmse_pooled_mean=ps.rmse.mean(), rmse_pooled_sd=ps.rmse.std(),
                         mae_pooled_mean=ps.mae.mean(), mae_pooled_sd=ps.mae.std(),
                         tune_minutes_per_unit=g.t_total.mean() / 60))
    main_t = pd.DataFrame(rows)
    main_t.to_csv(os.path.join(OUT, 'table_main.csv'), index=False)

    # ---- fold-level RMSE on the rows with Age <= cutoff (paired across models by seed x fold)
    fr = []
    for name, cut in CUT.items():
        sub = preds[preds.age <= cut]
        t = sub.groupby(keys + ['fold']).apply(rmse, include_groups=False).rename('rmse').reset_index()
        t['cutoff'] = name
        fr.append(t)
    fr = pd.concat(fr)

    def pair(a, b, cutname, label):
        """a, b: dict(arm, window, learner). returns mean(rmse_a - rmse_b)."""
        def get(x):
            t = fr[(fr.arm == x['arm']) & (fr.window == x['window']) & (fr.learner == x['learner'])
                   & (fr.cutoff == cutname)]
            return t.set_index(['seed', 'fold']).rmse
        A, B = get(a), get(b)
        idx = A.index.intersection(B.index)
        if len(idx) < 3:
            return None
        m, ci, t, p, n = nb((A.loc[idx] - B.loc[idx]).values)
        return dict(comparison=label, rmse_a=A.loc[idx].mean(), rmse_b=B.loc[idx].mean(),
                    diff_a_minus_b=m, ci95=ci, t=t, p=p, n_pairs=n, rows=cutname)

    out = []
    W = list(CUT)
    # constraint / feature-set effects, on each window's own rows
    for w in W:
        for L in ['XGBoost', 'CatBoost', 'LightGBM']:
            for a_arm, b_arm in [('C', 'U'), ('R', 'U'), ('R', 'Ru'), ('Ru', 'U')]:
                r = pair(dict(arm=a_arm, window=w, learner=L), dict(arm=b_arm, window=w, learner=L), w,
                         f'{L} {w}: arm {a_arm} - arm {b_arm}')
                if r: out.append(dict(kind='arm', window=w, learner=L, **r))
    # learner comparisons (arm U)
    for w in W:
        for La, Lb in [('CatBoost', 'XGBoost'), ('CatBoost', 'LightGBM'), ('XGBoost', 'LightGBM'),
                       ('CatBoost', 'RF'), ('CatBoost', 'LR_eng'), ('CatBoost', 'LR_raw'),
                       ('LR_eng', 'LR_raw'), ('CatBoost', 'Const'), ('LR_eng', 'Const')]:
            r = pair(dict(arm='U', window=w, learner=La), dict(arm='U', window=w, learner=Lb), w,
                     f'{w}: {La} - {Lb} (arm U)')
            if r: out.append(dict(kind='learner', window=w, learner=f'{La} vs {Lb}', **r))
    # window model vs full-window model on the same early-age test rows
    for w in ['W3', 'W7', 'W14']:
        for L in ['XGBoost', 'CatBoost', 'LightGBM', 'RF', 'LR_eng', 'LR_raw']:
            r = pair(dict(arm='U', window=w, learner=L), dict(arm='U', window='Full', learner=L), w,
                     f'{L}: {w}-window model - Full-window model, rows Age<={CUT[w]} d')
            if r: out.append(dict(kind='window_vs_full', window=w, learner=L, **r))
    # learner comparisons under the other protocols (random rows: Urand; mixture families: Ufam)
    for arm_ in ['Urand', 'Ufam']:
        for w in ['W3', 'Full']:
            for La, Lb in [('XGBoost', 'LightGBM'), ('XGBoost', 'RF'), ('XGBoost', 'LR_eng'),
                           ('XGBoost', 'LR_raw'), ('RF', 'LR_eng')]:
                r = pair(dict(arm=arm_, window=w, learner=La), dict(arm=arm_, window=w, learner=Lb), w,
                         f'{w}: {La} - {Lb} ({arm_})')
                if r: out.append(dict(kind='learner_' + arm_, window=w, learner=f'{La} vs {Lb}', **r))
    P_ = pd.DataFrame(out)
    if len(P_):
        P_['p_holm'] = np.nan
        for kind, idx in P_.groupby('kind').groups.items():     # Holm within each family of comparisons
            P_.loc[idx, 'p_holm'] = holm(P_.loc[idx, 'p'].values)
    P_.to_csv(os.path.join(OUT, 'table_paired.csv'), index=False)
    out = P_.to_dict('records') if len(P_) else out

    # leakage ladder: random rows (R) -> exact-mixture groups (M = arm U) -> mixture-family groups (F)
    lad = []
    for L in ['XGBoost', 'CatBoost', 'LightGBM', 'RF', 'LR_raw', 'LR_eng']:
        for w in W:
            row = dict(window=w, learner=L)
            for tag, arm in (('R', 'Urand'), ('M', 'U'), ('F', 'Ufam'), ('F05', 'Ufam05'), ('F125', 'Ufam125')):
                a = main_t[(main_t.arm == arm) & (main_t.window == w) & (main_t.learner == L)]
                if len(a):
                    row.update({f'r2_{tag}': a.r2_pooled_mean.iloc[0], f'r2_{tag}_sd': a.r2_pooled_sd.iloc[0],
                                f'rmse_{tag}': a.rmse_pooled_mean.iloc[0], f'rmse_{tag}_sd': a.rmse_pooled_sd.iloc[0],
                                f'mae_{tag}': a.mae_pooled_mean.iloc[0], f'seeds_{tag}': int(a.n_seeds.iloc[0])})
            lad.append(row)
    lad = pd.DataFrame(lad)
    lad.to_csv(os.path.join(OUT, 'table_ladder.csv'), index=False)
    if 'rmse_R' in lad:
        print('\n== leakage ladder (pooled OOF)\n', lad.round(3).to_string(index=False))

    # ---- SHAP stability (arm U, held-out fold rows)
    feat_rows, grp_rows = [], []
    by = {}
    for key, feats, S in shap:
        k = (key['window'], key['learner'])
        imp = pd.Series(np.abs(S).mean(0), index=feats)
        grp = {g: np.abs(S[:, [feats.index(f) for f in fs]].sum(1)).mean() for g, fs in GROUPS.items()}
        by.setdefault(k, []).append((key['seed'], key['fold'], imp, pd.Series(grp)))
    for (w, L), lst in by.items():
        I = pd.DataFrame([x[2] for x in lst])
        G = pd.DataFrame([x[3] for x in lst])
        top1 = I.idxmax(axis=1).value_counts(normalize=True)
        ranks = I.rank(axis=1, ascending=False)
        rho = [stats.spearmanr(I.iloc[i], I.iloc[j]).statistic
               for i, j in itertools.combinations(range(len(I)), 2)] if len(I) > 1 else []
        for f in I.columns:
            feat_rows.append(dict(window=w, learner=L, feature=f, mean_abs_shap=I[f].mean(), sd=I[f].std(),
                                  mean_rank=ranks[f].mean(), top1_freq=float(top1.get(f, 0.0)),
                                  n_units=len(I), mean_pairwise_spearman=float(np.mean(rho)) if rho else np.nan))
        gtop = G.idxmax(axis=1).value_counts(normalize=True)
        for g in G.columns:
            grp_rows.append(dict(window=w, learner=L, group=g, mean_abs_shap=G[g].mean(), sd=G[g].std(),
                                 top1_freq=float(gtop.get(g, 0.0)), n_units=len(G)))
    pd.DataFrame(feat_rows).to_csv(os.path.join(OUT, 'shap_features.csv'), index=False)
    pd.DataFrame(grp_rows).to_csv(os.path.join(OUT, 'shap_groups.csv'), index=False)

    # ---- compact console summary
    pd.set_option('display.width', 220, 'display.max_columns', 30, 'display.max_rows', 200)
    show = main_t[main_t.arm.isin(['U', 'Urand'])].copy()
    show['R2'] = show.r2_pooled_mean.round(3).astype(str) + '+-' + show.r2_pooled_sd.round(3).astype(str)
    show['RMSE'] = show.rmse_pooled_mean.round(2).astype(str) + '+-' + show.rmse_pooled_sd.round(2).astype(str)
    print(show[['arm', 'window', 'learner', 'n_seeds', 'R2', 'RMSE']].sort_values(['arm', 'window', 'learner']).to_string(index=False))
    P = pd.DataFrame(out)
    if len(P):
        for kind in ['window_vs_full', 'arm']:
            q = P[P.kind == kind][['comparison', 'rmse_a', 'rmse_b', 'diff_a_minus_b', 'ci95', 'p', 'n_pairs']]
            print(f'\n== {kind}\n', q.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
