"""
Controlled re-run of the concrete-strength experiments (response to peer review).

Protocol (see memory note `rerun-protocol-decisions`):
  * 1,005 de-duplicated rows (exact 9-column duplicates dropped only).
  * Folds grouped by 7-component mix hash; assigned ONCE per seed on the full
    set, so every window / learner / arm sees the same outer test mixtures and
    the full-window model can be scored on exactly the same early-age rows.
  * Nested: Optuna tuning on the outer-training rows only, with an inner
    grouped CV (also grouped by mix).
  * Arms: U (unconstrained, 17 feats), C (feature-level monotone constraints,
    17 feats), R (raw 8 inputs, constrained Cement+, Water-, Age+),
    Ru (raw 8 inputs, unconstrained).
  * Every unit (seed, arm, window, learner, fold) is written to disk as JSON,
    so a crash or sleep loses at most one unit.

Usage:
  python rerun/run.py --probe
  python rerun/run.py --seeds 0 1 --workers 4 --threads 2 --trials 30
"""
import os, sys, json, time, argparse, hashlib, platform
THREADS = int(os.environ.get('RERUN_THREADS', '2'))
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(THREADS)

import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data', 'Concrete_Data - Sheet1.csv')

RAW = ['Cement', 'Slag', 'FlyAsh', 'Water', 'SP', 'CoarseAgg', 'FineAgg', 'Age']
MIX = RAW[:7]
ENG = ['Binder', 'W_B', 'GGBS_ratio', 'FlyAsh_ratio', 'SCM_ratio',
       'Total_Agg', 'FineAgg_ratio', 'Agg_Binder', 'SP_per_binder']
TREE_FEATS = RAW + ENG                     # 17: Age is the only age feature
LIN_RAW = RAW + ['log_Age']                # linear baseline A
LIN_ENG = TREE_FEATS + ['log_Age']         # linear baseline B
WINDOWS = {'W3': 3, 'W7': 7, 'W14': 14, 'Full': 10**6}

FAM_TAU = {'Ufam': 1.0, 'Ufam05': 0.5, 'Ufam125': 1.25}   # family-clustering thresholds (sensitivity arms)
ARM_FEATS = {'U': TREE_FEATS, 'C': TREE_FEATS, 'R': RAW, 'Ru': RAW, 'Urand': TREE_FEATS,
             'Ufam': TREE_FEATS, 'Ufam05': TREE_FEATS, 'Ufam125': TREE_FEATS}
ARM_MONO = {                                # feature -> direction
    # Urand = U but with RANDOM row-level folds (old protocol)
    # Ufam  = U but folds grouped by mix FAMILY (single-linkage, tau = 1.0 standardised units)
    'U': {}, 'Ru': {}, 'Urand': {}, 'Ufam': {}, 'Ufam05': {}, 'Ufam125': {},
    'C': {'Age': 1, 'Cement': 1, 'W_B': -1},
    'R': {'Age': 1, 'Cement': 1, 'Water': -1},
}
BOOSTERS = ['XGBoost', 'CatBoost', 'LightGBM']
BASELINES = ['Const', 'LR_raw', 'LR_eng', 'RF']
# which learners run on which arm (CatBoost is ~90% of the cost)
ARM_LEARNERS = {
    'U': BOOSTERS + BASELINES,
    'C': BOOSTERS,
    'R': ['XGBoost', 'LightGBM', 'CatBoost'],
    'Ru': ['XGBoost', 'LightGBM'],
    'Urand': BOOSTERS + ['RF', 'LR_raw', 'LR_eng'],
    'Ufam': BOOSTERS + ['RF', 'LR_raw', 'LR_eng'],
    'Ufam05': BOOSTERS,
    'Ufam125': BOOSTERS,
}


def family_labels(df, tau=1.0):
    """Cluster near-identical mixes (single linkage, standardised 7-component space) into families."""
    from scipy.cluster.hierarchy import linkage, fcluster
    m = df.drop_duplicates('mix')[MIX + ['mix']].reset_index(drop=True)
    Z = ((m[MIX] - m[MIX].mean()) / m[MIX].std()).values
    lab = fcluster(linkage(Z, 'single'), tau, 'distance')
    fam = dict(zip(m.mix, lab))
    return df.mix.map(fam).astype(str).values


def get_groups(df, arm):
    if arm == 'Urand':
        return np.arange(len(df)).astype(str)
    if arm in FAM_TAU:
        return family_labels(df, FAM_TAU[arm])
    return df.mix.values


def load_data():
    df = pd.read_csv(DATA)
    assert df.shape[1] == 9, df.shape
    df.columns = RAW[:7] + ['Age', 'Strength']
    df = df.drop_duplicates().reset_index(drop=True)
    assert len(df) == 1005, len(df)           # 1,030 - 25 exact duplicates
    df['mix'] = pd.util.hash_pandas_object(df[MIX], index=False).astype('uint64').astype(str)
    return add_features(df)


def add_features(df):
    """Derived features from the 8 raw inputs (used for training, lab mixes and the audit)."""
    df = df.copy()
    b = df.Cement + df.Slag + df.FlyAsh
    df['Binder'] = b
    df['W_B'] = df.Water / b
    df['GGBS_ratio'] = df.Slag / b
    df['FlyAsh_ratio'] = df.FlyAsh / b
    df['SCM_ratio'] = (df.Slag + df.FlyAsh) / b
    df['Total_Agg'] = df.CoarseAgg + df.FineAgg
    df['FineAgg_ratio'] = df.FineAgg / df.Total_Agg
    df['Agg_Binder'] = df.Total_Agg / b
    df['SP_per_binder'] = df.SP / b
    df['log_Age'] = np.log1p(df.Age)
    return df


def assign_folds(groups, k, seed):
    """Random, row-count-balanced assignment of whole groups to k folds."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(uniq))
    load = np.zeros(k)
    fold_of = {}
    for i in order:
        f = int(np.argmin(load + rng.rand(k) * 1e-6))
        fold_of[uniq[i]] = f
        load[f] += counts[i]
    return np.array([fold_of[g] for g in groups])


def mono_vector(feats, arm):
    m = ARM_MONO[arm]
    return [m.get(f, 0) for f in feats]


# ---------------------------------------------------------------- models
def suggest(trial, learner):
    if learner == 'XGBoost':
        return dict(max_depth=trial.suggest_int('max_depth', 3, 10),
                    learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    n_estimators=trial.suggest_int('n_estimators', 100, 1000),
                    subsample=trial.suggest_float('subsample', 0.5, 1.0),
                    colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
                    reg_alpha=trial.suggest_float('reg_alpha', 0.0, 2.0),
                    reg_lambda=trial.suggest_float('reg_lambda', 0.0, 10.0))
    if learner == 'CatBoost':
        return dict(depth=trial.suggest_int('depth', 4, 8),
                    learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    iterations=trial.suggest_int('iterations', 100, 1000),
                    l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
                    bagging_temperature=trial.suggest_float('bagging_temperature', 0.0, 1.0),
                    random_strength=trial.suggest_float('random_strength', 0.0, 2.0))
    if learner == 'LightGBM':
        return dict(num_leaves=trial.suggest_int('num_leaves', 15, 127),
                    learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    n_estimators=trial.suggest_int('n_estimators', 100, 1000),
                    colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
                    reg_alpha=trial.suggest_float('reg_alpha', 0.0, 2.0),
                    reg_lambda=trial.suggest_float('reg_lambda', 0.0, 10.0),
                    min_child_samples=trial.suggest_int('min_child_samples', 10, 50))
    if learner == 'RF':
        return dict(max_depth=trial.suggest_int('max_depth', 4, 20),
                    min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 5),
                    max_features=trial.suggest_float('max_features', 0.3, 1.0))
    raise ValueError(learner)


def build(learner, params, mono, seed):
    if learner == 'XGBoost':
        import xgboost as xgb
        kw = dict(params, tree_method='hist', n_jobs=THREADS, random_state=seed)
        if any(mono):
            kw['monotone_constraints'] = tuple(mono)
        return xgb.XGBRegressor(**kw)
    if learner == 'CatBoost':
        from catboost import CatBoostRegressor
        kw = dict(params, thread_count=THREADS, random_seed=seed, verbose=0,
                  allow_writing_files=False)
        if any(mono):
            kw['monotone_constraints'] = list(mono)
        return CatBoostRegressor(**kw)
    if learner == 'LightGBM':
        import lightgbm as lgb
        kw = dict(params, n_jobs=THREADS, random_state=seed, verbose=-1)
        if any(mono):
            kw['monotone_constraints'] = list(mono)
        return lgb.LGBMRegressor(**kw)
    if learner == 'RF':
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, n_jobs=THREADS, random_state=seed, **params)
    if learner in ('LR_raw', 'LR_eng'):
        from sklearn.linear_model import LinearRegression
        return LinearRegression()
    raise ValueError(learner)


def shap_contrib(model, learner, X):
    """Native TreeSHAP contributions (n x p), bias column dropped."""
    if learner == 'XGBoost':
        import xgboost as xgb
        c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    elif learner == 'CatBoost':
        from catboost import Pool
        c = model.get_feature_importance(Pool(X), type='ShapValues')
    elif learner == 'LightGBM':
        c = model.predict(X, pred_contrib=True)
    else:
        return None
    return np.asarray(c)[:, :-1]


def metrics(y, p):
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                r2=float(1 - (e ** 2).sum() / ss) if ss > 0 else float('nan'),
                mape=float(np.mean(np.abs(e) / y) * 100), bias=float(np.mean(e)))


# ---------------------------------------------------------------- one unit
def run_unit(spec):
    seed, arm, window, learner, fold, trials, inner_k, out_dir = spec
    fn = os.path.join(out_dir, f's{seed}_{arm}_{window}_{learner}_f{fold}.json')
    if os.path.exists(fn):
        return fn, 0.0, 'skip'
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    df = load_data()
    # grouped by mix (all arms) except Urand, which uses random row-level folds
    groups = get_groups(df, arm)
    outer = assign_folds(groups, 5, seed)                 # same for all units of a seed
    in_win = (df.Age <= WINDOWS[window]).values
    tr = np.where(in_win & (outer != fold))[0]
    te = np.where(in_win & (outer == fold))[0]
    if learner in ('LR_raw', 'LR_eng'):
        feats = LIN_RAW if learner == 'LR_raw' else LIN_ENG
    elif learner in ('Const', 'RF'):
        feats = TREE_FEATS
    else:
        feats = ARM_FEATS[arm]
    mono = mono_vector(feats, arm) if learner in BOOSTERS else [0] * len(feats)
    Xtr, ytr = df.loc[tr, feats].values, df.Strength.values[tr]
    Xte, yte = df.loc[te, feats].values, df.Strength.values[te]

    params, inner_best, t_tune = {}, None, 0.0
    if learner == 'Const':
        pred = np.full(len(te), ytr.mean())
        t_fit = 0.0
    else:
        if learner in BOOSTERS or learner == 'RF':
            inner = assign_folds(groups[tr], inner_k, seed * 1000 + fold + 17)

            def objective(trial):
                p = suggest(trial, learner)
                rm = []
                for k in range(inner_k):
                    a, b = inner != k, inner == k
                    m = build(learner, p, mono, seed)
                    m.fit(Xtr[a], ytr[a])
                    rm.append(np.sqrt(np.mean((m.predict(Xtr[b]) - ytr[b]) ** 2)))
                return float(np.mean(rm))

            study = optuna.create_study(direction='minimize',
                                        sampler=optuna.samplers.TPESampler(seed=seed * 1000 + fold))
            n_tr = 15 if learner == 'RF' else trials
            study.optimize(objective, n_trials=n_tr)
            params, inner_best = study.best_params, float(study.best_value)
            t_tune = time.time() - t0
        t1 = time.time()
        model = build(learner, params, mono, seed)
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        t_fit = time.time() - t1

    rec = dict(seed=seed, arm=arm, window=window, learner=learner, fold=fold,
               n_train=int(len(tr)), n_test=int(len(te)), trials=trials, inner_k=inner_k,
               params=params, inner_best_rmse=inner_best,
               test_idx=te.tolist(), age=df.Age.values[te].tolist(),
               y_true=yte.tolist(), y_pred=[float(x) for x in pred],
               metrics=metrics(yte, np.asarray(pred)) if len(te) > 1 else {},
               t_tune=t_tune, t_fit=t_fit, t_total=time.time() - t0, features=feats)
    if arm == 'U' and learner in BOOSTERS:
        sv = shap_contrib(model, learner, Xte)
        rec['shap_mean_abs'] = np.abs(sv).mean(0).tolist()
        rec['shap_rows'] = np.round(sv, 4).tolist()
    tmp = fn + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(rec, f)
    os.replace(tmp, fn)
    return fn, time.time() - t0, 'ok'


def make_specs(args):
    specs = []
    for seed in args.seeds:
        for arm in args.arms:
            for learner in ARM_LEARNERS[arm]:
                if args.learners and learner not in args.learners:
                    continue
                # CatBoost is ~90% of the cost: on the constrained arms run it for a subset of seeds only
                if learner == 'CatBoost' and arm in ('C', 'R') and seed not in args.cb_arm_seeds:
                    continue
                for w in args.windows:
                    for fold in range(5):
                        specs.append((seed, arm, w, learner, fold, args.trials, args.inner_folds, args.out))
    cost = {'CatBoost': 100, 'XGBoost': 8, 'LightGBM': 5, 'RF': 3, 'LR_raw': 0, 'LR_eng': 0, 'Const': 0}
    wcost = {'W3': 0.3, 'W7': 0.5, 'W14': 0.6, 'Full': 2.0}
    specs.sort(key=lambda s: (s[0], -(cost[s[3]] * wcost[s[2]])))   # seed by seed, longest first
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3])
    ap.add_argument('--arms', nargs='+', default=['U', 'C', 'R', 'Ru'])
    ap.add_argument('--learners', nargs='+', default=None)
    ap.add_argument('--windows', nargs='+', default=list(WINDOWS))
    ap.add_argument('--cb-arm-seeds', dest='cb_arm_seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--trials', type=int, default=30)
    ap.add_argument('--inner-folds', type=int, default=3)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=THREADS)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--probe', action='store_true')
    args = ap.parse_args()
    os.environ['RERUN_THREADS'] = str(args.threads)
    os.makedirs(args.out, exist_ok=True)

    try:
        from importlib.metadata import version
        pk = ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'catboost', 'lightgbm', 'optuna']
        with open(os.path.join(args.out, 'env.txt'), 'w') as f:
            f.write(f'python {platform.python_version()} {platform.platform()}\n')
            for p in pk:
                f.write(f'{p}=={version(p)}\n')
    except Exception as e:
        print('env capture failed', e)

    if args.probe:
        os.makedirs(os.path.join(args.out, '_probe'), exist_ok=True)
        for learner in ('XGBoost', 'LightGBM', 'CatBoost'):
            t = time.time()
            _, el, _ = run_unit((0, 'U', 'Full', learner, 0, 3, args.inner_folds,
                                 os.path.join(args.out, '_probe')))
            print(f'PROBE {learner:9s} Full fold0, 3 trials x {args.inner_folds} inner: '
                  f'{el:6.1f}s  ->  per trial ~{el/3:5.1f}s', flush=True)
        return

    specs = make_specs(args)
    todo = [s for s in specs if not os.path.exists(
        os.path.join(args.out, f's{s[0]}_{s[1]}_{s[2]}_{s[3]}_f{s[4]}.json'))]
    print(f'{len(specs)} units, {len(todo)} to do, workers={args.workers}, threads={args.threads}, '
          f'trials={args.trials}', flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_unit, s): s for s in todo}
        for fu in as_completed(futs):
            s = futs[fu]
            try:
                fn, el, st = fu.result()
            except Exception as e:
                print('FAILED', s, repr(e), flush=True)
                continue
            done += 1
            print(f'[{done}/{len(todo)}] {time.time()-t0:7.0f}s  {os.path.basename(fn)}  ({el:.0f}s)',
                  flush=True)
    print('ALL DONE', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
