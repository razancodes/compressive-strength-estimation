"""
Deployed models, laboratory transfer test, in-distribution monotonicity audit, nearest-neighbour check.

  python rerun/lab_audit.py deploy --workers 4 --threads 2 --trials 30
  python rerun/lab_audit.py lab
  python rerun/lab_audit.py audit
  python rerun/lab_audit.py nn
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
THREADS = int(os.environ.get('RERUN_THREADS', '2'))
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import joblib
import run as R
from scipy import stats


def stats_spearman(a, b):
    """Spearman rank correlation, NaN when one side is constant."""
    return float(stats.spearmanr(a, b).statistic) if len(set(np.round(a, 9))) > 1 else np.nan


DEP = os.path.join(HERE, 'deployed')
OUT = os.path.join(HERE, 'analysis')
os.makedirs(DEP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
CUT = R.WINDOWS

# Laboratory mixes (manuscript Table 4) and measured strengths (Table 7), MPa
LAB = {
    'Control (OPC)':  dict(Cement=390.6, Slag=0.0,  FlyAsh=0.0,  meas={1: 9.87, 3: 23.85, 7: 31.70, 14: 44.34, 28: 52.04}),
    'Binary GGBFS':   dict(Cement=315.0, Slag=75.0, FlyAsh=0.0,  meas={1: 4.13, 3: 24.50, 7: 25.30, 14: 34.30, 28: 53.18}),
    'Binary fly ash': dict(Cement=351.0, Slag=0.0,  FlyAsh=39.0, meas={1: 8.08, 3: 17.25, 7: 24.71, 14: 36.12, 28: 54.23}),
    'Ternary':        dict(Cement=276.0, Slag=75.0, FlyAsh=39.0, meas={1: 9.58, 3: 17.62, 7: 24.18, 14: 34.52, 28: 55.23}),
}
COMMON = dict(Water=156.24, SP=3.12, CoarseAgg=1085.0, FineAgg=738.0)
AGES = [1, 3, 7, 14, 28]


def lab_frame():
    rows = []
    for name, d in LAB.items():
        for a in AGES:
            rows.append(dict(mix_name=name, Age=a, measured=d['meas'][a], Cement=d['Cement'],
                             Slag=d['Slag'], FlyAsh=d['FlyAsh'], **COMMON))
    return R.add_features(pd.DataFrame(rows))


# ------------------------------------------------------------------ deploy
def deploy_unit(spec):
    arm, window, learner, trials, seed = spec
    fn = os.path.join(DEP, f'{arm}_{window}_{learner}.pkl')
    if os.path.exists(fn):
        return fn
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df = R.load_data()
    d = df[df.Age <= CUT[window]].reset_index(drop=True)
    if learner in ('LR_raw', 'LR_eng'):
        feats = R.LIN_RAW if learner == 'LR_raw' else R.LIN_ENG
    elif learner in ('Const', 'RF'):
        feats = R.TREE_FEATS
    else:
        feats = R.ARM_FEATS[arm]
    mono = R.mono_vector(feats, arm) if learner in R.BOOSTERS else [0] * len(feats)
    X, y = d[feats].values, d.Strength.values
    params, best = {}, None
    if learner in R.BOOSTERS or learner == 'RF':
        inner = R.assign_folds(d.mix.values, 5, seed)

        def objective(trial):
            p = R.suggest(trial, learner)
            rm = []
            for k in range(5):
                a, b = inner != k, inner == k
                m = R.build(learner, p, mono, seed)
                m.fit(X[a], y[a])
                rm.append(np.sqrt(np.mean((m.predict(X[b]) - y[b]) ** 2)))
            return float(np.mean(rm))

        st = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
        st.optimize(objective, n_trials=15 if learner == 'RF' else trials)
        params, best = st.best_params, float(st.best_value)
    if learner == 'Const':
        model = float(y.mean())
    else:
        model = R.build(learner, params, mono, seed)
        model.fit(X, y)
    joblib.dump(dict(model=model, features=feats, params=params, inner_best=best, arm=arm,
                     window=window, learner=learner, n=len(d)), fn)
    return fn


def cmd_deploy(a):
    from concurrent.futures import ProcessPoolExecutor
    os.environ['RERUN_THREADS'] = str(a.threads)
    specs = []
    for arm in ['U', 'C', 'R']:
        for w in CUT:
            for L in R.BOOSTERS:
                if arm != 'U' and L == 'CatBoost':      # constrained CatBoost arms were not run (cost)
                    continue
                specs.append((arm, w, L, a.trials, 123))
    for w in CUT:
        for L in ['LR_raw', 'LR_eng', 'RF', 'Const']:
            specs.append(('U', w, L, a.trials, 123))
    specs.sort(key=lambda s: (s[2] != 'CatBoost', s[1] != 'Full'))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, fn in enumerate(ex.map(deploy_unit, specs), 1):
            print(f'[{i}/{len(specs)}] {time.time()-t0:6.0f}s {os.path.basename(fn)}', flush=True)


# ------------------------------------------------------------------ lab
def predict(rec, X_df):
    m = rec['model']
    if isinstance(m, float):
        return np.full(len(X_df), m)
    return m.predict(X_df[rec['features']].values)


MODEL_SEEDS = [123, 0, 1, 2, 3, 4, 5, 6, 7, 8]      # 123 = the deployed seed; the rest quantify model-seed noise


def seed_predictions(lab, df):
    """Refit every unconstrained deployed booster (stored hyperparameters) with several model seeds."""
    path = os.path.join(OUT, 'lab_seedpreds.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    for fn in sorted(os.listdir(DEP)):
        rec = joblib.load(os.path.join(DEP, fn))
        if rec['arm'] != 'U' or rec['learner'] not in R.BOOSTERS:
            continue
        d = df[df.Age <= CUT[rec['window']]]
        X, y = d[rec['features']].values, d.Strength.values
        for sd in MODEL_SEEDS:
            m = R.build(rec['learner'], rec['params'], [0] * len(rec['features']), sd)
            m.fit(X, y)
            p = m.predict(lab[rec['features']].values)
            for i, r in lab.iterrows():
                rows.append(dict(arm='U', learner=rec['learner'], window_model=rec['window'], mix=r.mix_name,
                                 age=int(r.Age), measured=r.measured, seed=sd, pred=float(p[i])))
        print('seed refits done:', fn, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def cmd_lab(a):
    lab = lab_frame()
    df = R.load_data()
    sp = seed_predictions(lab, df)
    spm = sp.groupby(['arm', 'learner', 'window_model', 'mix', 'age', 'measured']).pred.agg(['mean', 'std']).reset_index()
    rows = []
    for fn in sorted(os.listdir(DEP)):
        rec = joblib.load(os.path.join(DEP, fn))
        p = predict(rec, lab)
        for i, r in lab.iterrows():
            row = dict(mix=r.mix_name, age=int(r.Age), measured=r.measured, arm=rec['arm'],
                       learner=rec['learner'], window_model=rec['window'], pred=float(p[i]), pred_sd=np.nan)
            if rec['arm'] == 'U' and rec['learner'] in R.BOOSTERS:     # seed-averaged prediction
                q = spm[(spm.learner == rec['learner']) & (spm.window_model == rec['window']) &
                        (spm.mix == r.mix_name) & (spm.age == int(r.Age))].iloc[0]
                row['pred'], row['pred_sd'] = float(q['mean']), float(q['std'])
            rows.append(row)
    # naive and code-based baselines (no training on laboratory data)
    agemean = df.groupby('Age').Strength.mean()
    d28 = df[df.Age == 28]
    A = np.polyfit(d28.W_B.values, np.log(d28.Strength.values), 1)          # ln f28 = a*W/B + b (Abrams-type)
    for i, r in lab.iterrows():
        f28_wb = float(np.exp(np.polyval(A, r.W_B)))
        base = dict(mix=r.mix_name, age=int(r.Age), measured=r.measured, arm='baseline', window_model='NA')
        rows.append(dict(base, learner='Const_global', pred=float(df.Strength.mean())))
        rows.append(dict(base, learner='AgeMean_UCI', pred=float(agemean.get(int(r.Age), np.nan))))
        for s in (0.20, 0.25, 0.38):
            beta = np.exp(s * (1 - np.sqrt(28.0 / r.Age)))
            rows.append(dict(base, learner=f'WB+EC2_s{s:.2f}', pred=f28_wb * beta))
            rows.append(dict(base, learner=f'EC2_known28_s{s:.2f}', pred=LAB[r.mix_name]['meas'][28] * beta))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, 'lab_predictions_long.csv'), index=False)
    # routed predictions (age -> window) and by-age errors
    route = {1: 'W3', 3: 'W3', 7: 'W7', 14: 'W14', 28: 'Full'}
    routed = out[(out.window_model == out.age.map(route)) | (out.window_model == 'NA')].copy()
    routed['err'] = routed.pred - routed.measured
    routed.to_csv(os.path.join(OUT, 'lab_routed.csv'), index=False)
    s = routed.groupby(['arm', 'learner']).apply(lambda g: pd.Series(dict(
        n=len(g), MAE=g.err.abs().mean(), RMSE=np.sqrt((g.err ** 2).mean()), bias=g.err.mean(),
        MAE_ge3d=g[g.age >= 3].err.abs().mean(), bias_ge3d=g[g.age >= 3].err.mean(),
        MAE_3to14d=g[(g.age >= 3) & (g.age <= 14)].err.abs().mean(),
        MAE_28d=g[g.age == 28].err.abs().mean(), bias_28d=g[g.age == 28].err.mean())), include_groups=False)
    s.to_csv(os.path.join(OUT, 'lab_summary.csv'))
    pd.set_option('display.width', 200, 'display.max_rows', 100)
    print(s.round(2).to_string())
    # between-mix ordering at 28 d
    o = routed[(routed.age == 28)].pivot_table(index='mix', columns=['arm', 'learner'], values='pred')
    print('\n28 d predictions by mix (U arm):\n', o['U'].round(1).to_string())
    print('\nmeasured 28 d:', {k: v['meas'][28] for k, v in LAB.items()})

    # ---- (F4) model-seed noise: MAE of the routed prediction for each of the refitted seeds
    route_ = {1: 'W3', 3: 'W3', 7: 'W7', 14: 'W14', 28: 'Full'}
    spr = sp[sp.window_model == sp.age.map(route_)].copy()
    spr['ae'] = (spr.pred - spr.measured).abs()
    spread = spr.groupby(['learner', 'seed']).apply(lambda g: pd.Series(dict(
        MAE_all=g.ae.mean(), MAE_ge3d=g[g.age >= 3].ae.mean(), MAE_28d=g[g.age == 28].ae.mean())), include_groups=False)
    spread = spread.groupby('learner').agg(['mean', 'std'])
    spread.to_csv(os.path.join(OUT, 'lab_seed_spread.csv'))
    print('\nMAE over model seeds (mean, SD):\n', spread.round(2).to_string())

    # ---- (F7) between-mix discrimination at each age (does the model rank / separate the four mixes?)
    bm = []
    for (arm, L), g in routed.groupby(['arm', 'learner']):
        for age in (3, 7, 14, 28):
            q = g[g.age == age].set_index('mix')
            if len(q) != 4:
                continue
            e = q.pred - q.measured
            rho = stats_spearman(q.pred, q.measured)
            bm.append(dict(arm=arm, learner=L, age=age, measured_spread=q.measured.max() - q.measured.min(),
                           pred_spread=q.pred.max() - q.pred.min(), spearman=rho,
                           err_sd_across_mixes=float(e.std(ddof=0)),
                           oracle_const_MAE=float((q.measured - q.measured.mean()).abs().mean()),
                           MAE=float(e.abs().mean())))
    pd.DataFrame(bm).to_csv(os.path.join(OUT, 'lab_between_mix.csv'), index=False)

    # ---- (F5) leave-one-mix-out single-offset calibration (uses laboratory data; sensitivity only)
    cal = []
    for (arm, L), g in routed.groupby(['arm', 'learner']):
        g = g[g.age >= 3]
        if g.mix.nunique() != 4:
            continue
        raw_ae, cal_ae = [], []
        for held in g.mix.unique():
            off = (g[g.mix != held].pred - g[g.mix != held].measured).mean()
            t = g[g.mix == held]
            raw_ae += list((t.pred - t.measured).abs()); cal_ae += list((t.pred - off - t.measured).abs())
        cal.append(dict(arm=arm, learner=L, MAE_ge3d_raw=np.mean(raw_ae), MAE_ge3d_calibrated=np.mean(cal_ae)))
    pd.DataFrame(cal).to_csv(os.path.join(OUT, 'lab_calibration.csv'), index=False)
    print('\nLOMO offset calibration (ages >= 3 d):\n', pd.DataFrame(cal).round(2).to_string(index=False))


# ------------------------------------------------------------------ audit
def cmd_audit(a):
    df = R.load_data()
    picks = {}

    def get_pick(w):
        """The same 200 records for every model of a window (arms and learners are then paired)."""
        if w not in picks:
            pool_ = df[df.Age <= CUT[w]]
            r_ = np.random.RandomState(7 + sum(map(ord, w)))
            picks[w] = pool_.iloc[r_.choice(len(pool_), size=min(200, len(pool_)), replace=False)]
        return picks[w]

    ages_all = sorted(df.Age.unique())
    res = []
    for fn in sorted(os.listdir(DEP)):
        rec = joblib.load(os.path.join(DEP, fn))
        if rec['learner'] not in R.BOOSTERS:
            continue
        w = rec['window']
        pick = get_pick(w)
        base = pick[R.RAW[:7] + ['Age']].reset_index(drop=True)
        for sweep, col, sign in [('water_local', 'Water', -1), ('water_wide', 'Water', -1),
                                 ('cement_local', 'Cement', +1), ('cement_wide', 'Cement', +1),
                                 ('age', 'Age', +1)]:
            blocks = []
            for j, row in base.iterrows():
                if sweep.endswith('local'):
                    grid = row[col] * np.linspace(0.85, 1.15, 21)
                elif sweep == 'water_wide':
                    grid = np.linspace(130, 230, 21)
                elif sweep == 'cement_wide':
                    grid = np.linspace(150, 500, 21)
                else:
                    grid = np.array([x for x in ages_all if x <= CUT[w]], float)
                blk = pd.DataFrame([row] * len(grid)).reset_index(drop=True)
                blk[col] = grid
                blk['_id'] = j
                blocks.append(blk)
            big = R.add_features(pd.concat(blocks, ignore_index=True))   # derived features recomputed at every step
            pred = predict(rec, big)
            big['pred'] = pred
            viol, mx, tot = [], [], []
            for j, g in big.groupby('_id'):
                step = np.diff(g.pred.values) * sign                        # negative = physically wrong direction
                bad = -step[step < 0]
                viol.append(len(bad) > 0 and bad.max() > 1e-9)
                mx.append(bad.max() if len(bad) else 0.0)
                tot.append(bad.sum() if len(bad) else 0.0)
            viol, mx = np.array(viol), np.array(mx)
            res.append(dict(arm=rec['arm'], window=w, learner=rec['learner'], sweep=sweep,
                            pct_any=100 * viol.mean(), pct_gt_0p1MPa=100 * (mx > 0.1).mean(),
                            pct_gt_0p5MPa=100 * (mx > 0.5).mean(),
                            max_step_MPa=mx.max(), mean_total_violation_MPa=np.mean(tot)))
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(OUT, 'audit.csv'), index=False)
    pd.set_option('display.width', 200, 'display.max_rows', 300)
    print(r.round(2).to_string(index=False))


# ------------------------------------------------------------------ nearest neighbour
def cmd_nn(a):
    df = R.load_data()
    mixes = df.drop_duplicates('mix')[R.MIX].reset_index(drop=True)
    mu, sd = mixes.mean(), mixes.std()
    Z = ((mixes - mu) / sd).values
    lab = pd.DataFrame([dict(name=k, **{c: v for c, v in {**{kk: vv for kk, vv in d.items() if kk != 'meas'}, **COMMON}.items()}) for k, d in LAB.items()])
    ZL = ((lab[R.MIX] - mu) / sd).values
    D = np.sqrt(((ZL[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    scm = ((mixes.Slag > 0) | (mixes.FlyAsh > 0)).values
    pair = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(pair, np.inf)
    out = dict(n_unique_uci_mixes=int(len(mixes)),
               lab_to_nearest_uci={n: float(D[i].min()) for i, n in enumerate(lab.name)},
               lab_to_nearest_uci_scm_only={n: float(D[i][scm].min()) for i, n in enumerate(lab.name)},
               lab_to_all_uci_median={n: float(np.median(D[i])) for i, n in enumerate(lab.name)},
               uci_loo_nearest_median=float(np.median(pair.min(1))),
               uci_loo_nearest_q25_q75=[float(np.percentile(pair.min(1), 25)), float(np.percentile(pair.min(1), 75))],
               method='Euclidean distance in the 7-component (kg/m3) space, each component standardised with the mean and SD of the unique UCI mixes (age excluded)')
    json.dump(out, open(os.path.join(OUT, 'nn.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['deploy', 'lab', 'audit', 'nn'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=THREADS)
    ap.add_argument('--trials', type=int, default=30)
    a = ap.parse_args()
    {'deploy': cmd_deploy, 'lab': cmd_lab, 'audit': cmd_audit, 'nn': cmd_nn}[a.cmd](a)
