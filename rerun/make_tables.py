"""
Generate the LaTeX tables of the paper from rerun/analysis/*.csv  ->  manuscript_latex/tables/*.tex
Nothing is typed by hand except the static tables (hyperparameter ranges, laboratory mixes).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, 'analysis')
OUTD = os.path.normpath(os.path.join(HERE, '..', '..', 'manuscript_latex', 'tables'))
os.makedirs(OUTD, exist_ok=True)

LL = {'XGBoost': 'XGBoost', 'CatBoost': 'CatBoost', 'LightGBM': 'LightGBM', 'RF': 'Random forest',
      'LR_eng': r'LR$_\mathrm{eng}$', 'LR_raw': r'LR$_\mathrm{raw}$', 'Const': 'Constant'}
WL = {'W3': r'$\leq 3$ d', 'W7': r'$\leq 7$ d', 'W14': r'$\leq 14$ d', 'Full': 'Full'}


def read(name):
    p = os.path.join(AN, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def pm(m, s, d=2):
    if pd.isna(m):
        return '--'
    return f'{m:.{d}f}'.replace('-', '$-$') + (f' $\\pm$ {s:.{d}f}' if not pd.isna(s) else '')


def sg(x, d=2):
    return '--' if pd.isna(x) else f'{x:+.{d}f}'.replace('-', '$-$')


def pv(p):
    if pd.isna(p):
        return '--'
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def write(name, caption, label, header, rows, colspec, note=None, small=True, colsep=2.5):
    s = ['\\begin{table}[!t]', f'\\caption{{{caption}}}\\label{{{label}}}']
    if small:
        s += ['\\scriptsize', '\\setlength{\\tabcolsep}{%gpt}' % colsep]
    s += ['\\begin{tabular}{' + colspec + '}', '\\toprule', header, '\\midrule']
    s += rows
    s += ['\\bottomrule', '\\end{tabular}']
    if note:
        s.append(f'\\par\\smallskip\\footnotesize {note}')
    s.append('\\end{table}')
    open(os.path.join(OUTD, name), 'w', encoding='utf8').write('\n'.join(s) + '\n')
    print('wrote', name)


# ------------------------------------------------------------------ static / data tables
def tab_data():
    t = read('table1.csv')
    if t is None:
        return
    names = {'Cement': ('Cement', 'kg/m$^3$'), 'Slag': ('GGBFS', 'kg/m$^3$'), 'FlyAsh': ('Fly ash', 'kg/m$^3$'),
             'Water': ('Water', 'kg/m$^3$'), 'SP': ('Superplasticiser', 'kg/m$^3$'),
             'CoarseAgg': ('Coarse aggregate', 'kg/m$^3$'), 'FineAgg': ('Fine aggregate', 'kg/m$^3$'),
             'Age': ('Age', 'd'), 'Strength': ('Compressive strength', 'MPa')}
    rows = []
    for _, r in t.iterrows():
        n, u = names[r.variable]
        rows.append(f"{n} & {u} & {r.n1005_min:.1f} & {r.n1005_mean:.1f} & {r.n1005_sd:.1f} & {r.n1005_max:.1f} & "
                    f"{r.n1030_mean:.1f} & {r.n1030_sd:.1f} \\\\")
    write('tab_data.tex',
          'Descriptive statistics of the UCI dataset after removing 25 exact duplicates (1,005 records, used for all modelling) '
          'and of the original 1,030 records (mean and SD only)',
          'tab:data',
          r'Variable & Unit & Min & Mean & SD & Max & Mean (1,030) & SD (1,030) \\',
          rows, 'llrrrrrr',
          note='GGBFS, ground granulated blast furnace slag. All variables have 1,005 values (1,030 in the last two columns).')


def tab_hp():
    rows = [
        r'XGBoost & max depth 3--10; learning rate 0.01--0.3 (log); 100--1,000 trees; subsample 0.5--1; column sample 0.5--1; L1 0--2; L2 0--10; histogram method \\',
        r'CatBoost & depth 4--8; learning rate 0.01--0.3 (log); 100--1,000 iterations; L2 leaf regularisation 1--10; bagging temperature 0--1; random strength 0--2 \\',
        r'LightGBM & leaves 15--127; learning rate 0.01--0.3 (log); 100--1,000 trees; min.\ child samples 10--50; column sample 0.5--1; L1 0--2; L2 0--10 \\',
        r'Random forest & 300 trees; max depth 4--20; min.\ leaf size 1--5; max.\ feature fraction 0.3--1 (15 trials) \\',
    ]
    write('tab_hp.tex', 'Hyperparameter search ranges (30 tuning trials per run for the boosters)', 'tab:hp',
          r'Learner & Search range \\', rows, 'lp{9.6cm}')


def tab_lab_mix():
    rows = [
        r'Control (OPC) & 390.6 & 0 & 0 & 156.24 & 3.12 & 390.6 & 0.400 & 0 \\',
        r'Binary GGBFS & 315 & 75 & 0 & 156.24 & 3.12 & 390.0 & 0.401 & 19.2 \\',
        r'Binary fly ash & 351 & 0 & 39 & 156.24 & 3.12 & 390.0 & 0.401 & 10.0 \\',
        r'Ternary & 276 & 75 & 39 & 156.24 & 3.12 & 390.0 & 0.401 & 29.2 \\',
    ]
    write('tab_lab_mix.tex',
          'Mix proportions (kg/m$^3$) of the four laboratory mixes; all have 1,085 kg/m$^3$ coarse and 738 kg/m$^3$ fine aggregate',
          'tab:lab',
          r'Mix & Cement & GGBFS & Fly ash & Water & SP & Binder & W/B & SCM (\% of binder) \\',
          rows, 'lrrrrrrrr',
          note='SP, superplasticiser; W/B, water-to-binder ratio. Nominal replacement levels were 20\\% GGBFS, 10\\% fly ash and 10\\% + 20\\% for the ternary mix.')


# ------------------------------------------------------------------ results tables
def tab_ladder():
    t = read('table_ladder.csv')
    if t is None or 'rmse_R' not in t:
        return
    rows = []
    for w in ['W3', 'Full']:
        first = True
        for L in ['XGBoost', 'LightGBM', 'RF', 'LR_eng']:
            r = t[(t.window == w) & (t.learner == L)]
            if r.empty or pd.isna(r.iloc[0].get('rmse_F')):
                continue
            r = r.iloc[0]
            tags = ['R', 'M', 'F05', 'F', 'F125']
            c_r2 = [pm(r.get(f'r2_{tg}'), r.get(f'r2_{tg}_sd'), 3).replace(' $\\pm$ ', '$\\pm$') for tg in tags]
            c_rm = [pm(r.get(f'rmse_{tg}'), r.get(f'rmse_{tg}_sd'), 2).replace(' $\\pm$ ', '$\\pm$') for tg in tags]
            lab = f"\\multirow{{8}}{{*}}{{{WL[w]}}}" if first else ''
            nm = 'RF' if L == 'RF' else LL[L]
            rows.append(f"{lab} & {nm} $R^2$ & " + ' & '.join(c_r2) + r' \\')
            rows.append(f" & {nm} RMSE & " + ' & '.join(c_rm) + r' \\')
            first = False
        rows.append(r'\addlinespace[2pt]')
    write('tab_ladder.tex',
          'Dependence on the fold-assignment protocol: pooled out-of-fold $R^2$ and RMSE (MPa) of XGBoost, LightGBM, the random forest (RF) and the linear model (LR$_\\mathrm{eng}$) under three fold-assignment '
          'protocols that differ only in how records are grouped (R, random rows; M, exact-mixture groups; F, mixture-family groups at the standardised '
          'distance threshold 1.0, with 0.5 and 1.25 as sensitivity checks). Mean $\\pm$ SD over seeds',
          'tab:ladder',
          r'Window & Model & R & M & F (0.5) & F (1.0) & F (1.25) \\',
          rows, 'llccccc', colsep=1.2, note='Each cell uses the same data, features, learner and tuning budget; only the fold assignment differs. The protocols use different partitions of the records, so the comparison is descriptive and not paired. Seeds: M four; R and F (1.0) three; F (0.5) and F (1.25) two (full window only; -- not run). Mean $\\pm$ SD over seeds is a descriptive spread, not a confidence interval.')


def tab_main():
    t = read('table_main.csv')
    if t is None:
        return
    t = t[t.arm == 'U']
    rows = []
    for w in WL:
        first = True
        for L in ['XGBoost', 'CatBoost', 'LightGBM', 'RF', 'LR_eng', 'LR_raw', 'Const']:
            r = t[(t.window == w) & (t.learner == L)]
            if r.empty:
                continue
            r = r.iloc[0]
            lab = f"\\multirow{{7}}{{*}}{{{WL[w]}}}" if first else ''
            rows.append(f"{lab} & {LL[L]} & {pm(r.rmse_pooled_mean, r.rmse_pooled_sd)} & "
                        f"{pm(r.mae_pooled_mean, r.mae_pooled_sd)} & {pm(r.r2_pooled_mean, r.r2_pooled_sd, 3)} \\\\")
            first = False
        rows.append(r'\addlinespace[2pt]')
    write('tab_main.tex',
          'Nested cross-validation results with mixture-grouped folds (protocol M, unconstrained models): pooled out-of-fold RMSE, MAE (MPa) and $R^2$ '
          '(mean $\\pm$ SD over seeds)',
          'tab:main', r'Window & Learner & RMSE & MAE & $R^2$ \\', rows, 'llccc',
          note='No value is marked as best: differences between learners are tested in Table~\\ref{tab:learners}.')


def tab_learners():
    p = read('table_paired.csv')
    if p is None:
        return
    p = p[p.kind == 'learner']
    rows = []
    for w in WL:
        for _, r in p[p.window == w].iterrows():
            rows.append(f"{WL[w]} & {r.learner.replace('LR_eng', 'LR$_\\mathrm{eng}$').replace('LR_raw', 'LR$_\\mathrm{raw}$')} & "
                        f"{r.rmse_a:.2f} & {r.rmse_b:.2f} & {sg(r.diff_a_minus_b)} $\\pm$ {r.ci95:.2f} & {pv(r.p)} \\\\")
        rows.append(r'\addlinespace[2pt]')
    write('tab_learners.tex',
          'Paired comparison of learners (protocol M, unconstrained): mean fold-level RMSE of the first model $a$, of the second model $b$, '
          'and the mean difference $a - b$ with its 95\\% confidence interval from the corrected resampled $t$-test',
          'tab:learners', r'Window & Comparison ($a$ vs $b$) & RMSE $a$ & RMSE $b$ & $a-b$ (MPa) & $p$ \\',
          rows, 'llrrrr', note='Negative differences favour $a$. RMSE values are means of fold-level RMSE and therefore differ slightly from the pooled values of Table~\\ref{tab:main}. The $p$-values are unadjusted; Holm-adjusted values are given in the text and in the data files.')


def tab_window():
    p = read('table_paired.csv')
    if p is None:
        return
    p = p[p.kind == 'window_vs_full']
    rows = []
    for w in ['W3', 'W7', 'W14']:
        for L in ['XGBoost', 'CatBoost', 'LightGBM', 'RF', 'LR_eng']:
            r = p[(p.window == w) & (p.learner == L)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append(f"{WL[w]} & {LL[L]} & {r.rmse_a:.2f} & {r.rmse_b:.2f} & {sg(r.diff_a_minus_b)} $\\pm$ {r.ci95:.2f} & {pv(r.p)} \\\\")
        rows.append(r'\addlinespace[2pt]')
    write('tab_window.tex',
          'Window-specific models versus the single full-window model, evaluated on the same early-age test records (protocol M, unconstrained). '
          'RMSE (MPa) of the window model, of the full-window model, and their mean paired difference with 95\\% interval',
          'tab:window', r'Test records & Learner & Window model & Full model & Difference & $p$ \\',
          rows, 'llrrrr', note='Negative differences mean that the window-specific model is more accurate. RMSE values are means of fold-level RMSE on the stated records and differ slightly from the pooled values of Table~\\ref{tab:main}. The $p$-values are unadjusted; Holm-adjusted values are given in the text.')


def tab_arms():
    p = read('table_paired.csv')
    if p is None:
        return
    p = p[p.kind == 'arm']
    rows = []
    for w in WL:
        for L in ['XGBoost', 'CatBoost', 'LightGBM']:
            cells = []
            for lab in ('C - U', 'R - U', 'R - Ru'):
                a, b = lab.split(' - ')
                r = p[(p.window == w) & (p.learner == L) & (p.comparison == f'{L} {w}: arm {a} - arm {b}')]
                cells.append('--' if r.empty else f"{sg(r.iloc[0].diff_a_minus_b)} $\\pm$ {r.iloc[0].ci95:.2f} ({pv(r.iloc[0].p)})")
            if all(c == '--' for c in cells):
                continue
            rows.append(f"{WL[w]} & {LL[L]} & " + ' & '.join(cells) + r' \\')
        rows.append(r'\addlinespace[2pt]')
    write('tab_arms.tex',
          'Effect of monotonic constraints on accuracy: mean paired difference in fold-level RMSE (MPa, $\\pm$ 95\\% interval; $p$ in parentheses) '
          'between configurations (U, unconstrained; C, feature-level constraints; R, raw-variable constraints; R$_\\mathrm{u}$, raw inputs unconstrained)',
          'tab:arms', r'Window & Learner & C $-$ U & R $-$ U & R $-$ R$_\mathrm{u}$ \\', rows, 'llccc',
          note='Positive values mean the first configuration is less accurate. CatBoost was not cross-validated on the constrained arms (computational cost), so only XGBoost and LightGBM are shown.')


def tab_audit():
    a = read('audit.csv')
    if a is None:
        return
    sweeps = [('water_local', 'W $\\pm$15\\%'), ('cement_local', 'C $\\pm$15\\%'),
              ('water_wide', 'W wide'), ('cement_wide', 'C wide'), ('age', 'Age')]
    rows = []
    for w in ['Full', 'W3']:
        for arm in ['U', 'C', 'R']:
            for L in ['XGBoost', 'CatBoost', 'LightGBM']:
                cells = []
                for sw, _ in sweeps:
                    r = a[(a.window == w) & (a.arm == arm) & (a.learner == L) & (a.sweep == sw)]
                    cells.append('--' if r.empty else f"{r.iloc[0].pct_gt_0p5MPa:.0f} ({r.iloc[0].max_step_MPa:.1f})")
                rows.append(f"{WL[w]} & {arm} & {LL[L]} & " + ' & '.join(cells) + r' \\')
        rows.append(r'\addlinespace[2pt]')
    write('tab_audit.tex',
          'Monotonicity audit of the deployed boosters: share of the same 200 records per window (\\%) whose response to the swept raw input has a step of more than '
          '0.5 MPa in the physically wrong direction, with the largest such step in MPa in parentheses',
          'tab:audit', r'Window & Config. & Learner & ' + ' & '.join(n for _, n in sweeps) + r' \\',
          rows, 'lllrrrrr',
          note='W, water; C, cement. Derived features were recomputed at every step. The $\\pm$15\\% sweeps change one variable by 15\\% around a real record; the wide sweeps (water 130--230, cement 150--500 kg/m$^3$) leave the data range; age is swept over the ages present in the window. U, unconstrained; C, feature-level constraints; R, raw-variable constraints (CatBoost only unconstrained).')


def tab_lab():
    r = read('lab_routed.csv')
    if r is None:
        return
    sel = [('U', 'CatBoost', 'CatBoost (routed)'), ('U', 'XGBoost', 'XGBoost (routed)'), ('U', 'LightGBM', 'LightGBM (routed)'),
           ('baseline', 'Const_global', 'Global UCI mean'), ('baseline', 'AgeMean_UCI', 'UCI mean at same age'),
           ('baseline', 'WB+EC2_s0.20', 'W/B + EC2 ($s=0.20$)'),
           ('baseline', 'EC2_known28_s0.20', 'EC2 from measured 28 d ($s=0.20$)')]
    rows = []
    for arm, L, lab in sel:
        d = r[(r.arm == arm) & (r.learner == L)]
        if d.empty:
            continue
        cells = [f"{d[d.age == a].err.abs().mean():.1f}" for a in (1, 3, 7, 14, 28)]
        g = d[(d.age >= 3) & (d.age <= 14)]
        rows.append(f"{lab} & " + ' & '.join(cells) + f" & {g.err.abs().mean():.1f} & {sg(g.err.mean(), 1)} \\\\")
    sp = read('lab_seed_spread.csv')
    sdnote = ''
    if sp is not None:
        try:
            s2 = pd.read_csv(os.path.join(AN, 'lab_seed_spread.csv'), header=[0, 1], index_col=0)
            sds = s2[('MAE_ge3d', 'std')]
            sdnote = (' The boosters are averages over 10 model seeds; the seed-to-seed SD of their mean absolute error for ages $\\geq 3$ d is '
                      f'{sds.min():.1f}--{sds.max():.1f} MPa, so differences between boosters of that size are not interpretable.')
        except Exception:
            pass
    write('tab_lab.tex',
          'Laboratory transfer test: mean absolute error (MPa) over the four mixes at each age, and mean absolute error and bias for 3--14 d. '
          'Models were trained on UCI data only',
          'tab:labres', r'Predictor & 1 d & 3 d & 7 d & 14 d & 28 d & MAE 3--14 d & Bias 3--14 d \\',
          rows, 'lrrrrrrr',
          note='n = 4 mixes per age, one unreplicated cube value each; the table is descriptive and does not rank models. "Routed" means each age uses the window that contains it. '
               'EC2, Eurocode 2 time function. The last two columns exclude 28 d because the EC2 reference that uses the measured 28-d value is exact there by construction.' + sdnote)


def tab_lab_values():
    r = read('lab_routed.csv')
    if r is None:
        return
    mixes = ['Control (OPC)', 'Binary GGBFS', 'Binary fly ash', 'Ternary']
    rows = []
    for m in mixes:
        d = r[r.mix == m]
        meas = d[(d.arm == 'baseline') & (d.learner == 'Const_global')].set_index('age').measured
        rows.append(f"\\multirow{{4}}{{*}}{{{m}}} & Measured & " + ' & '.join(f"{meas[a]:.2f}" for a in (1, 3, 7, 14, 28)) + r' \\')
        for L in ['CatBoost', 'XGBoost', 'LightGBM']:
            q = d[(d.arm == 'U') & (d.learner == L)].set_index('age')
            cells = [f"{q.loc[a].pred:.1f} ({q.loc[a].pred_sd:.1f})" for a in (1, 3, 7, 14, 28)]
            rows.append(f" & {L} & " + ' & '.join(cells) + r' \\')
        rows.append(r'\addlinespace[2pt]')
    write('tab_lab_values.tex',
          'Measured compressive strength (MPa; one reported value per mix and age) and predictions of the three boosters trained on UCI data only '
          '(mean of ten model seeds, SD in parentheses; each age routed to its window)',
          'tab:labvalues', r'Mix & & 1 d & 3 d & 7 d & 14 d & 28 d \\', rows, 'llccccc',
          note='The individual cube results, the number of cubes per age and the curing temperature were not recorded.')


def tab_lab_between():
    b = read('lab_between_mix.csv')
    if b is None:
        return
    sel = [('U', 'CatBoost', 'CatBoost'), ('U', 'XGBoost', 'XGBoost'), ('U', 'LightGBM', 'LightGBM'), ('U', 'RF', 'Random forest'),
           ('U', 'LR_eng', 'Linear (17 + ln age)'), ('baseline', 'WB+EC2_s0.20', 'W/B + Eurocode 2 ($s=0.20$)')]
    rows = []
    for arm, L, lab in sel:
        cells = []
        for age in (7, 28):
            d = b[(b.arm == arm) & (b.learner == L) & (b.age == age)]
            if d.empty:
                cells += ['--', '--', '--']
                continue
            d = d.iloc[0]
            cells += [f"{d.pred_spread:.1f}", '--' if pd.isna(d.spearman) else sg(d.spearman, 1), f"{d.err_sd_across_mixes:.1f}"]
        rows.append(f"{lab} & " + ' & '.join(cells) + r' \\')
    m = b[b.age.isin([7, 28])].drop_duplicates('age').set_index('age')
    ref = ' & '.join(f"{m.loc[a].measured_spread:.1f} & 1.0 & {m.loc[a].oracle_const_MAE:.1f}" for a in (7, 28)) if len(m) == 2 else ''
    rows.append(r'\midrule')
    rows.append(f"Measured / oracle constant & {ref} \\\\")
    write('tab_lab_between.tex',
          'Do the models separate the four laboratory mixes? Spread of the four predictions (MPa), Spearman rank correlation with the measured order, and standard deviation across mixes of the prediction error (MPa), at 7 and 28 d',
          'tab:labbetween',
          r' & \multicolumn{3}{c}{7 d} & \multicolumn{3}{c}{28 d} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} Predictor & Spread & $\rho$ & Error SD & Spread & $\rho$ & Error SD \\',
          rows, 'lrrrrrr',
          note='The last row gives the measured spread, a perfect rank correlation, and the mean absolute error of an oracle that predicts the mean measured strength at that age for every mix. With four mixes the rank correlation is only descriptive.')


def tab_shap():
    g = read('shap_groups.csv')
    if g is None:
        return
    groups = ['Water / W-B', 'Binder / cement / SCM', 'Age', 'Aggregate', 'Admixture']
    rows = []
    for w in WL:
        first = True
        for L in ['XGBoost', 'CatBoost', 'LightGBM']:
            d = g[(g.window == w) & (g.learner == L)]
            if d.empty:
                continue
            cells = []
            for gr in groups:
                r = d[d.group == gr]
                cells.append('--' if r.empty else f"{r.iloc[0].mean_abs_shap:.2f}")
            top = d.sort_values('top1_freq', ascending=False).iloc[0]
            short = {'Water / W-B': 'Water, W/B', 'Binder / cement / SCM': 'Binder'}
            lab = f"\\multirow{{3}}{{*}}{{{WL[w]}}}" if first else ''
            rows.append(f"{lab} & {LL[L]} & " + ' & '.join(cells) + f" & {short.get(top.group, top.group)} ({100*top.top1_freq:.0f}\\%) \\\\")
            first = False
        rows.append(r'\addlinespace[2pt]')
    write('tab_shap.tex',
          'Grouped SHAP importance on held-out folds (unconstrained boosters): mean absolute SHAP value of each feature group in MPa '
          'and the group ranked first most often (share of fold--seed units)',
          'tab:shap', r'Window & Learner & Water, W/B & Binder & Age & Aggregate & Admixture & Top group \\',
          rows, 'llrrrrrl',
          note=f'Binder = binder, cement and SCM variables. The SD of each value across seeds and folds ranges from {g.sd.min():.1f} to {g.sd.max():.1f} MPa.')


if __name__ == '__main__':
    for f in (tab_data, tab_hp, tab_lab_mix, tab_ladder, tab_main, tab_learners, tab_window, tab_arms, tab_audit, tab_lab, tab_lab_values, tab_lab_between, tab_shap):
        try:
            f()
        except Exception as e:
            print('FAILED', f.__name__, repr(e))
