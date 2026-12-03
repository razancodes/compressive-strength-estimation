"""
Figures of the paper  ->  manuscript_latex/figures/*.pdf (+ 300 dpi png).
Journal style: Arial/Helvetica, no title inside the figure, panel labels (a), (b), colour-blind-safe palette.
"""
import os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, 'analysis')
RES = os.path.join(HERE, 'results')
OUTD = os.path.normpath(os.path.join(HERE, '..', '..', 'manuscript_latex', 'figures'))
os.makedirs(OUTD, exist_ok=True)

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
                     'mathtext.bf': 'Arial:bold', 'mathtext.default': 'regular',
                     'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 7.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 120,
                     'axes.linewidth': 0.7})
# Okabe-Ito
C = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'verm': '#D55E00', 'sky': '#56B4E9',
     'pink': '#CC79A7', 'yellow': '#F0E442', 'grey': '#7f7f7f', 'black': '#222222'}
LC = {'XGBoost': C['orange'], 'CatBoost': C['blue'], 'LightGBM': C['green'], 'RF': C['pink'],
      'LR_eng': C['grey'], 'LR_raw': C['sky']}
WN = {'W3': r'$\leq$3 d', 'W7': r'$\leq$7 d', 'W14': r'$\leq$14 d', 'Full': 'Full'}


def rd(name):
    p = os.path.join(AN, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    fig.savefig(os.path.join(OUTD, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUTD, name + '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def panel(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='right')


# ------------------------------------------------------------------ Fig 1 workflow
def fig_workflow():
    fig, ax = plt.subplots(figsize=(5.0, 6.3))
    ax.set_xlim(0, 100); ax.set_ylim(-6, 126); ax.axis('off')

    def box(x, y, w, h, t, fc, fs=7.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=C['black'], lw=0.7))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, lw=0.8, color=C['black']))

    blue, orange, green, grey = '#DCEBF7', '#FBE9C8', '#D8EFE6', '#EEEEEE'
    ax.text(1, 121.5, 'Benchmark analysis (UCI)', fontsize=8, fontweight='bold')
    box(1, 102, 46, 15, 'UCI dataset: 1,030 records\n- 25 duplicates = 1,005 records\n(427 distinct mixtures)', grey)
    box(53, 102, 46, 15, 'Features: 8 raw + 9 ratios\nage = raw age\nwindows W3, W7, W14, Full', grey)
    arrow(47.3, 109.5, 52.7, 109.5)
    box(1, 80, 46, 18, 'Folds: 5 outer, several seeds\nR random rows\nM exact-mixture groups\nF mixture-family groups', blue)
    box(53, 80, 46, 18, 'Nested tuning: inner grouped\n3-fold CV, 30 Optuna trials\nXGBoost, CatBoost, LightGBM,\nRF, linear, constant', blue)
    arrow(24, 101.7, 24, 98.3); arrow(76, 101.7, 76, 98.3)
    box(1, 60, 46, 15, 'Q1 Age windows\nwindow vs full-window model\non identical test rows', orange)
    box(53, 60, 46, 15, 'Q2 Monotonic constraints\nU, C (feature-level), R (raw);\nR$_u$ control; audit', orange)
    box(1, 40, 46, 15, 'Q3 Interpretation\nTreeSHAP on held-out folds;\nstability across folds, seeds', orange)
    box(53, 40, 46, 15, 'Q4 Validation protocol\nR vs M vs F\nsame learner, same budget', orange)
    arrow(24, 79.7, 24, 75.3); arrow(76, 79.7, 76, 75.3)
    ax.text(1, 33.5, 'Independent laboratory programme', fontsize=8, fontweight='bold')
    box(1, 14, 46, 15, '4 M40 mixes: OPC, GGBFS,\nfly ash, ternary; 1-28 d\n(20 values, unreplicated)', green)
    box(53, 14, 46, 15, 'Deployed models: tuned once\nper window; age routed to\nits window', green)
    arrow(47.3, 21.5, 52.7, 21.5)
    box(1, -4, 46, 15, 'Reference predictors: age mean,\nW/B + Eurocode 2,\nEC2 from measured 28 d', green)
    box(53, -4, 46, 15, 'Q5 Laboratory comparison\nerrors by age\n(descriptive only)', orange)
    arrow(47.3, 3.5, 52.7, 3.5); arrow(76, 13.7, 76, 11.3)
    save(fig, 'Fig1_workflow')


# ------------------------------------------------------------------ Fig 2 leakage ladder
def fig_ladder():
    t = rd('table_ladder.csv')
    if t is None or 'rmse_R' not in t:
        return
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.9))
    wins = ['W3', 'Full']
    cols = {'R': C['verm'], 'M': C['blue'], 'F': C['green']}
    names = {'R': 'R random rows', 'M': 'M exact-mixture groups', 'F': 'F mixture-family groups'}
    for ax, metric, lab in ((axes[0], 'r2', r'Pooled out-of-fold $R^2$'), (axes[1], 'rmse', 'Pooled out-of-fold RMSE (MPa)')):
        x = np.arange(len(wins)); wdt = 0.26
        for k, tag in enumerate('RMF'):
            vals, errs = [], []
            for w in wins:
                d = t[(t.window == w) & (t.learner == 'XGBoost')]
                v = d.iloc[0].get(f'{metric}_{tag}', np.nan) if not d.empty else np.nan
                e = d.iloc[0].get(f'{metric}_{tag}_sd', np.nan) if not d.empty else np.nan
                vals.append(v); errs.append(e)
            ax.bar(x + (k - 1) * wdt, vals, wdt, yerr=errs, color=cols[tag], label=names[tag], capsize=2, error_kw={'lw': 0.7})
        ax.set_xticks(x); ax.set_xticklabels([WN[w] for w in wins]); ax.set_xlabel('Age window'); ax.set_ylabel(lab)
    axes[0].set_ylim(0.4, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    panel(axes[0], '(a)'); panel(axes[1], '(b)')
    save(fig, 'Fig2_leakage_ladder')


# ------------------------------------------------------------------ Fig 3 window vs full
def fig_window():
    p = rd('table_paired.csv')
    if p is None:
        return
    p = p[p.kind == 'window_vs_full']
    if p.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.6), sharex=False)
    learners = ['XGBoost', 'CatBoost', 'LightGBM', 'RF', 'LR_eng']
    lab = {'XGBoost': 'XGBoost', 'CatBoost': 'CatBoost', 'LightGBM': 'LightGBM', 'RF': 'Random forest', 'LR_eng': 'Linear'}
    for ax, w, s in zip(axes, ['W3', 'W7', 'W14'], ['(a)', '(b)', '(c)']):
        d = p[p.window == w].set_index('learner').reindex(learners)
        y = np.arange(len(learners))[::-1]
        ax.axvline(0, color=C['black'], lw=0.7, ls='--')
        ax.errorbar(d.diff_a_minus_b, y, xerr=d.ci95, fmt='o', color=C['blue'], ecolor=C['blue'], capsize=2, ms=4, lw=0.9)
        ax.set_yticks(y); ax.set_yticklabels([lab[l] for l in learners] if w == 'W3' else [''] * len(learners))
        ax.set_xlabel('Difference (MPa)')
        ax.set_title(f'Records {WN[w]}', fontsize=8)
        panel(ax, s)
    fig.tight_layout()
    save(fig, 'Fig3_window_vs_full')


# ------------------------------------------------------------------ Fig 4 constraints
def fig_constraints():
    p = rd('table_paired.csv'); a = rd('audit.csv')
    if p is None and a is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 3.4), gridspec_kw={'width_ratios': [1, 1.15]})
    ax = axes[0]
    if p is not None:
        q = p[(p.kind == 'arm') & (p.window == 'Full')]
        rows = []
        for L in ['XGBoost', 'LightGBM', 'CatBoost']:
            for a_, b_, lab in (('C', 'U', 'C - U'), ('R', 'U', 'R - U')):
                r = q[(q.learner == L) & (q.comparison == f'{L} Full: arm {a_} - arm {b_}')]
                if not r.empty:
                    rows.append((f'{L}  {lab}', r.iloc[0].diff_a_minus_b, r.iloc[0].ci95, LC[L]))
        y = np.arange(len(rows))[::-1]
        ax.axvline(0, color=C['black'], lw=0.7, ls='--')
        for yy, (n, m, ci, c) in zip(y, rows):
            ax.errorbar(m, yy, xerr=ci, fmt='o', color=c, capsize=2, ms=4, lw=0.9)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
        ax.set_xlabel('Change in RMSE vs unconstrained (MPa)')
        ax.set_xlim(-0.6, 1.2)
    panel(ax, '(a)')
    ax = axes[1]
    if a is not None:
        sw = [('water_local', 'Water\n$\\pm$15%'), ('cement_local', 'Cement\n$\\pm$15%'), ('water_wide', 'Water\nwide'), ('cement_wide', 'Cement\nwide')]
        x = np.arange(len(sw)); wdt = 0.3
        for k, (arm, c) in enumerate((('U', C['verm']), ('C', C['orange']), ('R', C['green']))):
            vals = []
            for s_, _ in sw:
                d = a[(a.window == 'Full') & (a.arm == arm) & (a.sweep == s_)]
                vals.append(d.pct_gt_0p5MPa.mean() if not d.empty else np.nan)
            bars = ax.bar(x + (k - 1) * wdt, vals, wdt, color=c, label={'U': 'U unconstrained', 'C': 'C feature-level', 'R': 'R raw-variable'}[arm])
            for xb, v in zip(x + (k - 1) * wdt, vals):
                if not np.isnan(v):
                    ax.text(xb, v + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=7.5, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([n for _, n in sw])
        ax.set_ylabel('Records with a wrong-direction step\n> 0.5 MPa (%)')
        ax.set_ylim(0, 150); ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.legend(frameon=False, loc='upper center', ncol=1, fontsize=7.5, handlelength=1.2)
    panel(ax, '(b)')
    fig.tight_layout()
    save(fig, 'Fig4_constraints')


# ------------------------------------------------------------------ Fig 5 SHAP
def fig_shap():
    g = rd('shap_groups.csv'); f = rd('shap_features.csv')
    if g is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 3.3), gridspec_kw={'width_ratios': [1.1, 1]})
    ax = axes[0]
    groups =['Water / W-B', 'Binder / cement / SCM', 'Age', 'Aggregate', 'Admixture']
    gc = [C['blue'], C['orange'], C['verm'], C['green'], C['pink']]
    wins = ['W3', 'W7', 'W14', 'Full']
    x = np.arange(len(wins)); wdt = 0.16
    for k, gr in enumerate(groups):
        vals, errs = [], []
        for w in wins:
            d = g[(g.window == w) & (g.learner == 'CatBoost') & (g.group == gr)]
            vals.append(d.mean_abs_shap.iloc[0] if not d.empty else np.nan)
            errs.append(d.sd.iloc[0] if not d.empty else np.nan)
        ax.bar(x + (k - 2) * wdt, vals, wdt, yerr=errs, color=gc[k], label=gr, capsize=1.5, error_kw={'lw': 0.6})
    ax.set_xticks(x); ax.set_xticklabels([WN[w] for w in wins]); ax.set_xlabel('Age window (CatBoost)')
    ax.set_ylabel('Mean |SHAP| of feature group (MPa)')
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc='lower center', ncol=3, frameon=False, fontsize=7.5)
    panel(ax, '(a)')
    ax = axes[1]
    if f is not None:
        d = f[(f.window == 'Full') & (f.learner == 'CatBoost')].sort_values('mean_abs_shap', ascending=False).head(8)[::-1]
        pretty = {'W_B': 'W/B', 'Agg_Binder': 'Aggregate/binder', 'SCM_ratio': 'SCM ratio', 'FlyAsh_ratio': 'Fly ash ratio',
                  'GGBS_ratio': 'GGBFS ratio', 'SP_per_binder': 'SP/binder', 'FineAgg_ratio': 'Fine agg. fraction',
                  'Total_Agg': 'Total aggregate', 'CoarseAgg': 'Coarse aggregate', 'FineAgg': 'Fine aggregate',
                  'FlyAsh': 'Fly ash', 'Slag': 'GGBFS', 'SP': 'Superplasticiser'}
        ax.barh([pretty.get(n, n) for n in d.feature], d.mean_abs_shap, xerr=d.sd, color=C['blue'], capsize=1.5, error_kw={'lw': 0.6})
        ax.set_xlabel('Mean |SHAP| (MPa)')
    panel(ax, '(b)')
    fig.subplots_adjust(wspace=0.95, bottom=0.30, left=0.11, right=0.97, top=0.93)
    save(fig, 'Fig5_shap')


# ------------------------------------------------------------------ Fig 6 laboratory transfer
def fig_lab():
    r = rd('lab_routed.csv')
    if r is None:
        return
    mixes = ['Control (OPC)', 'Binary GGBFS', 'Binary fly ash', 'Ternary']
    fig, axg = plt.subplots(2, 3, figsize=(5.0, 4.3))
    axes = list(axg.ravel())
    for ax, m, s in zip(axes[:4], mixes, ['(a)', '(b)', '(c)', '(d)']):
        d = r[r.mix == m]
        meas = d[(d.arm == 'baseline') & (d.learner == 'Const_global')].sort_values('age')
        ax.plot(meas.age, meas.measured, 'k-o', ms=3.5, lw=1.1, label='Measured')
        for L, c in (('CatBoost', C['blue']), ('XGBoost', C['orange']), ('LightGBM', C['green'])):
            q = d[(d.arm == 'U') & (d.learner == L)].sort_values('age')
            ax.plot(q.age, q.pred, '-s', color=c, ms=3, lw=0.8, label=L)
        q = d[(d.arm == 'baseline') & (d.learner == 'WB+EC2_s0.20')].sort_values('age')
        ax.plot(q.age, q.pred, '--', color=C['verm'], lw=1, label='W/B + EC2')
        ax.set_title(m, fontsize=8); ax.set_xlabel('Age (d)'); panel(ax, s)
        if s in ('(a)', '(d)'):
            ax.set_ylabel('Strength (MPa)')
    ax = axes[4]
    ages = [1, 3, 7, 14, 28]
    for L, c, ls in (('CatBoost', C['blue'], '-'), ('XGBoost', C['orange'], '-'), ('LightGBM', C['green'], '-')):
        q = r[(r.arm == 'U') & (r.learner == L)]
        ax.plot(ages, [q[q.age == a].err.abs().mean() for a in ages], ls, marker='s', color=c, ms=3, lw=0.8)
    for L, c, ls, lab in (('AgeMean_UCI', C['grey'], ':', 'UCI age mean'), ('WB+EC2_s0.20', C['verm'], '--', 'W/B + EC2')):
        q = r[(r.arm == 'baseline') & (r.learner == L)]
        ax.plot(ages, [q[q.age == a].err.abs().mean() for a in ages], ls, color=c, lw=1, label=lab)
    ax.set_xlabel('Age (d)'); ax.set_ylabel('MAE over 4 mixes (MPa)'); panel(ax, '(e)')
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax.get_legend_handles_labels()
    keep = [(h, l) for h, l in zip(h2, l2) if l == 'UCI age mean']
    axes[5].axis('off')
    axes[5].legend(h1 + [k[0] for k in keep], l1 + [k[1] for k in keep], loc='center', frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, 'Fig6_lab_transfer')


# ------------------------------------------------------------------ Fig S1 parity
def fig_parity():
    fs = glob.glob(os.path.join(RES, 's0_U_Full_CatBoost_f*.json'))
    if not fs:
        return
    y, p, a = [], [], []
    for f in fs:
        r = json.load(open(f)); y += r['y_true']; p += r['y_pred']; a += r['age']
    y, p, a = map(np.array, (y, p, a))
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    sc = ax.scatter(y, p, c=np.log10(a), s=7, cmap='viridis', alpha=0.8, lw=0)
    lim = [0, 90]; ax.plot(lim, lim, 'k--', lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Measured strength (MPa)'); ax.set_ylabel('Predicted strength (MPa)')
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03); cb.set_label('log$_{10}$ age (d)')
    save(fig, 'FigS1_parity')


if __name__ == '__main__':
    for fn in (fig_workflow, fig_ladder, fig_window, fig_constraints, fig_shap, fig_lab, fig_parity):
        try:
            fn()
        except Exception as e:
            print('FAILED', fn.__name__, repr(e))
