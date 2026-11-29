#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Additional validation for Mizutani Y, et al. "Machine learning-based prediction of primary
aldosteronism subtype using comprehensive clinical features", Sci Rep 16, 10071 (2026).

The preprocessing, hyperparameters and importance measures are copied from
PA_differentiation_analysis_refactored.ipynb (the notebook in this repository).

Experiments
    reproduce   Rebuild the 5 models on the original split (random_state=42) and compare
                ROC-AUC, accuracy and the category contributions W_c with the paper.
    repeated    Repeat the 75/25 train/test split R times (seeds 0..R-1) with the same
                hyperparameters. Two preprocessing variants:
                  paper : as in the notebook (imputation on all 274 cases before splitting;
                          train and test standardised separately)
                  fixed : imputation means / age quartiles and the scaler are fitted on the
                          training split only
                Reports the distribution of performance and W_c, how often category B ranks
                1st / top-2, and rank stability across splits (Kendall's W) for categories
                versus individual features.
    null        Permutation null for "W_c just counts features": randomly reassign category
                labels of sizes 23/47/37/89 to the 196 importances and compare the deviation
                d = 1/2 sum_c |W_c - q_c| (q_c = share of features) and W_B with the null.
                --src reproduce : importances of the original split
                --src repeated  : importances averaged over the R splits (paper pipeline)
    shapley     Train RF on all 15 non-empty unions of the categories {A,B,C,D} (same
                hyperparameters as the all-feature RF) over R splits, and decompose ROC-AUC
                into category Shapley values and pairwise Shapley interaction indices.
    catrf       Category-wise RF (the 8 feature sets of the paper) with the paper's per-set
                hyperparameters, over R splits.
    challenge   With / without the challenge tests (category B) on every base set, and the role of
                tumor size (the only CT feature, in category A): paired differences of RF ROC-AUC over the
                same R splits, with the corrected resampled t-test (Nadeau & Bengio, 2003).
    tumor       Tumor size versus the challenge tests: the five models without tumor size (paired with
                `repeated`), and random-forest Shapley values over five groups A' (A without tumor size),
                T (tumor size), B, C, D (all 31 unions).
    missing     Does the group-mean imputation of the challenge tests (category B; 14.8% of the cells missing)
                under-value B? Random forests on A, B and A+B with B (a) imputed as in the notebook,
                (b) left missing (native missing-value support of scikit-learn >= 1.4 and of LightGBM),
                (c) imputed plus missing indicators, and (d) on the 140 cases with no missing B value; and the
                ROC-AUC of the all-case forests on the test cases with and without a missing B value.

Usage (Python 3.11, scikit-learn 1.5.0, LightGBM 4.4.0 -- the versions used in the paper):
    pip install -r requirements.txt
    python validate.py reproduce
    python validate.py repeated --R 100
    python validate.py null --src repeated
    python validate.py shapley --R 100
    python validate.py catrf --R 100
    python validate.py challenge --R 100
    python validate.py tumor --R 100
    python validate.py missing --R 100
Options: --data <csv> (default: ../data/inputs/PA-differentiation-analysis_InputData.csv),
         --out <dir> (default: ./results), --jobs <n>.
"""
import argparse
import itertools
import json
import math
import os
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings('ignore')
HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / 'data' / 'inputs' / 'PA-differentiation-analysis_InputData.csv'
DATA_MD5 = '9c91f0c3e080400e6e7afd04bdc5650f'
SIZES = {'A': 23, 'B': 47, 'C': 37, 'D': 89}
CATS = 'ABCD'
MODELS = ['LR', 'SVM', 'RF', 'GBDT', 'MLP']
OUT = None


def make_model(name, rs=42):
    """Hyperparameters from the notebook (cell 27, grid search on the original training split)."""
    if name == 'LR':
        return LogisticRegression(C=0.1, penalty='l1', solver='liblinear', random_state=rs)
    if name == 'SVM':
        return SVC(C=100, gamma=1e-05, probability=True, random_state=rs)
    if name == 'RF':
        return RandomForestClassifier(max_depth=10, max_features=0.5, min_samples_leaf=5, min_samples_split=2,
                                      n_estimators=70, random_state=rs)
    if name == 'GBDT':
        return LGBMClassifier(bagging_fraction=0.4, bagging_freq=3, feature_fraction=0.8, min_data_in_leaf=10,
                              num_leaves=2, random_state=rs, verbose=-1)
    if name == 'MLP':
        return MLPClassifier(activation='relu', hidden_layer_sizes=(5,), learning_rate_init=0.001, max_iter=2000,
                             random_state=rs, solver='adam', verbose=False)
    raise ValueError(name)


# Per-feature-set RF hyperparameters (notebook cell 53)
CAT_PARAMS = {
    'A': dict(max_depth=5, max_features=0.5, min_samples_leaf=1, min_samples_split=6, n_estimators=70),
    'B': dict(max_depth=10, max_features=0.25, min_samples_leaf=5, min_samples_split=2, n_estimators=30),
    'C': dict(max_depth=5, max_features=0.25, min_samples_leaf=1, min_samples_split=6, n_estimators=50),
    'D': dict(max_depth=10, max_features=0.5, min_samples_leaf=4, min_samples_split=2, n_estimators=30),
    'AB': dict(max_depth=5, max_features=None, min_samples_leaf=4, min_samples_split=2, n_estimators=70),
    'AC': dict(max_depth=5, max_features=0.5, min_samples_leaf=3, min_samples_split=2, n_estimators=10),
    'AD': dict(max_depth=10, max_features=0.5, min_samples_leaf=2, min_samples_split=2, n_estimators=70),
    'ABCD': dict(max_depth=10, max_features=0.5, min_samples_leaf=5, min_samples_split=2, n_estimators=70),
}

# Values reported in the paper (Table 2), used to check the reproduction
PAPER = {
    'auc': {'LR': .920, 'SVM': .932, 'RF': .972, 'GBDT': .929, 'MLP': .926},
    'acc': {'LR': .797, 'SVM': .870, 'RF': .913, 'GBDT': .884, 'MLP': .884},
    'Wc': {'LR': [.611, .311, .025, .053], 'SVM': [.207, .448, .000, .345], 'RF': [.247, .473, .073, .208],
           'GBDT': [.148, .397, .097, .358], 'MLP': [.146, .274, .180, .401]},
}


def load(path):
    raw = pd.read_csv(path)
    df = raw[raw.columns[1:198]].astype(float)
    df = df[~df['THAld'].isnull()].reset_index(drop=True)
    feats = list(df.columns[:-1])
    target = df.columns[-1]
    cat_of, i = {}, 0
    for c in CATS:
        for f in feats[i:i + SIZES[c]]:
            cat_of[f] = c
        i += SIZES[c]
    assert len(feats) == 196 and i == 196
    return df, feats, target, np.array([cat_of[f] for f in feats])


def _age_group(age, q):
    return np.where(age < q[0], 0, np.where(age < q[1], 1, np.where(age < q[2], 2, 3)))


_IMPUTED = {}


def impute_paper(df):
    """Notebook PreProcess: age-quartile x sex group means, computed on all cases before splitting (cached)."""
    if id(df) in _IMPUTED:
        return _IMPUTED[id(df)]
    _IMPUTED[id(df)] = out = _impute_paper(df)
    return out


def _impute_paper(df):
    X = df.copy()
    q = X['age'].describe()[['25%', '50%', '75%']].values
    key = pd.Series(_age_group(X['age'].values, q), index=X.index).astype(str) + '_' + X['sex'].astype(str)
    out = X.groupby(key).transform(lambda s: s.fillna(s.mean()))
    out['sex'] = df['sex']
    return out


def impute_fixed(tr, te):
    """Same imputation, but age quartiles and group means are taken from the training split only."""
    q = tr['age'].describe()[['25%', '50%', '75%']].values
    ktr = pd.Series(_age_group(tr['age'].values, q), index=tr.index).astype(str) + '_' + tr['sex'].astype(str)
    kte = pd.Series(_age_group(te['age'].values, q), index=te.index).astype(str) + '_' + te['sex'].astype(str)
    means, overall = tr.groupby(ktr).mean(), tr.mean()

    def fill(X, k):
        X = X.copy()
        for key in k.unique():
            idx = k[k == key].index
            m = (means.loc[key] if key in means.index else overall).fillna(overall)
            X.loc[idx] = X.loc[idx].fillna(m)
        return X.fillna(overall)
    return fill(tr, ktr), fill(te, kte)


def prepare(df, feats, target, seed, pipe, cols=None):
    cols = feats if cols is None else cols
    if pipe == 'paper':
        data = impute_paper(df)
        Xtr, Xte, ytr, yte = train_test_split(data[feats], data[target], test_size=0.25, random_state=seed)
        Xtr, Xte = Xtr[cols], Xte[cols]
        return StandardScaler().fit_transform(Xtr), StandardScaler().fit_transform(Xte), ytr.values, yte.values
    Xtr, Xte, ytr, yte = train_test_split(df[feats], df[target], test_size=0.25, random_state=seed)
    Xtr, Xte = impute_fixed(Xtr, Xte)
    Xtr, Xte = Xtr[cols], Xte[cols]
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr.values, yte.values


def importance(name, model, Xte, yte, n_rep, rs=42):
    """As in the notebook: |coef| for LR, Gini importance for RF, |permutation importance| on the test split
    for the others; normalised to sum to 1."""
    if name == 'LR':
        w = np.abs(model.coef_).ravel()
    elif name == 'RF':
        w = model.feature_importances_.copy()
    else:
        w = np.abs(permutation_importance(model, Xte, yte, n_repeats=n_rep, random_state=rs).importances_mean)
    s = w.sum()
    return w / s if s > 0 else w


def cat_sum(w, cat):
    return np.array([w[cat == c].sum() for c in CATS])


def one_split(df, feats, target, cat, seed, pipe, n_rep):
    Xtr, Xte, ytr, yte = prepare(df, feats, target, seed, pipe)
    res = {}
    for m in MODELS:
        mdl = make_model(m).fit(Xtr, ytr)
        p = mdl.predict_proba(Xte)[:, 1]
        pred = mdl.predict(Xte)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        w = importance(m, mdl, Xte, yte, n_rep)
        res[m] = {'auc': roc_auc_score(yte, p), 'acc': accuracy_score(yte, pred),
                  'sens': tp / (tp + fn) if tp + fn else float('nan'), 'spec': tn / (tn + fp) if tn + fp else float('nan'),
                  'w': w.tolist(), 'Wc': cat_sum(w, cat).tolist()}
    return seed, res


def kendall_w(R):
    """Kendall's coefficient of concordance for a (raters x items) rank matrix, with tie correction."""
    R = np.asarray(R, float)
    m, n = R.shape
    Rj = R.sum(axis=0)
    S = ((Rj - Rj.mean()) ** 2).sum()
    T = sum(((cnt ** 3 - cnt).sum() for cnt in (np.unique(row, return_counts=True)[1] for row in R)))
    denom = m ** 2 * (n ** 3 - n) - m * T
    return 12 * S / denom if denom > 0 else float('nan')


# ------------------------------------------------------------------ experiments

def exp_reproduce(df, feats, target, cat, args):
    _, res = one_split(df, feats, target, cat, 42, 'paper', 30)
    rows = [{'model': m, 'auc': round(res[m]['auc'], 3), 'auc_paper': PAPER['auc'][m],
             'acc': round(res[m]['acc'], 3), 'acc_paper': PAPER['acc'][m],
             'sens': round(res[m]['sens'], 3), 'spec': round(res[m]['spec'], 3),
             'Wc': [round(x, 3) for x in res[m]['Wc']], 'Wc_paper': PAPER['Wc'][m]} for m in MODELS]
    return {'rows': rows, 'w': {m: dict(zip(feats, res[m]['w'])) for m in MODELS}}


def exp_repeated(df, feats, target, cat, args):
    out = {}
    for pipe in ('paper', 'fixed'):
        t0 = time.time()
        runs = dict(Parallel(n_jobs=args.jobs)(delayed(one_split)(df, feats, target, cat, s, pipe, args.nrep)
                                               for s in range(args.R)))
        summ = {}
        for m in MODELS:
            auc = np.array([runs[s][m]['auc'] for s in runs])
            acc = np.array([runs[s][m]['acc'] for s in runs])
            sens = np.array([runs[s][m]['sens'] for s in runs])
            spec = np.array([runs[s][m]['spec'] for s in runs])
            Wc = np.array([runs[s][m]['Wc'] for s in runs])
            w = np.array([runs[s][m]['w'] for s in runs])
            rk = np.array([rankdata(-x) for x in Wc])
            top1 = [int(np.argmax(x)) for x in w]
            topcat = [int(np.argmax(x)) for x in Wc]
            pairs = list(itertools.combinations(range(len(w)), 2))[:2000]
            summ[m] = {
                'auc_mean': auc.mean(), 'auc_lo': np.percentile(auc, 2.5), 'auc_hi': np.percentile(auc, 97.5),
                'acc_mean': acc.mean(), 'acc_lo': np.percentile(acc, 2.5), 'acc_hi': np.percentile(acc, 97.5),
                'sens_mean': np.nanmean(sens), 'spec_mean': np.nanmean(spec),
                'Wc_mean': Wc.mean(0).tolist(), 'Wc_lo': np.percentile(Wc, 2.5, 0).tolist(),
                'Wc_hi': np.percentile(Wc, 97.5, 0).tolist(),
                'P_B_1st': float((rk[:, 1] == 1).mean()), 'P_B_top2': float((rk[:, 1] <= 2).mean()),
                'P_C_last': float((rk[:, 2] == 4).mean()), 'rank_mean': rk.mean(0).tolist(),
                'kendallW_cat': kendall_w(rk), 'kendallW_ind': kendall_w(np.array([rankdata(-x) for x in w])),
                'spearman_cat': float(np.nanmean([spearmanr(Wc[i], Wc[j]).correlation for i, j in pairs])),
                'spearman_ind': float(np.mean([spearmanr(w[i], w[j]).correlation for i, j in pairs])),
                'top1_feature_mode': feats[max(set(top1), key=top1.count)],
                'top1_feature_share': max(top1.count(x) for x in set(top1)) / len(top1),
                'top_cat_mode': CATS[max(set(topcat), key=topcat.count)],
                'top_cat_share': max(topcat.count(x) for x in set(topcat)) / len(topcat),
                'w_mean': dict(zip(feats, w.mean(0).tolist())),
            }
        best = [max(MODELS, key=lambda m: runs[s][m]['auc']) for s in runs]
        summ['_best_model_count'] = {m: best.count(m) for m in MODELS}
        Wm_cat = [kendall_w(np.array([rankdata(-np.array(runs[s][m]['Wc'])) for m in MODELS])) for s in runs]
        Wm_ind = [kendall_w(np.array([rankdata(-np.array(runs[s][m]['w'])) for m in MODELS])) for s in runs]
        summ['_across_models'] = {'kendallW_cat_mean': float(np.mean(Wm_cat)), 'kendallW_ind_mean': float(np.mean(Wm_ind))}
        summ['_sec'] = round(time.time() - t0, 1)
        out[pipe] = summ
        pd.DataFrame([{'seed': s, 'model': m, 'auc': runs[s][m]['auc'], 'acc': runs[s][m]['acc'],
                       'sens': runs[s][m]['sens'], 'spec': runs[s][m]['spec'],
                       **{f'W_{c}': runs[s][m]['Wc'][i] for i, c in enumerate(CATS)}}
                      for s in runs for m in MODELS]).to_csv(OUT / f'repeated_{pipe}_raw.csv', index=False)
    return out


def exp_null(df, feats, target, cat, args):
    if args.src == 'reproduce':
        src = json.loads((OUT / 'reproduce.json').read_text())['w']
    else:
        src = {m: json.loads((OUT / 'repeated.json').read_text())['paper'][m]['w_mean'] for m in MODELS}
    q = np.array([SIZES[c] for c in CATS]) / 196
    rng = np.random.default_rng(0)
    res = {'_src': args.src}
    for m in MODELS:
        w = np.array([src[m][f] for f in feats])
        Wc = cat_sum(w, cat)
        d = 0.5 * np.abs(Wc - q).sum()
        dn, Bn = [], []
        for _ in range(args.nperm):
            Wp = cat_sum(w, rng.permutation(cat))
            dn.append(0.5 * np.abs(Wp - q).sum())
            Bn.append(Wp[1])
        dn, Bn = np.array(dn), np.array(Bn)
        res[m] = {'Wc': Wc.tolist(), 'd': d, 'd_null_mean': dn.mean(), 'd_null_95': np.percentile(dn, 95),
                  'p_d': float(((dn >= d).sum() + 1) / (len(dn) + 1)),
                  'W_B': Wc[1], 'W_B_null_mean': Bn.mean(), 'p_B': float(((Bn >= Wc[1]).sum() + 1) / (len(Bn) + 1)),
                  'nonzero_features': int((w > 1e-12).sum())}
    return res


def shapley_values(v):
    """v: dict frozenset -> value (v(empty)=0.5). Returns Shapley values and pairwise interaction indices."""
    n = len(CATS)
    phi = {}
    for c in CATS:
        others = [x for x in CATS if x != c]
        phi[c] = sum(math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                     * (v[frozenset(S) | {c}] - v[frozenset(S)])
                     for k in range(n) for S in itertools.combinations(others, k))
    inter = {}
    for i, j in itertools.combinations(CATS, 2):
        others = [x for x in CATS if x not in (i, j)]
        inter[i + j] = sum(math.factorial(k) * math.factorial(n - k - 2) / math.factorial(n - 1)
                           * (v[frozenset(S) | {i, j}] - v[frozenset(S) | {i}] - v[frozenset(S) | {j}] + v[frozenset(S)])
                           for k in range(n - 1) for S in itertools.combinations(others, k))
    return phi, inter


def exp_shapley(df, feats, target, cat, args):
    fa = np.array(feats)
    subsets = [''.join(s) for k in range(1, 5) for s in itertools.combinations(CATS, k)]

    def run(seed, pipe):
        v = {}
        for s in subsets:
            Xtr, Xte, ytr, yte = prepare(df, feats, target, seed, pipe, list(fa[np.isin(cat, list(s))]))
            mdl = make_model('RF').fit(Xtr, ytr)
            v[s] = (roc_auc_score(yte, mdl.predict_proba(Xte)[:, 1]), accuracy_score(yte, mdl.predict(Xte)))
        return seed, v

    out = {}
    for pipe in ('paper', 'fixed'):
        runs = dict(Parallel(n_jobs=args.jobs)(delayed(run)(s, pipe) for s in range(args.R)))
        per = []
        for s in runs:
            v = {frozenset(k): runs[s][k][0] for k in subsets}
            v[frozenset()] = 0.5
            per.append(shapley_values(v))
        phis = np.array([[p[0][c] for c in CATS] for p in per])
        ints = {k: np.array([p[1][k] for p in per]) for k in per[0][1]}
        auc = {k: np.array([runs[s][k][0] for s in runs]) for k in subsets}
        lt = lambda a, b: float(np.mean(auc[a] < auc[b]))  # noqa: E731
        out[pipe] = {
            'auc_mean': {k: float(x.mean()) for k, x in auc.items()},
            'auc_lo': {k: float(np.percentile(x, 2.5)) for k, x in auc.items()},
            'auc_hi': {k: float(np.percentile(x, 97.5)) for k, x in auc.items()},
            'acc_mean': {k: float(np.mean([runs[s][k][1] for s in runs])) for k in subsets},
            'shapley_mean': dict(zip(CATS, phis.mean(0).tolist())),
            'shapley_lo': dict(zip(CATS, np.percentile(phis, 2.5, 0).tolist())),
            'shapley_hi': dict(zip(CATS, np.percentile(phis, 97.5, 0).tolist())),
            'interaction_mean': {k: float(x.mean()) for k, x in ints.items()},
            'interaction_lo': {k: float(np.percentile(x, 2.5)) for k, x in ints.items()},
            'interaction_hi': {k: float(np.percentile(x, 97.5)) for k, x in ints.items()},
            'P_AC_lt_A': lt('AC', 'A'), 'P_AB_lt_A': lt('AB', 'A'), 'P_B_gt_A': lt('A', 'B'),
            'P_ABCD_lt_AB': lt('ABCD', 'AB'), 'P_AB_lt_B': lt('AB', 'B'),
        }
        pd.DataFrame([{'seed': s, 'subset': k, 'auc': runs[s][k][0], 'acc': runs[s][k][1]}
                      for s in runs for k in subsets]).to_csv(OUT / f'shapley_{pipe}_raw.csv', index=False)
    return out


def exp_catrf(df, feats, target, cat, args):
    fa = np.array(feats)
    res = {}
    for s, prm in CAT_PARAMS.items():
        cols = list(fa[np.isin(cat, list(s))])
        out = []
        for seed in range(args.R):
            Xtr, Xte, ytr, yte = prepare(df, feats, target, seed, 'paper', cols)
            m = RandomForestClassifier(random_state=42, **prm).fit(Xtr, ytr)
            out.append(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
        res[s] = np.array(out)
    summ = {s: {'seed42': float(v[42]) if len(v) > 42 else None, 'mean': float(v.mean()),
                'lo': float(np.percentile(v, 2.5)), 'hi': float(np.percentile(v, 97.5))} for s, v in res.items()}
    summ['P_AC_lt_A'] = float((res['AC'] < res['A']).mean())
    summ['P_B_gt_A'] = float((res['B'] > res['A']).mean())
    pd.DataFrame({s: v for s, v in res.items()}).rename_axis('seed').to_csv(OUT / 'catrf_raw.csv')
    return summ


def corrected_ttest(d, n_train=205, n_test=69):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for paired differences over overlapping random splits."""
    from scipy.stats import t as tdist
    d = np.asarray(d, float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float('nan'), float('nan')
    tt = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return float(tt), float(2 * tdist.sf(abs(tt), J - 1))


def exp_challenge(df, feats, target, cat, args):
    """With / without the challenge tests (category B), and the role of tumor size (category A, from CT).
    Random forests with the all-feature hyperparameters on: all 15 unions of the categories, tumor size alone (T),
    A without tumor size (A'), and unions with A' or T. Paired differences over the same R splits."""
    fa = np.array(feats)
    by_cat = {c: list(fa[cat == c]) for c in CATS}
    T = ['tumor size']
    A_ = [f for f in by_cat['A'] if f not in T]
    sets = {''.join(s): sum((by_cat[c] for c in s), []) for k in range(1, 5) for s in itertools.combinations(CATS, k)}
    sets.update({'T': T, "A'": A_, "A'B": A_ + by_cat['B'], "A'CD": A_ + by_cat['C'] + by_cat['D'],
                 "A'BCD": A_ + by_cat['B'] + by_cat['C'] + by_cat['D'], 'BT': by_cat['B'] + T})

    def run(seed):
        v = {}
        for k, cols in sets.items():
            Xtr, Xte, ytr, yte = prepare(df, feats, target, seed, 'paper', cols)
            mdl = make_model('RF').fit(Xtr, ytr)
            v[k] = roc_auc_score(yte, mdl.predict_proba(Xte)[:, 1])
        return seed, v

    runs = dict(Parallel(n_jobs=args.jobs)(delayed(run)(s) for s in range(args.R)))
    auc = {k: np.array([runs[s][k] for s in sorted(runs)]) for k in sets}
    comps = {  # (without, with)
        'B|A': ('A', 'AB'), 'B|C': ('C', 'BC'), 'B|D': ('D', 'BD'), 'B|AC': ('AC', 'ABC'), 'B|AD': ('AD', 'ABD'),
        'B|CD': ('CD', 'BCD'), 'B|ACD': ('ACD', 'ABCD'), "B|A'": ("A'", "A'B"), "B|A'CD": ("A'CD", "A'BCD"),
        'B|T': ('T', 'BT'), "T|A'": ("A'", 'A'), "T|A'BCD": ("A'BCD", 'ABCD'), 'T|B': ('B', 'BT'),
        'A|B': ('B', 'AB'), 'C|A': ('A', 'AC'), 'C|AB': ('AB', 'ABC'), 'D|AB': ('AB', 'ABD'),
    }
    out = {'auc_mean': {k: float(x.mean()) for k, x in auc.items()},
           'auc_lo': {k: float(np.percentile(x, 2.5)) for k, x in auc.items()},
           'auc_hi': {k: float(np.percentile(x, 97.5)) for k, x in auc.items()},
           'n_features': {k: len(c) for k, c in sets.items()}, 'diff': {}}
    for name, (w0, w1) in comps.items():
        d = auc[w1] - auc[w0]
        tt, p = corrected_ttest(d)
        out['diff'][name] = {'without': w0, 'with': w1, 'mean': float(d.mean()), 'lo': float(np.percentile(d, 2.5)),
                             'hi': float(np.percentile(d, 97.5)), 'P_gain': float((d > 0).mean()), 't': tt, 'p': p}
    pd.DataFrame([{'seed': s, 'set': k, 'auc': runs[s][k]} for s in runs for k in sets]).to_csv(
        OUT / 'challenge_raw.csv', index=False)
    return out


def exp_tumor(df, feats, target, cat, args):
    """Tumor size (the only CT feature; category A) versus the challenge tests (category B).
    (1) The five models without tumor size over the same R splits as `repeated` (paper pipeline): ROC-AUC
        (paired with results/repeated_paper_raw.csv) and the category contributions with tumor size removed.
    (2) Random forests (all-feature hyperparameters) on all 31 unions of five groups -- A' (A without tumor size),
        T (tumor size), B, C, D -- and their Shapley values / pairwise interactions."""
    fa = np.array(feats)
    keep = fa != 'tumor size'
    feats_nt, cat_nt = list(fa[keep]), cat[keep]

    def split_nt(seed):
        Xtr, Xte, ytr, yte = prepare(df, feats, target, seed, 'paper', feats_nt)
        res = {}
        for m in MODELS:
            mdl = make_model(m).fit(Xtr, ytr)
            w = importance(m, mdl, Xte, yte, args.nrep)
            res[m] = {'auc': roc_auc_score(yte, mdl.predict_proba(Xte)[:, 1]), 'Wc': cat_sum(w, cat_nt).tolist()}
        return seed, res

    runs = dict(Parallel(n_jobs=args.jobs)(delayed(split_nt)(s) for s in range(args.R)))
    full = pd.read_csv(OUT / 'repeated_paper_raw.csv')
    rep = json.loads((OUT / 'repeated.json').read_text())['paper']
    models = {}
    for m in MODELS:
        a_nt = np.array([runs[s][m]['auc'] for s in sorted(runs)])
        a_full = full[full.model == m].sort_values('seed')['auc'].values[:len(a_nt)]
        d = a_nt - a_full
        tt, p = corrected_ttest(d)
        Wc = np.array([runs[s][m]['Wc'] for s in sorted(runs)])
        rk = np.array([rankdata(-x) for x in Wc])
        models[m] = {'auc_full': float(a_full.mean()), 'auc_no_tumor': float(a_nt.mean()), 'diff_mean': float(d.mean()),
                     'diff_lo': float(np.percentile(d, 2.5)), 'diff_hi': float(np.percentile(d, 97.5)), 't': tt, 'p': p,
                     'Wc_no_tumor_mean': Wc.mean(0).tolist(), 'P_B_1st_no_tumor': float((rk[:, 1] == 1).mean()),
                     'w_tumor_full_mean': float(rep[m]['w_mean']['tumor size']),
                     'Wc_full_mean': rep[m]['Wc_mean'], 'P_B_1st_full': rep[m]['P_B_1st']}

    groups = {"A'": [f for f in feats if cat_of_name(f, feats, cat) == 'A' and f != 'tumor size'], 'T': ['tumor size'],
              'B': list(fa[cat == 'B']), 'C': list(fa[cat == 'C']), 'D': list(fa[cat == 'D'])}
    G = list(groups)
    subsets = [tuple(s) for k in range(1, 6) for s in itertools.combinations(G, k)]

    def run_g(seed):
        v = {}
        for s in subsets:
            Xtr, Xte, ytr, yte = prepare(df, feats, target, seed, 'paper', sum((groups[g] for g in s), []))
            v[s] = roc_auc_score(yte, make_model('RF').fit(Xtr, ytr).predict_proba(Xte)[:, 1])
        return seed, v

    gr = dict(Parallel(n_jobs=args.jobs)(delayed(run_g)(s) for s in range(args.R)))
    n = len(G)
    phis, inters = [], []
    for s in sorted(gr):
        v = {frozenset(k): x for k, x in gr[s].items()}
        v[frozenset()] = 0.5
        phi = {g: sum(math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                      * (v[frozenset(S) | {g}] - v[frozenset(S)])
                      for k in range(n) for S in itertools.combinations([x for x in G if x != g], k)) for g in G}
        inter = {}
        for i, j in itertools.combinations(G, 2):
            oth = [x for x in G if x not in (i, j)]
            inter[f'{i}-{j}'] = sum(math.factorial(k) * math.factorial(n - k - 2) / math.factorial(n - 1)
                                    * (v[frozenset(S) | {i, j}] - v[frozenset(S) | {i}] - v[frozenset(S) | {j}] + v[frozenset(S)])
                                    for k in range(n - 1) for S in itertools.combinations(oth, k))
        phis.append(phi)
        inters.append(inter)
    key = lambda s: '+'.join(s)  # noqa: E731
    auc = {key(s): np.array([gr[x][s] for x in sorted(gr)]) for s in subsets}
    add_t = {}
    for s in subsets:
        if 'T' in s:
            continue
        w0, w1 = key(s), key(tuple(g for g in G if g in s or g == 'T'))
        d = auc[w1] - auc[w0]
        tt, p = corrected_ttest(d)
        add_t[w0] = {'without': w0, 'with': w1, 'mean': float(d.mean()), 'lo': float(np.percentile(d, 2.5)),
                     'hi': float(np.percentile(d, 97.5)), 'P_gain': float((d > 0).mean()), 't': tt, 'p': p}
    pd.DataFrame([{'seed': x, 'set': key(s), 'auc': gr[x][s]} for x in gr for s in subsets]).to_csv(
        OUT / 'tumor_raw.csv', index=False)
    return {'models_without_tumor': models,
            'groups': {g: len(c) for g, c in groups.items()},
            'auc_mean': {k: float(x.mean()) for k, x in auc.items()},
            'auc_lo': {k: float(np.percentile(x, 2.5)) for k, x in auc.items()},
            'auc_hi': {k: float(np.percentile(x, 97.5)) for k, x in auc.items()},
            'shapley_mean': {g: float(np.mean([p[g] for p in phis])) for g in G},
            'shapley_lo': {g: float(np.percentile([p[g] for p in phis], 2.5)) for g in G},
            'shapley_hi': {g: float(np.percentile([p[g] for p in phis], 97.5)) for g in G},
            'interaction_mean': {k: float(np.mean([x[k] for x in inters])) for k in inters[0]},
            'interaction_lo': {k: float(np.percentile([x[k] for x in inters], 2.5)) for k in inters[0]},
            'interaction_hi': {k: float(np.percentile([x[k] for x in inters], 97.5)) for k in inters[0]},
            'add_tumor': add_t}


def exp_missing(df, feats, target, cat, args):
    """Sensitivity of the A-versus-B results to the imputation of category B (see the module docstring)."""
    fa = np.array(feats)
    grp = {c: list(fa[cat == c]) for c in CATS}
    A, B = grp['A'], grp['B']
    b_miss = [f for f in B if df[f].isna().any()]
    imp = impute_paper(df)
    nan = imp.copy()
    nan[B] = df[B]                                                     # B left missing
    ind = pd.DataFrame({'missing ' + f: df[f].isna().astype(float) for f in b_miss}, index=df.index)
    data = pd.concat([nan.add_suffix(' [nan]'), imp, ind], axis=1)
    y = df[target].values
    complete = np.where(df[B].notna().all(axis=1).values)[0]
    N = lambda cols: [c + ' [nan]' for c in cols]  # noqa: E731
    sets = {  # name: (model, columns, rows)
        'RF A': ('RF', A, None), 'RF B impute': ('RF', B, None), 'RF AB impute': ('RF', A + B, None),
        'RF B nan': ('RF', N(B), None), 'RF AB nan': ('RF', A + N(B), None),
        'RF B indicator': ('RF', B + list(ind.columns), None), 'RF AB indicator': ('RF', A + B + list(ind.columns), None),
        'RF A complete': ('RF', A, complete), 'RF B complete': ('RF', B, complete), 'RF AB complete': ('RF', A + B, complete),
        'GBDT A': ('GBDT', A, None), 'GBDT B impute': ('GBDT', B, None), 'GBDT AB impute': ('GBDT', A + B, None),
        'GBDT B nan': ('GBDT', N(B), None), 'GBDT AB nan': ('GBDT', A + N(B), None),
    }

    is_complete = np.zeros(len(df), bool)
    is_complete[complete] = True
    sub_sets = ['RF A', 'RF B impute', 'RF AB impute']   # trained on all cases, evaluated by B-completeness

    def auc_or_nan(yy, pp):
        return roc_auc_score(yy, pp) if len(set(yy)) == 2 else float('nan')

    def run(seed):
        v = {}
        for k, (m, cols, rows) in sets.items():
            idx = np.arange(len(df)) if rows is None else rows
            tr, te = train_test_split(idx, test_size=0.25, random_state=seed)
            X = data[cols].values
            Xtr, Xte = StandardScaler().fit_transform(X[tr]), StandardScaler().fit_transform(X[te])  # as in the notebook
            mdl = make_model(m).fit(Xtr, y[tr])
            p = mdl.predict_proba(Xte)[:, 1]
            v[k] = auc_or_nan(y[te], p)
            if k in sub_sets:
                v[k + ' | test complete'] = auc_or_nan(y[te][is_complete[te]], p[is_complete[te]])
                v[k + ' | test incomplete'] = auc_or_nan(y[te][~is_complete[te]], p[~is_complete[te]])
        return seed, v

    runs = dict(Parallel(n_jobs=args.jobs)(delayed(run)(s) for s in range(args.R)))
    keys = list(runs[min(runs)])
    auc = {k: np.array([runs[s][k] for s in sorted(runs)]) for k in keys}
    comps = {  # name: (without, with, n_train, n_test)
        'RF B|A impute': ('RF A', 'RF AB impute', 205, 69), 'RF B|A nan': ('RF A', 'RF AB nan', 205, 69),
        'RF B|A indicator': ('RF A', 'RF AB indicator', 205, 69),
        'RF B|A complete': ('RF A complete', 'RF AB complete', 105, 35),
        'GBDT B|A impute': ('GBDT A', 'GBDT AB impute', 205, 69), 'GBDT B|A nan': ('GBDT A', 'GBDT AB nan', 205, 69),
        'RF B-A impute': ('RF A', 'RF B impute', 205, 69), 'RF B-A nan': ('RF A', 'RF B nan', 205, 69),
        'RF B-A indicator': ('RF A', 'RF B indicator', 205, 69), 'RF B-A complete': ('RF A complete', 'RF B complete', 105, 35),
        'GBDT B-A impute': ('GBDT A', 'GBDT B impute', 205, 69), 'GBDT B-A nan': ('GBDT A', 'GBDT B nan', 205, 69),
        'RF nan-impute (B)': ('RF B impute', 'RF B nan', 205, 69), 'RF indicator-impute (B)': ('RF B impute', 'RF B indicator', 205, 69),
        'RF B-A | test complete': ('RF A | test complete', 'RF B impute | test complete', 205, 69),
        'RF B-A | test incomplete': ('RF A | test incomplete', 'RF B impute | test incomplete', 205, 69),
        'RF B|A | test complete': ('RF A | test complete', 'RF AB impute | test complete', 205, 69),
        'RF B|A | test incomplete': ('RF A | test incomplete', 'RF AB impute | test incomplete', 205, 69),
    }
    out = {'n_complete': int(len(complete)), 'n_complete_pos': int(y[complete].sum()), 'b_columns_with_missing': len(b_miss),
           'auc_mean': {k: float(np.nanmean(x)) for k, x in auc.items()},
           'auc_lo': {k: float(np.nanpercentile(x, 2.5)) for k, x in auc.items()},
           'auc_hi': {k: float(np.nanpercentile(x, 97.5)) for k, x in auc.items()}, 'diff': {}}
    for name, (w0, w1, ntr, nte) in comps.items():
        d = auc[w1] - auc[w0]
        d = d[~np.isnan(d)]
        tt, p = corrected_ttest(d, ntr, nte)
        out['diff'][name] = {'without': w0, 'with': w1, 'mean': float(d.mean()), 'lo': float(np.percentile(d, 2.5)),
                             'hi': float(np.percentile(d, 97.5)), 'P_gain': float((d > 0).mean()), 't': tt, 'p': p,
                             'n_splits': int(len(d))}
    pd.DataFrame([{'seed': s, 'set': k, 'auc': runs[s][k]} for s in runs for k in keys]).to_csv(
        OUT / 'missing_raw.csv', index=False)
    return out


def cat_of_name(f, feats, cat):
    return cat[feats.index(f)]


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('exp', choices=['reproduce', 'repeated', 'null', 'shapley', 'catrf', 'challenge', 'tumor', 'missing'])
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--out', default=str(HERE / 'results'))
    ap.add_argument('--R', type=int, default=100)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--nrep', type=int, default=10, help='permutation-importance repeats in the repeated splits')
    ap.add_argument('--nperm', type=int, default=20000)
    ap.add_argument('--src', choices=['reproduce', 'repeated'], default='repeated')
    args = ap.parse_args()
    OUT = pathlib.Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats, target, cat = load(args.data)
    t0 = time.time()
    res = globals()['exp_' + args.exp](df, feats, target, cat, args)
    res['_meta'] = {'exp': args.exp, 'R': args.R, 'nrep': args.nrep, 'sec': round(time.time() - t0, 1),
                    'n': len(df), 'data_md5': DATA_MD5}
    name = args.exp if args.exp != 'null' else f'null_{args.src}'
    (OUT / f'{name}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_json_default))
    print(f'wrote {OUT / (name + ".json")}')


if __name__ == '__main__':
    main()
