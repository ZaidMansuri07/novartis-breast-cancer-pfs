"""Novartis breast cancer PFS: loading, features, models, CV. Data is read from a path you pass in; it is never copied into the repo."""
import os, numpy as np, pandas as pd

TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]


def load(root, split):
    base = pd.read_csv(os.path.join(root, f"{split}.csv"))
    tabs = {}
    for t in TABLES:
        p = os.path.join(root, split, f"{t}.csv")
        tabs[t] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame({"USUBJID": []})
    return base, tabs


def cindex(t, e, r):
    """Harrell's C, same pair rules as lifelines.concordance_index(t, -r, e)."""
    t = np.asarray(t, float); e = np.asarray(e, bool); r = np.asarray(r, float)
    ti, ri = t[e], r[e]; num = den = 0.0
    for s in range(0, len(ti), 512):
        a, b = ti[s:s + 512, None], ri[s:s + 512, None]
        perm = (a < t[None, :]) | ((a == t[None, :]) & ~e[None, :])
        den += perm.sum(); num += ((b > r[None, :]) & perm).sum() + 0.5 * ((b == r[None, :]) & perm).sum()
    return num / den if den else 0.5


def _agg(df, day, cols, tag, out, ids, delta=True):
    if len(df) == 0 or "USUBJID" not in df:
        return
    d = df.sort_values(day); g = d.groupby("USUBJID")
    for c in cols:
        out[f"{tag}_{c}_first"] = g[c].first(); out[f"{tag}_{c}_last"] = g[c].last(); out[f"{tag}_{c}_mean"] = g[c].mean()
        if delta:
            out[f"{tag}_{c}_delta"] = out[f"{tag}_{c}_last"] - out[f"{tag}_{c}_first"]
            out[f"{tag}_{c}_slope"] = g.apply(lambda x: np.polyfit(x[day], x[c], 1)[0] if x[c].notna().sum() >= 2 and x[day][x[c].notna()].nunique() >= 2 else np.nan, include_groups=False)


def features(base, tabs, with_delta=True, with_counts=False):
    """One row per patient. with_counts adds visit counts (n_*), which depend on the study protocol and are risky under shift."""
    ids = base["USUBJID"]; out = pd.DataFrame(index=ids)
    _agg(tabs["VS"], "VSTESTDAY", ["WEIGHT", "SYSBP", "DIABP", "HRTRATE"], "VS", out, ids, with_delta)
    out["BMI"] = tabs["VS"].groupby("USUBJID").WEIGHT.mean() / (tabs["VS"].groupby("USUBJID").HEIGHT.median() / 100) ** 2 if len(tabs["VS"]) else np.nan
    _agg(tabs["ECOG"], "ECOGDAY", ["ECOG"], "ECOG", out, ids, with_delta)
    if len(tabs["ECOG"]): out["ECOG_max"] = tabs["ECOG"].groupby("USUBJID").ECOG.max()
    _agg(tabs["QS1"], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "QS1", out, ids, with_delta)
    _agg(tabs["QS2"], "QSDAY", ["SCORE4", "SCORE5"], "QS2", out, ids, with_delta)
    # ECG: QRS/PR are always missing for trial patients, so they are excluded on purpose
    _agg(tabs["ECG"], "ECGDAY", ["QTCFTIME", "EGHEARTRAT"], "ECG", out, ids, False)
    pm = tabs["PriorMED"]
    if len(pm):
        out["PM_n"] = pm.groupby("USUBJID").size()
        out["PM_progstop"] = pm.assign(r=(pm.PTMEDREAS == 1).astype(float)).groupby("USUBJID").r.sum()
        out["PM_bestresp_min"] = pm.groupby("USUBJID").PTMEDBRESP.min()
    for t, k in [("PriorRAD", "RAD_n"), ("PriorSUR", "SUR_n")]:
        if len(tabs[t]): out[k] = tabs[t].groupby("USUBJID").size()
    if with_counts:
        for t in ["VS", "ECOG", "ECG", "QS1", "QS2"]:
            if len(tabs[t]): out[f"n_{t}"] = tabs[t].groupby("USUBJID").size()
    for c in [c for c in out.columns if c in ("PM_n", "RAD_n", "SUR_n", "PM_progstop")]:
        out[c] = out[c].fillna(0)
    drop = [c for c in base.columns if c in ("USUBJID", "PROGRESS", "PROGRESSDAY", "STUDYTYPE")]
    P = base.drop(columns=drop).set_index(ids.values)
    return P.join(out)


def usable_columns(Ftrain):
    """Drop columns that are constant in train (the study-specific alias columns) and the 3 ECG fields missing in trials."""
    keep = [c for c in Ftrain.columns if Ftrain[c].nunique(dropna=True) > 1]
    return [c for c in keep if not c.startswith(("ECG_QRS", "ECG_PR"))]


# ---- models -------------------------------------------------------------
def _prep_fit(X):
    X = X.astype(float); med = X.median()
    miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(.01), X.quantile(.99)
    Z = pd.concat([X.fillna(med).clip(lo, hi, axis=1), X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    return dict(med=med, miss=miss, lo=lo, hi=hi, mu=Z.mean(), sd=Z.std().replace(0, 1))


def _prep(st, X):
    X = X.astype(float)
    Z = pd.concat([X.fillna(st["med"]).clip(st["lo"], st["hi"], axis=1), X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


class CoxRidge:
    def __init__(self, l2=1.0): self.l2 = l2
    def fit(self, X, T, E):
        from scipy.optimize import minimize
        self.st = _prep_fit(X); Z = _prep(self.st, X)
        o = np.argsort(-np.asarray(T), kind="stable"); Z, T, E = Z[o], np.asarray(T, float)[o], np.asarray(E, float)[o]
        last = np.searchsorted(-T, -T, side="right") - 1; n = len(T)
        def f(b):
            eta = Z @ b; eta -= eta.max(); w = np.exp(eta); S0 = np.cumsum(w)[last]; S1 = np.cumsum(w[:, None] * Z, 0)[last]
            ll = np.sum(E * (eta - np.log(S0))); g = Z[E == 1].sum(0) - (S1[E == 1] / S0[E == 1, None]).sum(0)
            return -ll / n + .5 * self.l2 * b @ b, -g / n + self.l2 * b
        self.b = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x
        return self
    def predict(self, X): return _prep(self.st, X) @ self.b


class XGBCox:
    def __init__(self, rounds=400, **kw):
        self.rounds = rounds
        self.kw = dict(objective="survival:cox", eta=.02, max_depth=2, subsample=.8, colsample_bynode=.5, min_child_weight=5, reg_lambda=5., nthread=2, verbosity=0); self.kw.update(kw)
    def fit(self, X, T, E):
        import xgboost as xgb
        y = np.where(np.asarray(E) == 1, np.asarray(T, float), -np.asarray(T, float))
        self.m = xgb.train(self.kw, xgb.DMatrix(X.values.astype(float), label=y), self.rounds); return self
    def predict(self, X):
        import xgboost as xgb
        return self.m.predict(xgb.DMatrix(X.values.astype(float)), output_margin=True)


def martingale(T, E):
    T = np.asarray(T, float); E = np.asarray(E, float); ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut]); nr = np.array([(T >= t).sum() for t in ut])
    return E - np.cumsum(d / nr)[np.searchsorted(ut, T)]


class ETMart:
    def __init__(self, n=500, leaf=20, mf=.3, seed=0): self.n, self.leaf, self.mf, self.seed = n, leaf, mf, seed
    def fit(self, X, T, E):
        from sklearn.ensemble import ExtraTreesRegressor
        self.st = _prep_fit(X)
        self.m = ExtraTreesRegressor(n_estimators=self.n, min_samples_leaf=self.leaf, max_features=self.mf, n_jobs=2, random_state=self.seed).fit(_prep(self.st, X), martingale(T, E)); return self
    def predict(self, X): return self.m.predict(_prep(self.st, X))


def rank01(x): return pd.Series(np.asarray(x, float)).rank().values / len(x)


class Blend:
    def __init__(self, makers): self.makers = makers
    def fit(self, X, T, E): self.f = [m().fit(X, T, E) for m in self.makers]; return self
    def predict(self, X): return np.mean([rank01(m.predict(X)) for m in self.f], 0)


def folds(T, E, k=5, repeats=10, seed=0):
    T = np.asarray(T); E = np.asarray(E)
    strata = E * 4 + np.searchsorted(np.quantile(T, [.25, .5, .75]), T, side="right"); out = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r); fold = np.empty(len(T), int)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]; rng.shuffle(idx); fold[idx] = (np.arange(len(idx)) + rng.integers(k)) % k
        out += [(r, np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]
    return out


def cv(make, F, T, E, fl):
    """Mean C per repeat (list). Paired comparisons use the same folds."""
    by = {}
    for r, tr, va in fl:
        m = make().fit(F.iloc[tr], T[tr], E[tr]); by.setdefault(r, []).append(cindex(T[va], E[va], m.predict(F.iloc[va])))
    return np.array([np.mean(v) for _, v in sorted(by.items())])
