# ===== pfs.py =====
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


# ===== features_v2.py =====
"""Feature builder v2. Ideas from public notebook "Breasts and Hope" / "Clinical Cox + Domain Ranks" (Apache-2.0):
timing of diagnosis and prior therapy, baseline vs first follow-up values. New here: clinical endocrine-resistance flags,
line-of-therapy, disease-free interval, ECOG/QoL deterioration flags, and grouping of columns by how stable their meaning is
between registry and trial patients."""
import numpy as np, pandas as pd

DAY = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
VARS = {"VS": ["WEIGHT", "SYSBP", "DIABP", "HRTRATE"], "ECOG": ["ECOG"], "ECG": ["QTCFTIME", "EGHEARTRAT"],
        "QS1": ["SCORE1", "SCORE2", "SCORE3"], "QS2": ["SCORE4", "SCORE5"]}
SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")


def _long(df, dcol, vcols, pre):
    out = {}
    df = df.sort_values(["USUBJID", dcol])
    for v in vcols:
        d = df[["USUBJID", dcol, v]].dropna()
        if d.empty:
            continue
        g = d.groupby("USUBJID")[v]
        out[f"{pre}{v}_first"] = g.first(); out[f"{pre}{v}_last"] = g.last()
        out[f"{pre}{v}_min"] = g.min(); out[f"{pre}{v}_max"] = g.max(); out[f"{pre}{v}_mean"] = g.mean()
        x = d[dcol].astype(float); y = d[v].astype(float)
        S = pd.DataFrame({"USUBJID": d.USUBJID, "x": x, "y": y, "xx": x * x, "xy": x * y}).groupby("USUBJID").agg(
            n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum"))
        den = S.n * S.sxx - S.sx ** 2
        out[f"{pre}{v}_slope"] = ((S.n * S.sxy - S.sx * S.sy) / den.where(den > 1e-9)) * 30
        early = d[d[dcol] <= 14].assign(k=lambda z: np.where(z[dcol] <= 0, -z[dcol], 1000 + z[dcol]))
        base = early.sort_values(["USUBJID", "k"]).groupby("USUBJID")[v].first()
        late = d[d[dcol] >= 56].groupby("USUBJID")[v].last()
        out[f"{pre}{v}_base"] = base; out[f"{pre}{v}_late"] = late; out[f"{pre}{v}_dlate"] = late - base
    return pd.DataFrame(out)


def build(base, tabs):
    b = base.set_index("USUBJID"); F = pd.DataFrame(index=b.index)
    F["p_age"] = b.AGEGROUP; F["p_meno"] = b.MENOSTAT
    F["p_stageinit"] = b.STAGEINIT; F["p_stagebsl"] = b.STAGEBSL
    F["p_denovo"] = (b.STAGEINIT == 8).astype(float).where(b.STAGEINIT.notna())
    F["p_dx_days"] = -b.STAGEINITDAY
    F["p_logdx"] = np.log1p(np.clip(-b.STAGEINITDAY, 0, None))
    F["p_meta"] = b.META; F["p_loc"] = b.LOC
    for k in range(1, 7): F[f"p_metaloc{k}"] = b[f"METALOC{k}"]
    F["p_nmeta"] = b[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1, min_count=1)
    for k in range(1, 4): F[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    F["p_grade"] = b.HISTGRAD.where(b.HISTGRAD != 99); F["p_grade_unk"] = (b.HISTGRAD == 99).astype(float)
    F["p_ae_rib1"] = (b.AEACNRIB == 1).astype(float); F["p_ae_rib2"] = (b.AEACNRIB == 2).astype(float)
    for k in range(1, 5): F[f"p_ther{k}"] = b[f"THERAPY{k}"]
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"): F[f"rec_{c}"] = b[c]
    sp = [c for c in b.columns if c.startswith(SPARSE)]
    F = pd.concat([F, b[sp].fillna(0).add_prefix("sp_")], axis=1)
    pre = {"VS": "v_", "ECOG": "e_", "ECG": "g_", "QS1": "q_", "QS2": "q_"}
    for t, vs in VARS.items():
        df = tabs[t].copy()
        if not len(df): continue
        if t == "ECG": df["QTCFTIME"] = df.QTCFTIME.clip(300, 650)
        F = F.join(_long(df, DAY[t], [v for v in vs if v in df], pre[t]))
        F[f"n_{t}"] = df.groupby("USUBJID").size().reindex(F.index).fillna(0)
    if len(tabs["VS"]):
        h = tabs["VS"].groupby("USUBJID").HEIGHT.median()
        F["v_bmi"] = F.get("v_WEIGHT_base", F.get("v_WEIGHT_first")) / (h.reindex(F.index) / 100) ** 2
        F["v_wpct"] = 100 * F.v_WEIGHT_dlate / F.v_WEIGHT_base
    if "e_ECOG_last" in F:
        F["e_worse"] = (F.e_ECOG_last > F.e_ECOG_first).astype(float).where(F.e_ECOG_last.notna())
        F["e_ge2"] = (F.e_ECOG_max >= 2).astype(float).where(F.e_ECOG_max.notna())
    for s, good in (("SCORE1", 1), ("SCORE2", 1), ("SCORE3", -1), ("SCORE4", -1), ("SCORE5", 1)):
        c = f"q_{s}_dlate"
        if c in F:   # clinically meaningful deterioration: >=10 points in the bad direction
            F[f"q_{s}_det10"] = ((good * F[c]) <= -10).astype(float).where(F[c].notna())
    # prior systemic therapy
    m = tabs["PriorMED"]
    if len(m):
        g = m.groupby("USUBJID")
        F["m_n"] = g.size(); F["m_nclass"] = g.PTMEDNAM.nunique()
        for k in range(1, 7): F[f"m_cls{k}"] = (m.PTMEDNAM == k).groupby(m.USUBJID).sum()
        for k in (1, 2, 3): F[f"m_set{k}"] = (m.PTMEDSET == k).groupby(m.USUBJID).sum()
        F["m_reas_prog"] = (m.PTMEDREAS == 1).groupby(m.USUBJID).sum()
        F["m_resp_pd"] = (m.PTMEDBRESP == 4).groupby(m.USUBJID).sum()
        F["m_resp_best"] = g.PTMEDBRESP.min()
        F["m_last_end"] = -g.PTMEDENDDAY.max(); F["m_first_start"] = -g.PTMEDSTARTDAY.min(); F["m_last_start"] = -g.PTMEDSTARTDAY.max()
        F["m_recent_met"] = ((m.PTMEDSET == 3) & (m.PTMEDSTARTDAY > -730)).groupby(m.USUBJID).sum()
        # NEW: line of therapy in the advanced setting, and endocrine-resistance style flags:
        # progression on, or relapse within 12 months of the end of, adjuvant therapy (ESO-ESMO ABC definition, approximated)
        adj = m[m.PTMEDSET == 1]
        adj_end = adj.groupby("USUBJID").PTMEDENDDAY.max()
        F["m_adj_any"] = (adj.groupby("USUBJID").size() > 0).astype(float)
        F["m_adj_gap"] = (-adj_end).reindex(F.index)                     # days from end of adjuvant to baseline
        F["m_relapse_lt12m"] = (F.m_adj_gap < 365).astype(float).where(F.m_adj_gap.notna())
        F["m_relapse_lt24m"] = (F.m_adj_gap < 730).astype(float).where(F.m_adj_gap.notna())
        F["m_prog_on_adj"] = ((m.PTMEDSET == 1) & (m.PTMEDREAS == 1)).groupby(m.USUBJID).sum()
        F["m_line"] = 1 + (m.PTMEDSET == 3).groupby(m.USUBJID).sum()
    r = tabs["PriorRAD"]
    if len(r):
        g = r.groupby("USUBJID")
        F["r_n"] = g.size(); F["r_last_end"] = -g.RADIOENDDAY.max()
        for k in range(1, 7): F[f"r_loc{k}"] = (r.RADIOLOC == k).groupby(r.USUBJID).sum()
        F["r_recent"] = (r.RADIOENDDAY > -180).groupby(r.USUBJID).sum()
    s = tabs["PriorSUR"]
    if len(s):
        g = s.groupby("USUBJID")
        F["s_n"] = g.size(); F["s_last"] = -g.SURGERYDAY.max(); F["s_resid"] = (s.SURGERYRESIDIS == 1).groupby(s.USUBJID).sum()
    zero = [c for c in F.columns if c.startswith(("m_n", "m_cls", "m_set", "m_reas", "m_resp_pd", "m_recent", "m_prog_on", "m_adj_any",
                                                  "r_n", "r_loc", "r_recent", "s_n", "s_resid"))]
    F[zero] = F[zero].fillna(0)
    if "m_line" in F: F["m_line"] = F.m_line.fillna(1)
    # NEW: disease-free interval proxy = diagnosis to baseline when not de novo
    F["p_dfi"] = F.p_dx_days.where(F.p_denovo == 0)
    return F.astype(float)


def usable(F, min_nonzero=10):
    keep = []
    for c in F.columns:
        x = F[c]
        if x.nunique(dropna=True) <= 1: continue
        if (x.fillna(0) != x.fillna(0).mode().iloc[0]).sum() < min_nonzero: continue
        keep.append(c)
    return keep


def groups(cols):
    return {"schedule": [c for c in cols if c.startswith("n_")],
            "sparse": [c for c in cols if c.startswith("sp_")],
            "recording": [c for c in cols if c.startswith(("sp_", "rec_"))]}


# ===== make_submission.py =====
"""Fit the v4 blend (2x Cox ridge on clinical features + extra-trees martingale core + XGBoost Cox depth-1 no-schedule) on all training patients,
write submission.csv. Predictions are rank-averaged inside each STUDYTYPE, because the metric scores each study type separately.
Local: py -3 src/make_submission.py <data_folder> [out.csv]. Kaggle: use kaggle/submission_notebook.py (one file, built by src/build_kaggle.py)."""
import sys, os, glob, numpy as np, pandas as pd


def find_root():
    if len(sys.argv) > 1 and os.path.exists(os.path.join(sys.argv[1], "train.csv")):
        return sys.argv[1]
    for p in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        return os.path.dirname(p)
    raise FileNotFoundError("data folder not found")


def main():
    root = find_root(); out = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".csv") else "submission.csv"
    tr, trt = load(root, "train"); te, tet = load(root, "test")
    T, E = tr.PROGRESSDAY.values.astype(float), tr.PROGRESS.values.astype(int)
    Ftr = build(tr, trt); keep = usable(Ftr); G = groups(keep)
    Ftr = Ftr[keep].reset_index(drop=True)
    Fte = build(te, tet).reindex(columns=keep).reset_index(drop=True)
    CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    NOSCHED = [c for c in keep if c not in G["schedule"]]
    CLIN = [c for c in CORE if c.startswith(("p_", "e_", "q_", "m_", "r_", "s_", "v_bmi", "v_wpct"))]
    # v4 blend, chosen by greedy selection on fold set A and verified on fold set B (CV 0.6392 vs 0.6347 for v2)
    class XGBSeeds:
        def __init__(self, k=3, **kw): self.k, self.kw = k, kw
        def fit(self, X, T, E): self.ms = [XGBCox(seed=s, **self.kw).fit(X, T, E) for s in range(self.k)]; return self
        def predict(self, X): return np.mean([m.predict(X) for m in self.ms], 0)
    models = [(CoxRidge(1.0).fit(Ftr[CLIN], T, E), CLIN),
              (ETMart(n=500, leaf=40, mf=0.5).fit(Ftr[CORE], T, E), CORE),
              (XGBSeeds(3, max_depth=1, rounds=800).fit(Ftr[NOSCHED], T, E), NOSCHED),
              (CoxRidge(0.3).fit(Ftr[CLIN], T, E), CLIN)]
    pred = np.zeros(len(te))
    for st in te.STUDYTYPE.unique():
        idx = np.where((te.STUDYTYPE == st).values)[0]
        pred[idx] = np.mean([rank01(m.predict(Fte.iloc[idx][c])) for m, c in models], 0)
    sub = pd.DataFrame({"USUBJID": te.USUBJID.values, "prediction": pred.astype(float)})
    assert len(sub) == len(te) and sub.USUBJID.is_unique and np.isfinite(sub.prediction).all()
    sub.to_csv(out, index=False); print("wrote", out, sub.shape)


if __name__ == "__main__":
    main()