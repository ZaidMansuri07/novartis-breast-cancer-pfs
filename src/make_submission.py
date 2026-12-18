"""Fit the v4 blend (2x Cox ridge on clinical features + extra-trees martingale core + XGBoost Cox depth-1 no-schedule) on all training patients,
write submission.csv. Predictions are rank-averaged inside each STUDYTYPE, because the metric scores each study type separately.
Local: py -3 src/make_submission.py <data_folder> [out.csv]. Kaggle: use kaggle/submission_notebook.py (one file, built by src/build_kaggle.py)."""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pfs, features_v2 as fv, theirs  # KAGGLE-STRIP


def find_root():
    if len(sys.argv) > 1 and os.path.exists(os.path.join(sys.argv[1], "train.csv")):
        return sys.argv[1]
    for p in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        return os.path.dirname(p)
    raise FileNotFoundError("data folder not found")


def main():
    root = find_root(); out = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".csv") else "submission.csv"
    tr, trt = pfs.load(root, "train"); te, tet = pfs.load(root, "test")
    T, E = tr.PROGRESSDAY.values.astype(float), tr.PROGRESS.values.astype(int)
    Ftr = fv.build(tr, trt); keep = fv.usable(Ftr); G = fv.groups(keep)
    Ftr = Ftr[keep].reset_index(drop=True)
    Fte = fv.build(te, tet).reindex(columns=keep).reset_index(drop=True)
    CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    NOSCHED = [c for c in keep if c not in G["schedule"]]
    CLIN = [c for c in CORE if c.startswith(("p_", "e_", "q_", "m_", "r_", "s_", "v_bmi", "v_wpct"))]
    # v4 blend, chosen by greedy selection on fold set A and verified on fold set B (CV 0.6392 vs 0.6347 for v2)
    class XGBSeeds:
        def __init__(self, k=3, **kw): self.k, self.kw = k, kw
        def fit(self, X, T, E): self.ms = [pfs.XGBCox(seed=s, **self.kw).fit(X, T, E) for s in range(self.k)]; return self
        def predict(self, X): return np.mean([m.predict(X) for m in self.ms], 0)
    models = [(pfs.CoxRidge(1.0).fit(Ftr[CLIN], T, E), CLIN),
              (pfs.ETMart(n=500, leaf=40, mf=0.5).fit(Ftr[CORE], T, E), CORE),
              (XGBSeeds(3, max_depth=1, rounds=800).fit(Ftr[NOSCHED], T, E), NOSCHED),
              (pfs.CoxRidge(0.3).fit(Ftr[CLIN], T, E), CLIN)]
    # v5: 50/50 with a re-implementation of the public LB-0.71 model (Apache-2.0, see theirs.py).
    # On our fold set B: v4 0.6392, theirs 0.6349, 50/50 0.6382; theirs adds a model already proven on trial patients.
    Gtr = theirs.build_features(tr, trt); tkeep = theirs.their_usable(Gtr)
    Gtr = Gtr[tkeep].reset_index(drop=True); Gte = theirs.build_features(te, tet).reindex(columns=tkeep).reset_index(drop=True)
    their = theirs.TheirFinal(*theirs.column_sets(tkeep)).fit(Gtr, T, E)
    pred = np.zeros(len(te))
    for st in te.STUDYTYPE.unique():
        idx = np.where((te.STUDYTYPE == st).values)[0]
        ours = np.mean([pfs.rank01(m.predict(Fte.iloc[idx][c])) for m, c in models], 0)
        pred[idx] = 0.5 * pfs.rank01(ours) + 0.5 * pfs.rank01(their.predict(Gte.iloc[idx]))
    sub = pd.DataFrame({"USUBJID": te.USUBJID.values, "prediction": pred.astype(float)})
    assert len(sub) == len(te) and sub.USUBJID.is_unique and np.isfinite(sub.prediction).all()
    sub.to_csv(out, index=False); print("wrote", out, sub.shape)


if __name__ == "__main__":
    main()
