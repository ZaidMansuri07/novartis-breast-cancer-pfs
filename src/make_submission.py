"""Fit the v2 blend (Cox ridge core + XGBoost Cox no-schedule + extra-trees martingale core) on all training patients,
write submission.csv. Predictions are rank-averaged inside each STUDYTYPE, because the metric scores each study type separately.
Local: py -3 src/make_submission.py <data_folder> [out.csv]. Kaggle: use kaggle/submission_notebook.py (one file, built by src/build_kaggle.py)."""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pfs, features_v2 as fv  # KAGGLE-STRIP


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
    models = [(pfs.CoxRidge(1.0).fit(Ftr[CORE], T, E), CORE), (pfs.XGBCox().fit(Ftr[NOSCHED], T, E), NOSCHED),
              (pfs.ETMart().fit(Ftr[CORE], T, E), CORE)]
    pred = np.zeros(len(te))
    for st in te.STUDYTYPE.unique():
        idx = np.where((te.STUDYTYPE == st).values)[0]
        pred[idx] = np.mean([pfs.rank01(m.predict(Fte.iloc[idx][c])) for m, c in models], 0)
    sub = pd.DataFrame({"USUBJID": te.USUBJID.values, "prediction": pred.astype(float)})
    assert len(sub) == len(te) and sub.USUBJID.is_unique and np.isfinite(sub.prediction).all()
    sub.to_csv(out, index=False); print("wrote", out, sub.shape)


if __name__ == "__main__":
    main()
