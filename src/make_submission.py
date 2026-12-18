"""Fit on all training patients, predict test, write submission.csv.
Kaggle notebook: paste pfs.py above this, or add it as a utility script. Local: py -3 src/make_submission.py <data_folder> [out.csv]
Predictions are ranked inside each STUDYTYPE because the metric scores each study type separately."""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
import pfs

def find_root():
    if len(sys.argv) > 1 and os.path.exists(os.path.join(sys.argv[1], "train.csv")):
        return sys.argv[1]
    for p in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        return os.path.dirname(p)
    raise FileNotFoundError("data folder not found")

root = find_root(); out = sys.argv[2] if len(sys.argv) > 2 else "submission.csv"
tr, trt = pfs.load(root, "train"); te, tet = pfs.load(root, "test")
T, E = tr.PROGRESSDAY.values.astype(float), tr.PROGRESS.values.astype(int)
Ftr = pfs.features(tr, trt, with_delta=False); cols = pfs.usable_columns(Ftr); Ftr = Ftr[cols]
Fte = pfs.features(te, tet, with_delta=False).reindex(columns=cols)
for F, b in ((Ftr, tr), (Fte, te)):
    F["n_metsites"] = b[[f"METALOC{i}" for i in range(1, 7)]].sum(1).values
CORE = [c for c in Ftr.columns if c.startswith(("STAGE", "META", "LOC", "RECSTATUS", "HISTGRAD", "AGEGROUP", "MENOSTAT",
        "THERAPY", "ECOG_", "QS1_", "QS2_", "PM_", "RAD_n", "SUR_n", "AEACNRIB", "BMI", "VS_WEIGHT"))
        or c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "n_metsites", "ECG_QTCFTIME_mean")]
models = [(pfs.CoxRidge(1.0).fit(Ftr[CORE], T, E), CORE), (pfs.XGBCox().fit(Ftr, T, E), list(Ftr.columns)),
          (pfs.ETMart().fit(Ftr[CORE], T, E), CORE)]
pred = np.zeros(len(te))
for st in te.STUDYTYPE.unique():
    m = (te.STUDYTYPE == st).values
    pred[m] = np.mean([pfs.rank01(md.predict(Fte[c].iloc[np.where(m)[0]])) for md, c in models], 0)
sub = pd.DataFrame({"USUBJID": te.USUBJID, "prediction": pred.astype(float)})
assert sub.prediction.notna().all() and np.isfinite(sub.prediction).all() and sub.USUBJID.is_unique
sub.to_csv(out, index=False); print("wrote", out, sub.shape)
