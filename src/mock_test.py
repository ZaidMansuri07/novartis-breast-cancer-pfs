"""Crash test with a mock hidden test set (~920 patients: ~574 registry-like, ~346 trial-like).
Mock patients are resampled from train with new IDs; trial-like ones get THERAPY5 and the train-constant alias columns switched on,
QRS/PR blanked, and some tables dropped. The mock folder is written OUTSIDE the repo and must never be shared.
It tests that the pipeline runs and the file is valid. Its outcomes are made up, so it says nothing about the score.
Usage: py -3 src/mock_test.py <data_folder> <mock_folder_outside_repo>"""
import sys, os, shutil, time, subprocess, numpy as np, pandas as pd

src, mock = sys.argv[1], sys.argv[2]
assert not os.path.abspath(mock).startswith(os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))), "mock folder must be outside the repo"
rng = np.random.default_rng(1)
os.makedirs(os.path.join(mock, "train"), exist_ok=True); os.makedirs(os.path.join(mock, "test"), exist_ok=True)
shutil.copy(os.path.join(src, "train.csv"), mock)
for f in os.listdir(os.path.join(src, "train")): shutil.copy(os.path.join(src, "train", f), os.path.join(mock, "train"))
tr = pd.read_csv(os.path.join(src, "train.csv"))
n1, n2 = 346, 574
pick = rng.choice(len(tr), n1 + n2, replace=True)
te = tr.iloc[pick].drop(columns=["PROGRESS", "PROGRESSDAY"]).reset_index(drop=True)
old = te.USUBJID.values; new = np.array([f"{i:016x}" for i in rng.integers(0, 2**62, len(te))]); te["USUBJID"] = new
te["STUDYTYPE"] = [1] * n1 + [2] * n2
const = [c for c in tr.columns if c not in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY") and tr[c].nunique(dropna=True) <= 1]
for c in const: te.loc[:n1 - 1, c] = rng.integers(0, 2, n1)
print("train-constant columns switched on for trial-like rows:", len(const))
te.to_csv(os.path.join(mock, "test.csv"), index=False)
pd.DataFrame({"USUBJID": new, "prediction": 0.0}).to_csv(os.path.join(mock, "sample_submission.csv"), index=False)
mapping = pd.DataFrame({"old": old, "USUBJID": new, "trial": te.STUDYTYPE.values == 1})
for f in os.listdir(os.path.join(src, "train")):
    t = pd.read_csv(os.path.join(src, "train", f)).rename(columns={"USUBJID": "old"})
    t = mapping.merge(t, on="old").drop(columns="old")
    if f == "ECG.csv": t.loc[t.trial, ["QRSINTERV", "PRINTERV"]] = np.nan
    if f in ("QS2.csv", "PriorRAD.csv"): t = t[~(t.trial & (rng.random(len(t)) < .5))]   # sparser tables for some patients
    t.drop(columns="trial").to_csv(os.path.join(mock, "test", f), index=False)
t0 = time.time()
out = os.path.join(mock, "submission.csv")
r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(os.path.dirname(__file__), "..", "kaggle", "submission_notebook.py"), mock, out], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-1500:])
s = pd.read_csv(out)
checks = {"rows match test": len(s) == len(te), "ids match": set(s.USUBJID) == set(te.USUBJID), "ids unique": s.USUBJID.is_unique,
          "all finite": bool(np.isfinite(s.prediction).all()), "columns": list(s.columns) == ["USUBJID", "prediction"],
          "trial rows not all tied": s.set_index("USUBJID").loc[new[:n1]].prediction.nunique() > 50}
print(f"runtime {time.time() - t0:.1f} s (limit 9 h)"); [print(("PASS " if v else "FAIL ") + k) for k, v in checks.items()]
