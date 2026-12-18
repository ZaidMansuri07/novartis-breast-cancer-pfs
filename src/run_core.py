"""Compact clinical core vs all features. Usage: py -3 src/run_core.py <data_folder> [repeats]"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import pfs

root = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10
base, tabs = pfs.load(root, "train")
T, E = base.PROGRESSDAY.values.astype(float), base.PROGRESS.values.astype(int)
F = pfs.features(base, tabs, with_delta=False); F = F[pfs.usable_columns(F)]
F["n_metsites"] = base[[f"METALOC{i}" for i in range(1, 7)]].sum(1).values
CORE = [c for c in F.columns if c.startswith(("STAGE", "META", "LOC", "RECSTATUS", "HISTGRAD", "AGEGROUP", "MENOSTAT",
        "THERAPY", "ECOG_", "QS1_", "QS2_", "PM_", "RAD_n", "SUR_n", "AEACNRIB", "BMI", "VS_WEIGHT"))
        or c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "n_metsites", "ECG_QTCFTIME_mean")]
print("core features", len(CORE), "| all", F.shape[1])
fl = pfs.folds(T, E, 5, R, seed=2026); rows = []
def run(name, make, X):
    s = pfs.cv(make, X, T, E, fl); rows.append(dict(name=name, mean=s.mean(), sd=s.std(ddof=1), n=len(s), scores=list(s)))
    print(f"{name:40s} C {s.mean():.4f} sd {s.std(ddof=1):.4f}", flush=True); return s
res = {}
for l2 in (1.0, 5.0, 20.0):
    res[f"cox{l2}"] = run(f"cox ridge core l2={l2}", lambda l2=l2: pfs.CoxRidge(l2), F[CORE])
res["xgb_core"] = run("xgb cox core", lambda: pfs.XGBCox(), F[CORE])
res["xgb_all"] = run("xgb cox all", lambda: pfs.XGBCox(), F)
res["et_core"] = run("extra trees martingale core", lambda: pfs.ETMart(), F[CORE])
best_l2 = max((1.0, 5.0, 20.0), key=lambda l: res[f"cox{l}"].mean())
class Mixed:
    """Cox and ET on the core set, XGB on all features; rank average."""
    def fit(self, X, T, E):
        self.a = pfs.CoxRidge(best_l2).fit(X[CORE], T, E); self.b = pfs.XGBCox().fit(X, T, E); self.c = pfs.ETMart().fit(X[CORE], T, E); return self
    def predict(self, X):
        return np.mean([pfs.rank01(self.a.predict(X[CORE])), pfs.rank01(self.b.predict(X)), pfs.rank01(self.c.predict(X[CORE]))], 0)
res["blend"] = run(f"blend cox(l2={best_l2})+xgb_all+et core", Mixed, F)
best_single = max((k for k in res if k != "blend"), key=lambda k: res[k].mean())
d = res["blend"] - res[best_single]
print(f"paired gain blend vs best single ({best_single}): {d.mean():.4f} +- {d.std(ddof=1)/np.sqrt(len(d)):.4f}")
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "cv_core.csv"), index=False)
