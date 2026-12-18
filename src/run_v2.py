"""v2 features: paired CV comparison. Usage: py -3 src/run_v2.py <data_folder> [repeats]"""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import pfs, features_v2 as fv

root = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 5
base, tabs = pfs.load(root, "train")
T, E = base.PROGRESSDAY.values.astype(float), base.PROGRESS.values.astype(int)
F = fv.build(base, tabs).reset_index(drop=True); keep = fv.usable(F); F = F[keep]; G = fv.groups(keep)
CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
NOSCHED = [c for c in keep if c not in G["schedule"]]
NEW = ["m_adj_any", "m_adj_gap", "m_relapse_lt12m", "m_relapse_lt24m", "m_prog_on_adj", "m_line", "p_dfi", "e_ge2", "r_recent"] + [c for c in keep if c.endswith("_det10")]
CORE_OLD = [c for c in CORE if c not in NEW]
print("usable", len(keep), "| core", len(CORE), "| core without new", len(CORE_OLD), "| nosched", len(NOSCHED), flush=True)
fl = pfs.folds(T, E, 5, R, seed=2026); res = {}; rows = []
def run(name, make, cols):
    t0 = time.time(); s = pfs.cv(make, F[cols], T, E, fl); res[name] = s
    rows.append(dict(name=name, mean=s.mean(), sd=s.std(ddof=1), n=len(s)))
    print(f"{name:40s} C {s.mean():.4f} sd {s.std(ddof=1):.4f}  ({time.time()-t0:.0f}s)", flush=True)
def paired(a, b):
    d = res[b] - res[a]; print(f"  {b} minus {a}: {d.mean():+.4f} +- {d.std(ddof=1)/np.sqrt(len(d)):.4f}")
for l2 in (0.3, 1.0, 3.0):
    run(f"cox core l2={l2}", lambda l2=l2: pfs.CoxRidge(l2), CORE)
run("cox core-old l2=1.0", lambda: pfs.CoxRidge(1.0), CORE_OLD); paired("cox core-old l2=1.0", "cox core l2=1.0")
run("xgb nosched", lambda: pfs.XGBCox(), NOSCHED)
run("xgb core", lambda: pfs.XGBCox(), CORE)
run("et core", lambda: pfs.ETMart(), CORE)
best_cox = max((k for k in res if k.startswith("cox core l2")), key=lambda k: res[k].mean()); l2b = float(best_cox.split("=")[1])
class B3:
    def fit(self, X, T, E):
        self.a = pfs.CoxRidge(l2b).fit(X[CORE], T, E); self.b = pfs.XGBCox().fit(X[NOSCHED], T, E); self.c = pfs.ETMart().fit(X[CORE], T, E); return self
    def predict(self, X):
        return np.mean([pfs.rank01(self.a.predict(X[CORE])), pfs.rank01(self.b.predict(X[NOSCHED])), pfs.rank01(self.c.predict(X[CORE]))], 0)
run("blend3 v2", B3, NOSCHED)
best_single = max((k for k in res if "blend" not in k), key=lambda k: res[k].mean()); paired(best_single, "blend3 v2")
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "cv_v2.csv"), index=False)
