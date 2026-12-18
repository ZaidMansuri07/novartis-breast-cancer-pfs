"""v3 experiments: more diverse / more stable blend members, all on the same folds as run_v2 (paired).
Usage: py -3 -W ignore src/run_v3.py <data_folder> [repeats]"""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import pfs, features_v2 as fv

root = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 5
base, tabs = pfs.load(root, "train")
T, E = base.PROGRESSDAY.values.astype(float), base.PROGRESS.values.astype(int)
F = fv.build(base, tabs).reset_index(drop=True); keep = fv.usable(F); F = F[keep]; G = fv.groups(keep)
CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
NOSCHED = [c for c in keep if c not in G["schedule"]]
fl = pfs.folds(T, E, 5, R, seed=2026); res = {}; rows = []


class LGBCox:
    """LightGBM has no Cox objective; regress martingale residuals with shallow boosted trees."""
    def __init__(self, seed=0): self.seed = seed
    def fit(self, X, T, E):
        import lightgbm as lgb
        self.m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.02, num_leaves=7, min_child_samples=25, subsample=.8, subsample_freq=1,
                                   colsample_bytree=.5, reg_lambda=5, random_state=self.seed, verbose=-1, n_jobs=2).fit(X.values.astype(float), pfs.martingale(T, E)); return self
    def predict(self, X): return self.m.predict(X.values.astype(float))


class XGBSeeds:
    def __init__(self, k=5): self.k = k
    def fit(self, X, T, E): self.ms = [pfs.XGBCox(seed=s).fit(X, T, E) for s in range(self.k)]; return self
    def predict(self, X): return np.mean([m.predict(X) for m in self.ms], 0)


class Blend:
    def __init__(self, members): self.members = members   # list of (maker, cols)
    def fit(self, X, T, E): self.f = [(mk().fit(X[c], T, E), c) for mk, c in self.members]; return self
    def predict(self, X): return np.mean([pfs.rank01(m.predict(X[c])) for m, c in self.f], 0)


def run(name, make):
    t0 = time.time(); s = pfs.cv(make, F, T, E, fl); res[name] = s; rows.append(dict(name=name, mean=s.mean(), sd=s.std(ddof=1)))
    print(f"{name:44s} C {s.mean():.4f} sd {s.std(ddof=1):.4f} ({time.time()-t0:.0f}s)", flush=True)

cox = (lambda: pfs.CoxRidge(1.0), CORE); xgb = (lambda: pfs.XGBCox(), NOSCHED); et = (lambda: pfs.ETMart(), CORE)
xgb5 = (lambda: XGBSeeds(5), NOSCHED); lgbm = (lambda: LGBCox(), NOSCHED); xgb3 = (lambda: pfs.XGBCox(max_depth=3, rounds=300), NOSCHED)
run("A blend3 (current)", lambda: Blend([cox, xgb, et]))
run("B blend3, xgb 5 seeds", lambda: Blend([cox, xgb5, et]))
run("C blend4 + lgbm martingale", lambda: Blend([cox, xgb, et, lgbm]))
run("D blend4 + xgb depth3", lambda: Blend([cox, xgb, et, xgb3]))
run("E blend5 all", lambda: Blend([cox, xgb5, et, lgbm, xgb3]))
for k in list(res)[1:]:
    d = res[k] - res["A blend3 (current)"]; print(f"  {k} vs A: {d.mean():+.4f} +- {d.std(ddof=1)/np.sqrt(len(d)):.4f}")
pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "cv_v3.csv"), index=False)
