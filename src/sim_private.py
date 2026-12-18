"""Simulate the 35% public / 65% private leaderboard split on our own labelled patients.
We cannot see Kaggle's private labels, so this is the closest honest check: out-of-fold predictions for each model,
then many random 35/65 splits of the patients (registry patients only, sized like the hidden registry stratum ~574).
Shows how much a public score moves and whether the public winner is also the private winner.
Usage: py -3 src/sim_private.py <data_folder>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import pfs, features_v2 as fv

root = sys.argv[1]
base, tabs = pfs.load(root, "train")
T, E = base.PROGRESSDAY.values.astype(float), base.PROGRESS.values.astype(int)
F = fv.build(base, tabs).reset_index(drop=True); keep = fv.usable(F); F = F[keep]; G = fv.groups(keep)
CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
NOSCHED = [c for c in keep if c not in G["schedule"]]

def oof(make, cols, repeats=3):
    P = np.zeros(len(T))
    for r, tr, va in pfs.folds(T, E, 5, repeats, seed=7):
        m = make().fit(F.iloc[tr][cols], T[tr], E[tr]); P[va] += pfs.rank01(m.predict(F.iloc[va][cols]))
    return P / repeats

M = {"cox core": oof(lambda: pfs.CoxRidge(1.0), CORE), "xgb nosched": oof(lambda: pfs.XGBCox(), NOSCHED),
     "et core": oof(lambda: pfs.ETMart(), CORE)}
M["blend3"] = np.mean([pfs.rank01(v) for v in M.values()], 0)
names = list(M); rng = np.random.default_rng(0); n_test = 574; rows = []
for i in range(500):
    idx = rng.choice(len(T), n_test, replace=False); pub = idx[: int(.35 * n_test)]; prv = idx[int(.35 * n_test):]
    rows.append({**{f"pub_{k}": pfs.cindex(T[pub], E[pub], M[k][pub]) for k in names},
                 **{f"prv_{k}": pfs.cindex(T[prv], E[prv], M[k][prv]) for k in names}})
D = pd.DataFrame(rows)
print("Simulated registry stratum, 500 random 35/65 splits of 574 patients")
print(f"{'model':14s} {'public mean':>11s} {'public 90% range':>18s} {'private mean':>12s} {'private 90% range':>18s}")
for k in names:
    p, q = D[f"pub_{k}"], D[f"prv_{k}"]
    print(f"{k:14s} {p.mean():11.4f} {p.quantile(.05):8.4f}-{p.quantile(.95):.4f} {q.mean():12.4f} {q.quantile(.05):8.4f}-{q.quantile(.95):.4f}")
pw = D[[f"pub_{k}" for k in names]].values.argmax(1); vw = D[[f"prv_{k}" for k in names]].values.argmax(1)
print(f"public winner is also private winner in {100*(pw==vw).mean():.0f}% of splits")
print("private winner counts:", dict(zip(*np.unique(np.array(names)[vw], return_counts=True))))
D.describe().to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "sim_private_summary.csv"))
