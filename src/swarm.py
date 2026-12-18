"""Swarm: many survival models in parallel, honest blend selection.
Split A (fold seed 101) picks the blend greedily; split B (fold seed 202) scores it, so the gain is not selection luck.
Out-of-fold predictions are saved to <work_folder> (OUTSIDE the repo: they are row-level, derived from competition data).
Usage: py -3 -W ignore src/swarm.py <data_folder> <work_folder> [workers]"""
import sys, os, time, warnings, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import pfs, features_v2 as fv

REPEATS = 3


def data(root):
    base, tabs = pfs.load(root, "train")
    T, E = base.PROGRESSDAY.values.astype(float), base.PROGRESS.values.astype(int)
    F = fv.build(base, tabs).reset_index(drop=True); keep = fv.usable(F); G = fv.groups(keep)
    sets = {"core": [c for c in keep if c not in G["schedule"] and c not in G["sparse"]],
            "nosched": [c for c in keep if c not in G["schedule"]]}
    sets["clin"] = [c for c in sets["core"] if c.startswith(("p_", "e_", "q_", "m_", "r_", "s_", "v_bmi", "v_wpct"))]
    return F[keep], T, E, sets


class Mart:
    """Any sklearn-style regressor on martingale residuals."""
    def __init__(self, kind, **kw): self.kind, self.kw = kind, kw
    def fit(self, X, T, E):
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        y = pfs.martingale(T, E)
        if self.kind == "lgb":
            import lightgbm as lgb
            self.m = lgb.LGBMRegressor(verbose=-1, n_jobs=1, **self.kw); self.m.fit(X.values.astype(float), y); self.raw = True; return self
        self.st = pfs._prep_fit(X); Z = pfs._prep(self.st, X); self.raw = False
        M = {"et": ExtraTreesRegressor, "rf": RandomForestRegressor, "hgb": HistGradientBoostingRegressor, "ridge": Ridge}[self.kind]
        kw = dict(self.kw)
        if self.kind in ("et", "rf"): kw["n_jobs"] = 1
        self.m = M(**kw).fit(Z, y); return self
    def predict(self, X): return self.m.predict(X.values.astype(float) if self.raw else pfs._prep(self.st, X))


class XGBSeeds:
    def __init__(self, k=3, **kw): self.k, self.kw = k, kw
    def fit(self, X, T, E): self.ms = [pfs.XGBCox(seed=s, nthread=1, **self.kw).fit(X, T, E) for s in range(self.k)]; return self
    def predict(self, X): return np.mean([m.predict(X) for m in self.ms], 0)


def zoo():
    Z = {}
    for l2 in (0.3, 1.0, 3.0):
        for s in ("core", "clin", "nosched"):
            Z[f"cox_{s}_l2{l2}"] = (s, lambda l2=l2: pfs.CoxRidge(l2))
    for d in (1, 2, 3):
        for s in ("core", "nosched"):
            Z[f"xgb_{s}_d{d}"] = (s, lambda d=d: XGBSeeds(3, max_depth=d, rounds={1: 800, 2: 400, 3: 300}[d]))
    Z["xgb_nosched_d2_slow"] = ("nosched", lambda: XGBSeeds(3, max_depth=2, eta=0.01, rounds=800))
    Z["xgb_nosched_d2_col03"] = ("nosched", lambda: XGBSeeds(3, max_depth=2, colsample_bynode=0.3))
    for leaf in (10, 20, 40):
        for mf in (0.2, 0.5):
            Z[f"et_core_l{leaf}_mf{mf}"] = ("core", lambda leaf=leaf, mf=mf: Mart("et", n_estimators=500, min_samples_leaf=leaf, max_features=mf, random_state=0))
    Z["et_nosched_l20"] = ("nosched", lambda: Mart("et", n_estimators=500, min_samples_leaf=20, max_features=0.3, random_state=0))
    Z["rf_core_l20"] = ("core", lambda: Mart("rf", n_estimators=500, min_samples_leaf=20, max_features=0.3, random_state=0))
    Z["hgb_core"] = ("core", lambda: Mart("hgb", max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=30, l2_regularization=5.0, random_state=0))
    Z["lgb_nosched"] = ("nosched", lambda: Mart("lgb", n_estimators=400, learning_rate=.02, num_leaves=7, min_child_samples=25, subsample=.8, subsample_freq=1, colsample_bytree=.5, reg_lambda=5, random_state=0))
    Z["ridge_mart_core"] = ("core", lambda: Mart("ridge", alpha=300.0))
    return Z


def oof_job(args):
    root, name, seed = args
    F, T, E, sets = data(root); s, mk = zoo()[name]; X = F[sets[s]]
    P = np.full((REPEATS, len(T)), np.nan); t0 = time.time()
    for r, tr, va in pfs.folds(T, E, 5, REPEATS, seed=seed):
        m = mk().fit(X.iloc[tr], T[tr], E[tr]); P[r, va] = pfs.rank01(m.predict(X.iloc[va]))   # rank inside each fold
    return name, seed, P, time.time() - t0


def score(P, T, E):   # mean over repeats of the pooled-OOF C (folds ranked separately, as in a real test batch)
    return float(np.mean([pfs.cindex(T, E, p) for p in P]))


def greedy(OOF, T, E, names, steps=12):
    """Caruana forward selection with replacement, on rank-averaged OOF."""
    chosen, cur, hist = [], None, []
    for _ in range(steps):
        best = None
        for n in names:
            cand = OOF[n] if cur is None else (cur * len(chosen) + OOF[n]) / (len(chosen) + 1)
            sc = score(cand, T, E)
            if best is None or sc > best[0]: best = (sc, n, cand)
        if hist and best[0] <= hist[-1] + 1e-5: break
        chosen.append(best[1]); cur = best[2]; hist.append(best[0])
    return chosen, hist


if __name__ == "__main__":
    root, work = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(work, exist_ok=True)
    _, T, E, _ = data(root); names = list(zoo()); jobs = [(root, n, s) for s in (101, 202) for n in names]
    print(f"{len(names)} models x 2 split sets = {len(jobs)} jobs on {W} workers", flush=True)
    OOF = {101: {}, 202: {}}; t0 = time.time()
    with ProcessPoolExecutor(W) as ex:
        for f in as_completed([ex.submit(oof_job, j) for j in jobs]):
            n, s, P, dt = f.result(); OOF[s][n] = P; np.save(os.path.join(work, f"oof_{s}_{n}.npy"), P)
            print(f"[{time.time()-t0:5.0f}s] {n:28s} seed{s} C {score(P, T, E):.4f} ({dt:.0f}s)", flush=True)
    rows = [dict(model=n, C_A=score(OOF[101][n], T, E), C_B=score(OOF[202][n], T, E)) for n in names]
    L = pd.DataFrame(rows).sort_values("C_A", ascending=False); print("\n", L.to_string(index=False))
    base3 = ["cox_core_l21.0", "xgb_nosched_d2", "et_core_l20_mf0.2"]
    b3 = {s: np.mean([OOF[s][n] for n in base3], 0) for s in OOF}
    chosen, hist = greedy(OOF[101], T, E, names)
    blendB = np.mean([OOF[202][n] for n in chosen], 0)
    print("\ngreedy blend (picked on A):", chosen)
    print(f"current-style 3 blend: A {score(b3[101], T, E):.4f} | B {score(b3[202], T, E):.4f}")
    print(f"greedy blend         : A {hist[-1]:.4f} | B {score(blendB, T, E):.4f}   <- B is the honest number")
    d = np.array([pfs.cindex(T, E, a) - pfs.cindex(T, E, b) for a, b in zip(blendB, b3[202])])
    print(f"paired gain on B per repeat: {d.round(4).tolist()}  mean {d.mean():+.4f}")
    L.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "swarm_leaderboard.csv"), index=False)
    pd.Series(chosen).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "swarm_blend_members.csv"), index=False, header=False)
