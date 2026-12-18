"""Usage: py -3 src/run_cv.py <data_folder> [repeats]. Prints paired CV results; writes results/cv_results.csv (scores only, no data)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import pfs

root = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10
base, tabs = pfs.load(root, "train")
T, E = base.PROGRESSDAY.values.astype(float), base.PROGRESS.values.astype(int)
print("n", len(base), "events", E.sum(), "median T", np.median(T))
fl = pfs.folds(T, E, 5, R, seed=2026)
rows = []
def run(name, make, F):
    s = pfs.cv(make, F, T, E, fl); rows.append(dict(name=name, mean=s.mean(), sd=s.std(ddof=1), n=len(s), scores=list(s)))
    print(f"{name:42s} C {s.mean():.4f} sd {s.std(ddof=1):.4f}", flush=True); return s

F0 = pfs.features(base, tabs, with_delta=False); cols0 = pfs.usable_columns(F0); F0 = F0[cols0]
F1 = pfs.features(base, tabs, with_delta=True);  cols1 = pfs.usable_columns(F1); F1 = F1[cols1]
print("features: static+agg", F0.shape, "| +trajectory deltas/slopes", F1.shape)
a = run("cox ridge, no deltas", lambda: pfs.CoxRidge(1.0), F0)
b = run("cox ridge, + deltas/slopes", lambda: pfs.CoxRidge(1.0), F1)
c = run("xgb cox, no deltas", lambda: pfs.XGBCox(), F0)
d = run("xgb cox, + deltas/slopes", lambda: pfs.XGBCox(), F1)
e = run("extra trees martingale, + deltas", lambda: pfs.ETMart(), F1)
f = run("blend (cox+xgb+et), + deltas", lambda: pfs.Blend([lambda: pfs.CoxRidge(1.0), lambda: pfs.XGBCox(), lambda: pfs.ETMart()]), F1)
print("paired gain from deltas (cox): %.4f +- %.4f" % ((b - a).mean(), (b - a).std(ddof=1) / np.sqrt(len(a))))
print("paired gain from deltas (xgb): %.4f +- %.4f" % ((d - c).mean(), (d - c).std(ddof=1) / np.sqrt(len(c))))
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "cv_results.csv"), index=False)
