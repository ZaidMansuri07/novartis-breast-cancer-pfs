"""Pick a blend from ALL saved OOF files (CPU swarm + GPU nets): greedy on split A (seed 101), honest score on split B (seed 202).
Usage: py -3 -W ignore src/blend_select.py <data_folder> <work_folder>"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pfs
from swarm import data, score, greedy

root, work = sys.argv[1], sys.argv[2]
_, T, E, _ = data(root)
OOF = {101: {}, 202: {}}
for f in glob.glob(os.path.join(work, "oof_*.npy")):
    s, n = os.path.basename(f)[4:-4].split("_", 1); OOF[int(s)][n] = np.load(f)
names = sorted(set(OOF[101]) & set(OOF[202]))
L = pd.DataFrame([dict(model=n, C_A=score(OOF[101][n], T, E), C_B=score(OOF[202][n], T, E)) for n in names]).sort_values("C_A", ascending=False)
print(L.to_string(index=False))
base3 = ["cox_core_l21.0", "xgb_nosched_d2", "et_core_l20_mf0.2"]
b3B = np.mean([OOF[202][n] for n in base3], 0)
chosen, hist = greedy(OOF[101], T, E, names, steps=15)
blB = np.mean([OOF[202][n] for n in chosen], 0)
print("\nchosen on A:", chosen)
print(f"current 3-blend   B {score(b3B, T, E):.4f}")
print(f"greedy blend      A {hist[-1]:.4f} | B {score(blB, T, E):.4f}  (B is honest)")
d = np.array([pfs.cindex(T, E, a) - pfs.cindex(T, E, b) for a, b in zip(blB, b3B)])
print(f"paired gain on B: {d.round(4).tolist()} mean {d.mean():+.4f}")
# also: best simple equal blend of top-k by A, scored on B
for k in (3, 5, 8):
    top = list(L.model[:k]); print(f"top-{k} by A, equal weights: B {score(np.mean([OOF[202][n] for n in top], 0), T, E):.4f}  {top}")
L.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "all_models_leaderboard.csv"), index=False)
pd.Series(chosen).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "blend_members.csv"), index=False, header=False)
