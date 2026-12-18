"""OOF predictions of the public 0.71 model (theirs.py) on our fold sets A (101) and B (202), same format as swarm.py.
Usage: py -3 -W ignore src/run_theirs.py <data_folder> <work_folder> [workers]"""
import sys, os, time, warnings, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import pfs, theirs
from swarm import REPEATS, score


def prep(root):
    base, tabs = pfs.load(root, "train")
    T, E = base.PROGRESSDAY.values.astype(float), base.PROGRESS.values.astype(int)
    F = theirs.build_features(base, tabs).reset_index(drop=True); keep = theirs.their_usable(F)
    return F[keep], T, E, theirs.column_sets(keep)


def job(a):
    root, seed, r, tr, va = a
    F, T, E, (C, N, K) = prep(root)
    m = theirs.TheirFinal(C, N, K).fit(F.iloc[tr], T[tr], E[tr])
    return seed, r, va, pfs.rank01(m.predict(F.iloc[va]))


if __name__ == "__main__":
    root, work = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    F, T, E, sets = prep(root); print("their features:", F.shape, "core/nosched/clin", [len(s) for s in sets], flush=True)
    jobs = [(root, s, r, tr, va) for s in (101, 202) for r, tr, va in pfs.folds(T, E, 5, REPEATS, seed=s)]
    P = {s: np.full((REPEATS, len(T)), np.nan) for s in (101, 202)}; t0 = time.time()
    with ProcessPoolExecutor(W) as ex:
        for s, r, va, p in ex.map(job, jobs): P[s][r, va] = p
    for s in P:
        np.save(os.path.join(work, f"oof_{s}_theirs_final.npy"), P[s]); print(f"theirs_final seed{s} C {score(P[s], T, E):.4f}")
    print(f"done in {time.time()-t0:.0f}s")
