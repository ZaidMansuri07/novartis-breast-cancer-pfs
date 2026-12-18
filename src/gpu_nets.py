"""GPU round: DeepSurv-style MLPs (Cox partial-likelihood loss) on the RTX GPU, same folds and OOF format as swarm.py.
Usage: py -3 -W ignore src/gpu_nets.py <data_folder> <work_folder>"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pfs
from swarm import data, score, REPEATS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cox_loss(eta, T, E):
    o = torch.argsort(T, descending=True); eta, E = eta[o], E[o]
    lse = torch.logcumsumexp(eta, 0)                    # log sum over risk set {T_j >= T_i} (ties approximated)
    return -((eta - lse) * E).sum() / E.sum().clamp(min=1)


class DeepSurv:
    def __init__(self, hidden=64, layers=2, drop=0.3, wd=1e-3, lr=1e-3, epochs=300, seeds=5):
        self.h, self.L, self.drop, self.wd, self.lr, self.ep, self.seeds = hidden, layers, drop, wd, lr, epochs, seeds

    def _net(self, d):
        mods, k = [], d
        for _ in range(self.L): mods += [torch.nn.Linear(k, self.h), torch.nn.SELU(), torch.nn.AlphaDropout(self.drop)]; k = self.h
        return torch.nn.Sequential(*mods, torch.nn.Linear(k, 1)).to(DEV)

    def fit(self, X, T, E):
        self.st = pfs._prep_fit(X); Z = torch.tensor(pfs._prep(self.st, X), dtype=torch.float32, device=DEV)
        Tt = torch.tensor(T, dtype=torch.float32, device=DEV); Et = torch.tensor(E, dtype=torch.float32, device=DEV)
        self.nets = []
        for s in range(self.seeds):
            torch.manual_seed(s); net = self._net(Z.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            for _ in range(self.ep):
                net.train(); opt.zero_grad(); loss = cox_loss(net(Z).squeeze(1), Tt, Et); loss.backward(); opt.step()
            net.eval(); self.nets.append(net)
        return self

    def predict(self, X):
        Z = torch.tensor(pfs._prep(self.st, X), dtype=torch.float32, device=DEV)
        with torch.no_grad():
            return np.mean([pfs.rank01(n(Z).squeeze(1).cpu().numpy()) for n in self.nets], 0)


NETS = {
    "nn_core_h32_d05": ("core", lambda: DeepSurv(hidden=32, layers=1, drop=0.5, wd=1e-2, epochs=200)),
    "nn_core_h64_d03": ("core", lambda: DeepSurv(hidden=64, layers=2, drop=0.3, wd=1e-2, epochs=200)),
    "nn_clin_h32_d05": ("clin", lambda: DeepSurv(hidden=32, layers=1, drop=0.5, wd=1e-2, epochs=200)),
    "nn_core_h128_d05_long": ("core", lambda: DeepSurv(hidden=128, layers=2, drop=0.5, wd=5e-2, lr=5e-4, epochs=400)),
}

if __name__ == "__main__":
    root, work = sys.argv[1], sys.argv[2]; os.makedirs(work, exist_ok=True)
    print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "", flush=True)
    F, T, E, sets = data(root)
    for name, (s, mk) in NETS.items():
        for seed in (101, 202):
            t0 = time.time(); X = F[sets[s]]; P = np.full((REPEATS, len(T)), np.nan)
            for r, tr, va in pfs.folds(T, E, 5, REPEATS, seed=seed):
                m = mk().fit(X.iloc[tr], T[tr], E[tr]); P[r, va] = pfs.rank01(m.predict(X.iloc[va]))
            np.save(os.path.join(work, f"oof_{seed}_{name}.npy"), P)
            print(f"{name:26s} seed{seed} C {score(P, T, E):.4f} ({time.time()-t0:.0f}s)", flush=True)
