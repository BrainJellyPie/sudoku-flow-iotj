"""Matched and jointly matched real weeks for given totals. Candidates: training homes in the eight training weeks whose mean load is closest to the feeder load per home."""
import numpy as np


def realweeks(D, R, C, seed, K=1000, starts=3):
    B = D.B.numpy().astype(float); n, N = R.shape[:2]; T = C.shape[1]; M = np.stack([D.W[D.tr][:, w].mean(0) for w in D.wtr]) * D.unit; r = np.random.default_rng(700 + seed); YM, YJ = np.empty((n, N, T)), np.empty((n, N, T)); q = np.log(R + .01); cache = {}
    for g in range(n):
        wk = tuple(sorted(np.asarray(D.wtr)[np.argsort(((C[g] / N - M) ** 2).sum(1))[:8]].tolist()))
        if wk not in cache:
            if len(cache) > 3: cache.clear()
            L = D.W[D.tr][:, list(wk)].reshape(-1, T); L = L[r.permutation(len(L))[:30000]] * D.unit; cache[wk] = (L, np.log(L @ B.T + .01))
        L, lr_ = cache[wk]; d = ((q[g][:, None] - lr_[None]) ** 2).sum(-1); I = np.argpartition(d, K, 1)[:, :K]; dd = np.take_along_axis(d, I, 1); I10 = np.take_along_axis(I, np.argsort(dd, 1)[:, :10], 1); YM[g] = L[I10[np.arange(N), r.integers(10, size=N)]]
        P = L[I]; P = P * np.einsum('nk,kt->nt', R[g], B)[:, None] / np.einsum('nqk,kt->nqt', np.maximum(P @ B.T, 1e-9), B); P = P.astype(np.float32); Cg = C[g].astype(np.float32); win = None
        for rs in range(starts):
            c = r.integers(K, size=N); S_ = P[np.arange(N), c].sum(0); best = float(((S_ - Cg) ** 2).sum())
            for sw in range(30):
                ch = False
                for i in r.permutation(N):
                    A = S_ - P[i, c[i]]; v = ((P[i] + (A - Cg)) ** 2).sum(1); j = int(v.argmin())
                    if v[j] < best * (1 - 1e-6): S_ = A + P[i, j]; c[i] = j; best = float(v[j]); ch = True
                if not ch: break
            if win is None or best < win[0]: win = (best, c.copy())
        YJ[g] = P[np.arange(N), win[1]]
    return YM, YJ
