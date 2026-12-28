"""Common part of the further studies: data set, evaluation of a set of neighbourhoods, and scaling to given integer totals.
Every script of this folder is called as  <script>.py <study> <seed> <dataset>  and reads the trained networks and tables of ../../sudoku.
Results are written to ../res, tables to ../samples. All computations of this folder use full precision."""
import os, sys, time
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MAIN = os.path.join(os.path.dirname(OUT), 'sudoku', 'code'); sys.path.insert(0, MAIN)
ARG = sys.argv[1:]; st = ARG[0] if ARG else 'none'; seed = int(ARG[1]) if len(ARG) > 1 else 0; ds = ARG[2] if len(ARG) > 2 else 'lcl'
import torch


class _full:
    """full precision everywhere"""
    def __init__(s, *a, **k): pass
    def __enter__(s): return s
    def __exit__(s, *a): return False
torch.autocast = _full
from run_sudoku import *
D = Data(ds); day = D.perday; B = D.B.numpy().astype(float); t0 = time.time()
lg = lambda A: torch.log(torch.tensor(np.maximum(A, D.floor * .5)))


class Bench:
    """the evaluation of run_sudoku.evaluate for one set of real neighbourhoods"""
    def __init__(s, G):
        s.G = G; s.W = real(D, G); s.X = X = s.W * D.unit; s.n, s.N, s.T = X.shape; s.R, s.C = X @ B.T, X.sum(1); s.rk = Rocket(s.T); s.fr, s.rr = feats(X, day), s.rk(X); s.half = np.arange(s.n) % 2 == 0; s.xt, s.yt = lagset(X[~s.half][:, ::3], day)
        s.lab = AT.day_labels(X, day); s.cf = AT.ctx_feats(s.R, s.C, day, B); s.Xs = np.stack([D.W[g[0], g[1] - 2] for g in G]) * D.unit
    def base(s): return dict(tstr_real=tstr(s.X[s.half], s.xt, s.yt, day), attr={k: AT.attr_attack(v, s.cf) for k, v in s.lab.items()}, link=float(AT.link_attack(None, s.R, s.Xs, B, day).mean()), attr_real={k: AT.attr_attack(v, np.concatenate([s.cf, AT.rel_feats(s.X, day)], -1)) for k, v in s.lab.items()}, link_real=float(AT.link_attack(s.X, s.R, s.Xs, B, day).mean()))
    def realism(s, Yi): Y = Yi * D.unit; b, c = Y @ B.T, Y.sum(1); e = dict(bill=float((np.abs(b - s.R) / np.maximum(s.R, D.unit)).mean() * 100), feeder=float((np.abs(c - s.C) / np.maximum(s.C, D.unit)).mean() * 100), c2st=c2st(s.fr, feats(Y, day), s.n, s.N), rocket=c2st(s.rr, s.rk(Y), s.n, s.N, 'ridge'), tstr=tstr(Y[s.half], s.xt, s.yt, day)); e.update(marg(s.X, Y, day)); return e
    def privacy(s, Yi): Y = Yi * D.unit; return dict(attr={k: AT.attr_attack(v, np.concatenate([s.cf, AT.rel_feats(Y, day)], -1)) for k, v in s.lab.items()}, link=float(AT.link_attack(Y, s.R, s.Xs, B, day).mean()))


def finish2(L, Ri, Ci, rng):
    """scaling to given integer totals + unbiased rounding"""
    Z = np.empty(L.shape, np.int32)
    for i in range(0, len(L), 8): A = sinkhorn(L[i:i + 8], torch.tensor(Ri[i:i + 8] * 1.), torch.tensor(Ci[i:i + 8] * 1.), D.B, it=3000, tol=1e-12).numpy(); Z[i:i + 8] = [controlled_round(a, D.bl, rng) for a in A]
    for q_, a, b in zip(Z, Ri, Ci): repair(q_, a, b, D.bl)
    assert (np.stack([Z[..., D.bl == k].sum(-1) for k in range(D.K)], -1) == Ri).all() and (Z.sum(1) == Ci).all() and Z.min() >= 0; return Z
