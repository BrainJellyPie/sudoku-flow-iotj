"""Sudoku Flow core: data access, tariff blocks, margin-free chart, Sinkhorn decoder, controlled rounding.

Notation. A neighbourhood is a positive matrix X (N homes x T intervals). Tariff blocks partition the T columns into K sets.
  R[i,k] = sum_{t in block k} X[i,t]   (bill of home i in block k)
  C[t]   = sum_i X[i,t]                (feeder load)
Every positive X is in one-to-one correspondence with (R, C, Omega), where Omega is log X double-centred inside each block.
Omega lives in a fixed linear space V that does not depend on R or C; the decoder is the unique matrix with margins (R, C)
and interaction Omega, found by Sinkhorn scaling.
"""
import numpy as np, torch, numba as nb, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def blocks(name, variant=None):
    """block index (0..K-1) of every interval of a Monday-to-Sunday week"""
    if name == 'lcl':
        h = np.tile(np.arange(48), 7); d = np.repeat(np.arange(7), 48)
        tou = np.where(h < 14, 0, np.where((h >= 32) & (h < 40), 2, 1))                       # night, day, 16-20 h peak
        if variant == 'flat': return np.zeros(336, int)
        if variant == 'daily': return d
        if variant == 'dailytou': return d * 3 + tou
        return tou
    h = np.tile(np.arange(24), 7); d = np.repeat(np.arange(7), 24)
    if name == 'goi':                                                                        # Spanish 2.0TD periods: valle, llano, punta
        pun = ((h >= 10) & (h < 14)) | ((h >= 18) & (h < 22)); val = (h < 8) | (d >= 5)
        return np.where(val, 0, np.where(pun, 2, 1))
    if name == 'heat': return np.zeros(168, int)                                             # flat heat tariff
    raise KeyError(name)


class Data:
    def __init__(s, name, variant=None):
        z = np.load(f'{ROOT}/data/{name}.npz'); s.name = name
        s.W, s.tr, s.va, s.te = z['W'], z['tr'], z['va'], z['te']; s.unit = float(z['unit']); s.wtr, s.wte = z['wk_tr'], z['wk_te']
        s.T = s.W.shape[2]; s.perday = s.T // 7; s.bl = blocks(name, variant); s.K = s.bl.max() + 1
        s.B = torch.tensor(np.stack([s.bl == k for k in range(s.K)]).astype(np.float32))      # K x T
        s.floor = float(z['floor']); s.p = s.T // 84                                         # training floor (kWh); patch = 2 hours
        x = np.log(np.maximum(s.W[s.tr][:, s.wtr[::4]] * s.unit, s.floor)); s.mu, s.sd = float(x.mean()), float(x.std())

    def groups(s, homes, weeks, N, n, seed):
        """n fixed neighbourhoods of N distinct homes, one week each"""
        r = np.random.default_rng(seed); out = []
        while len(out) < n:
            q = r.permutation(homes)
            for i in range(0, len(q) - N + 1, N):
                out.append((q[i:i + N], int(r.choice(weeks))))
                if len(out) == n: break
        return out

    def kwh(s, g): return s.W[g[0], g[1]] * s.unit


# ---------------------------------------------------------------- chart
def margins(X, B): return X @ B.T, X.sum(-2)


def center(L, B):
    """project onto V: remove home-by-block means and interval means inside each block.  L [...,N,T]"""
    n = B.sum(1); L = L - ((L @ B.T) / n) @ B
    return L - L.mean(-2, keepdim=True)


def log_indep(R, C, B):
    """log of the independence table R_ik C_t / total_k : [...,N,T]"""
    tot = R.sum(-2, keepdim=True)
    return torch.log((R / tot.clamp_min(1e-12)).clamp_min(1e-9)) @ B + torch.log(C.clamp_min(1e-9)).unsqueeze(-2)


def sinkhorn(L, R, C, B, it=200, tol=1e-10, info=False):
    """matrix with margins (R, C) whose interaction equals that of exp(L). float64."""
    dt = torch.float64; L, R, C, B = L.to(dt), R.to(dt), C.to(dt), B.to(dt)
    A = torch.exp((L - L.amax(-1, keepdim=True)).clamp_min(-40)); k = 0; err = []
    for k in range(it):
        A = A * ((R / (A @ B.T).clamp_min(1e-300)) @ B)
        c = A.sum(-2); e = ((c - C).abs() / C.clamp_min(1e-12)).amax().item(); err.append(e)
        A = A * (C / c.clamp_min(1e-300)).unsqueeze(-2)
        if e < tol: break
    return (A, err) if info else A


def decode(Om, R, C, B, **k): return sinkhorn(Om.to(torch.float64) + log_indep(R.double(), C.double(), B.double()), R, C, B, **k)


def encode(X, B, floor): return center(torch.log(X.clamp_min(floor)), B)


# ---------------------------------------------------------------- unbiased controlled rounding (alternating cycles)
@nb.njit(cache=True)
def _round_block(F, u):
    """F: fractional parts (n x m) whose row and column sums are integers. Returns a 0/1 matrix with the same margins, E[Z]=F."""
    n, m = F.shape; F = F.copy(); eps = 1e-7; iu = 0; nu = len(u)
    rp = np.zeros(n, nb.int64); path_r = np.empty(2 * (n + m) + 4, nb.int64); path_c = np.empty(2 * (n + m) + 4, nb.int64)
    seen_r = np.full(n, -1, nb.int64); seen_c = np.full(m, -1, nb.int64)
    for i in range(n):
        for j in range(m):
            if F[i, j] < eps: F[i, j] = 0.
            elif F[i, j] > 1 - eps: F[i, j] = 1.
    i0 = 0
    while i0 < n:
        j0 = -1
        for j in range(m):
            if 0. < F[i0, j] < 1.: j0 = j; break
        if j0 < 0: i0 += 1; continue
        # walk: row i -> column j -> row i' -> column j' ... until a row or column repeats
        L = 0; seen_r[:] = -1; seen_c[:] = -1; i = i0; j = j0; start = -1; dead = False
        seen_r[i] = 0
        while True:
            path_r[L] = i; path_c[L] = j; L += 1                    # horizontal arrival at (i,j)
            if seen_c[j] >= 0: start = seen_c[j]; break              # column repeats: cycle from the cell that left this column
            seen_c[j] = L
            k = -1; off = int(u[iu % nu] * n); iu += 1
            for q in range(n):
                a = (q + off) % n
                if a != i and 0. < F[a, j] < 1.: k = a; break
            if k < 0: dead = True; break
            i = k; path_r[L] = i; path_c[L] = j; L += 1             # vertical arrival
            if seen_r[i] >= 0: start = seen_r[i]; break
            seen_r[i] = L
            k = -1; off = int(u[iu % nu] * m); iu += 1
            for q in range(m):
                a = (q + off) % m
                if a != j and 0. < F[i, a] < 1.: k = a; break
            if k < 0: dead = True; break
            j = k
        if dead:                                                    # numerical residue: a single fractional cell left in a line
            F[i, j] = 1. if F[i, j] >= .5 else 0.
            continue
        up = 1.; dn = 1.                                            # alternate signs along the cycle cells start..L-1
        for q in range(start, L):
            f = F[path_r[q], path_c[q]]
            if (q - start) % 2 == 0: up = min(up, 1 - f); dn = min(dn, f)
            else: up = min(up, f); dn = min(dn, 1 - f)
        s = up if u[iu % nu] < dn / (up + dn) else -dn; iu += 1
        for q in range(start, L):
            a, b = path_r[q], path_c[q]; f = F[a, b] + (s if (q - start) % 2 == 0 else -s)
            F[a, b] = 0. if f < eps else 1. if f > 1 - eps else f
    return F


def controlled_round(A, bl, rng):
    """A [N,T] in integer units with integer block margins -> integer matrix with identical margins, |Z-A|<1, unbiased"""
    A = np.asarray(A, np.float64); Z = np.floor(A + 1e-9); F = np.clip(A - Z, 0, 1)
    for k in range(bl.max() + 1):
        c = np.where(bl == k)[0]; Z[:, c] += _round_block(np.ascontiguousarray(F[:, c]), rng.random(200003))
    return Z.astype(np.int64)


def release(Om, R_int, C_int, bl, unit, rng, B):
    """decode + controlled rounding for one neighbourhood; returns integer units"""
    A = decode(Om, torch.tensor(R_int * unit), torch.tensor(C_int * unit), B, it=2000, tol=1e-12).numpy() / unit
    Z = controlled_round(A, bl, rng); bad = repair(Z, R_int, C_int, bl)
    return Z, bad


def repair(Z, R_int, C_int, bl):
    """remove any +-1 residue left by floating point; returns the number of repaired units"""
    K = bl.max() + 1; bad = 0
    for k in range(K):
        c = np.where(bl == k)[0]
        for _ in range(1000):
            dr = R_int[:, k] - Z[:, c].sum(1); dc = C_int[c] - Z[:, c].sum(0)
            if not dr.any() and not dc.any(): break
            bad += 1; i = np.argmax(np.abs(dr)) if dr.any() else -1; j = np.argmax(np.abs(dc)) if dc.any() else -1
            if i >= 0 and j >= 0 and dr[i] * dc[j] > 0: Z[i, c[j]] += np.sign(dr[i])
            elif i >= 0:
                s = np.sign(dr[i]); i2 = np.argmin(dr * s)
                q = c[np.argmax(Z[i2, c] if s > 0 else Z[i, c])]; Z[i, q] += s; Z[i2, q] -= s
            else:
                s = np.sign(dc[j]); j2 = np.argmin(dc * s); a = np.argmax(Z[:, c[j2]] if s > 0 else Z[:, c[j]]); Z[a, c[j]] += s; Z[a, c[j2]] -= s
    return bad
