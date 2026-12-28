"""Growth factors of all fictional tables, and lowest voltages of the neighbourhood with the median error at the growth factor of its real homes. usage: voltage_map.py
Needs ../../sudoku/samples/grid_*.npz and ../samples/calib_*_1.npz, writes ../samples/growth_all.npz"""
from base import *
import grid as GR
zg = np.load(GR.F); Zm, ph = zg['Z'], zg['ph']; LIM = 216.2


def growth(Y):
    """factor of demand growth for which the lowest voltage of the week reaches the limit"""
    o = []
    for y in Y:
        k = np.union1d(np.argsort(-y.max(0))[:120], np.argsort(-y.sum(0))[:120]); lo, hi = .1, 12.
        for _ in range(18): m = (lo + hi) / 2; v = GR.solve(y[:, k] * 2 * m, Zm, ph).min(); lo, hi = (lo, m) if not np.isfinite(v) or v < LIM else (m, hi)
        o.append((lo + hi) / 2)
    return np.array(o)


G = groups(D, 55, (42, 44, 46)); X = real(D, G) * D.unit; R, C = margins(torch.tensor(X), D.B.double()); I = BL.indep(R, C, D).numpy()
Ys = [np.load(f'{ROOT}/samples/grid_{s}.npz')['Y'].astype(float) for s in range(3)] + [np.load(f'{OUT}/samples/calib_{s}_1.npz')['Y'] * D.unit for s in range(3)]
r, A = growth(X), np.array([growth(Y) for Y in Ys]); e = np.abs(A[0] / r - 1); i = int(np.argsort(e)[len(e) // 2]); f = r[i]
np.savez(f'{OUT}/samples/growth_all.npz', real=r, split=growth(I), fict=A, map_real=GR.solve(X[i] * 2 * f, Zm, ph).min(1), map_fict=GR.solve(Ys[0][i] * 2 * f, Zm, ph).min(1), map_growth=f, map_fict_growth=A[0][i])
print(len(A), 'tables, mean absolute error of a single table (%)', np.abs(A / r - 1).mean() * 100, 'of their mean (%)', np.abs(A.mean(0) / r - 1).mean() * 100, 'share of the real factors inside the range', ((r >= A.min(0)) & (r <= A.max(0))).mean())
