"""Realism metrics. All functions take arrays [groups, N, T] in kWh."""
import numpy as np, torch, lightgbm as lgb, warnings
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import RidgeClassifierCV, LogisticRegression
warnings.filterwarnings('ignore')


def feats(Y, day):
    """load features of a home-week, for any number of intervals per day"""
    T = Y.shape[-1]; Y = np.asarray(Y, np.float64).reshape(-1, T); d = Y.reshape(-1, 7, day); l = np.log(np.maximum(Y, 0) + .01)
    a = [l.mean(1), l.std(1), Y.max(1), Y.min(1), np.quantile(Y, .95, 1), np.quantile(Y, .05, 1)]; z = (l - l.mean(1, keepdims=True)) / (l.std(1, keepdims=True) + 1e-6)
    a += [(z[:, k:] * z[:, :-k]).mean(1) for k in (1, 2, 3, 4, day, 2 * day, 6 * day)] + [np.abs(np.diff(l, axis=1)).mean(1), np.abs(np.diff(l, axis=1)).max(1), d.std(1).mean(1), d.max(2).std(1)]
    return np.c_[np.stack(a, 1), z.reshape(-1, 7, day).mean(1)[:, ::4 if day == 48 else 2]]


def split(G, N): g = (np.arange(G * N) // N) % 2 == 0; return g


def c2st(fr, ff, G, N, model='lgbm'):
    """classifier two-sample test, trained on half of the neighbourhoods and scored on the other half, both ways"""
    g = split(G, N); X = np.r_[fr, ff]; y = np.r_[np.ones(len(fr)), np.zeros(len(ff))]; g = np.r_[g, g]; out = []
    for a in (g, ~g):
        if model == 'lgbm': s = lgb.LGBMClassifier(n_estimators=100, min_child_samples=10, verbose=-1, n_jobs=1, random_state=0).fit(X[~a], y[~a]).predict_proba(X[a])[:, 1]
        else:
            m, sd = X[~a].mean(0), X[~a].std(0) + 1e-6; s = RidgeClassifierCV(alphas=np.logspace(1, 6, 11)).fit((X[~a] - m) / sd, y[~a]).decision_function((X[a] - m) / sd)
        out.append(roc_auc_score(y[a], s))
    return float(np.mean(out))


class Rocket:
    """random convolution features on the standardised log profile (level is kept as an extra input), 1,000 kernels"""
    def __init__(s, T, n=1000, seed=0):
        g = torch.Generator().manual_seed(seed); s.k = []; r = np.random.default_rng(seed)
        for dil in (1, 2, 4, 8, 16, 24, 48):
            if 8 * dil >= T: continue
            w = torch.randn(n // 7, 1, 9, generator=g); w = w - w.mean(-1, keepdim=True); s.k.append((w, dil, None))
        s.b = None

    @torch.no_grad()
    def __call__(s, Y):
        T = Y.shape[-1]; l = torch.log(torch.tensor(np.maximum(Y, 0).reshape(-1, T) + .01, dtype=torch.float32)); m, sd = l.mean(1, keepdim=True), l.std(1, keepdim=True) + 1e-6; z = ((l - m) / sd)[:, None]; F = [m, sd]
        fit = s.b is None
        if fit: s.b = []
        for i, (w, d, _) in enumerate(s.k):
            h = torch.cat([torch.nn.functional.conv1d(z[j:j + 512], w, dilation=d, padding=4 * d) for j in range(0, len(z), 512)])
            if fit: q = torch.linspace(.1, .9, len(w))[torch.randperm(len(w), generator=torch.Generator().manual_seed(i))]; s.b.append(torch.stack([torch.quantile(h[:400, a].flatten()[:200000], q[a]) for a in range(len(w))]))
            F += [(h > s.b[i][None, :, None]).float().mean(-1), h.amax(-1)]
        return torch.cat(F, 1).numpy().astype(np.float64)


def lagset(Y, day):
    T = Y.shape[-1]; Y = np.log(np.maximum(np.asarray(Y).reshape(-1, T), 0) + .01); f = [Y[:, day - j:T - j] for j in (1, 2, 3, 4, day - 1, day)]; hh = np.tile(np.arange(day), 7)[day:]
    return np.stack(f + [np.broadcast_to(hh, f[0].shape)], -1).reshape(-1, 7), Y[:, day:].ravel()


def tstr(Yf, xt, yt, day, seed=0, n=60000):
    """train a one-step forecaster on the released homes, test on other real homes (squared error of log load)"""
    r = np.random.default_rng(seed); a, b = lagset(Yf, day); q = r.choice(len(b), min(n, len(b)), replace=False)
    return float(np.mean((lgb.LGBMRegressor(n_estimators=100, verbose=-1, n_jobs=1, random_state=0).fit(a[q], b[q]).predict(xt) - yt) ** 2))


def wass(a, b, n=20000, seed=0):
    r = np.random.default_rng(seed); q = np.linspace(.002, .998, 400); return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean())


def marg(Yr, Yf, day):
    """distribution distances: half-hour values, home peaks, step changes, autocorrelation, mean daily shape across homes"""
    L = lambda Y: np.log(np.maximum(np.asarray(Y, np.float64), 0) + .01); lr, lf = L(Yr), L(Yf); T = Yr.shape[-1]
    ac = lambda l: np.array([np.mean([(z[k:] * z[:-k]).mean() for z in ((l.reshape(-1, T) - l.reshape(-1, T).mean(1, keepdims=True)) / (l.reshape(-1, T).std(1, keepdims=True) + 1e-6))[::4]]) for k in (1, 2, 4, 8, day // 2, day, 2 * day, 7 * day - day)])
    return dict(w_val=wass(lr, lf), w_peak=wass(np.asarray(Yr).max(-1), np.asarray(Yf).max(-1)), w_step=wass(np.diff(lr, axis=-1), np.diff(lf, axis=-1)), w_min=wass(lr.min(-1), lf.min(-1)), acf=float(np.abs(ac(lr) - ac(lf)).mean()))
