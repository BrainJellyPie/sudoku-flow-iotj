"""Stored tables of one trained model, and the classifier for groups of eight homes."""
from base import *
z = np.load(f'{ROOT}/samples/{ds}_{seed}.npz'); G = groups(D); W = z['real'].astype(np.int64); X = W * D.unit; n, N, T = X.shape
def tab_(m): return z[m] * D.unit
ALL = ['laplace+P', 'zerosum+P', 'micro+P', 'indep+P', 'hotdeck+P', 'gmm+P', 'timevae+P', 'faraday+P', 'wgan+P', 'energydiff+P', 'smartmeterfm+P', 'pcfm+P'] + (['nocross+P', 'condflow+P'] if ds == 'lcl' else []) + ['ours']


def groupstats(Y, r, k=8, reps=1):
    """statistics of groups of k homes that a view of single homes cannot give. returns [tables*groups, features], group id"""
    n, N, T = Y.shape; F = []; gid = []; L = np.log(np.maximum(Y, 0) + .01); zl = (L - L.mean(-1, keepdims=True)) / (L.std(-1, keepdims=True) + 1e-6); step = L[..., 1:] - L[..., :-1]; zs = (step - step.mean(-1, keepdims=True)) / (step.std(-1, keepdims=True) + 1e-6)
    pk = Y >= 2 * Y.mean(-1, keepdims=True)
    for g in range(n):
        for q in np.array_split(np.arange(N), N // k):
            y = Y[g, q]; S_ = y.sum(0); iu = np.triu_indices(k, 1); c = (zl[g, q] @ zl[g, q].T / T)[iu]; cs = (zs[g, q] @ zs[g, q].T / T)[iu]; act = pk[g, q].sum(0); d = S_.reshape(7, day)
            F.append(np.r_[c.mean(), c.std(), np.quantile(c, [.1, .9]), cs.mean(), cs.std(), np.quantile(cs, [.1, .9]), S_.max() / y.max(1).sum(), np.quantile(S_, .99) / S_.mean(), S_.max() / S_.mean(), S_.std() / S_.mean(), np.bincount(act, minlength=k + 1)[:k + 1] / T, np.abs(np.diff(S_)).mean() / S_.mean(), (y / S_).max(0).mean(), d.max(1).std() / S_.mean()]); gid.append(g)
    return np.array(F), np.array(gid)


r0 = np.random.default_rng(0); FR, gid = groupstats(X, r0)
def lgbm(): return lgb.LGBMClassifier(n_estimators=100, min_child_samples=10, verbose=-1, n_jobs=1, random_state=0)
def gscore(Y, FR=FR, gid=gid):
    FY, _ = groupstats(np.maximum(Y, 0), r0); Q = np.r_[FR, FY]; y = np.r_[np.ones(len(FR)), np.zeros(len(FY))]; h = np.r_[gid, gid] % 2 == 0; s = np.zeros(len(y))
    for a in (h, ~h): s[a] = lgbm().fit(Q[~a], y[~a]).predict_proba(Q[a])[:, 1]
    return float(np.mean([roc_auc_score(y[a], s[a]) for a in (h, ~h)])), s, float(FY[:, 4].mean())
def show(*a): print(ds, seed, *a, f'{time.time() - t0:.0f}s', flush=True)
