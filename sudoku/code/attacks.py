"""Privacy attacks. The attacker always knows the published totals (bills and feeder load) and the mechanism; half of the neighbourhoods serve as the
attacker's labelled auxiliary data, the other half are the targets, and the roles are then swapped."""
import numpy as np, lightgbm as lgb, torch
from sklearn.metrics import roc_auc_score
from metrics import split


def day_labels(X, day):
    """private facts about one home on one day, from the true matrix. X [G,N,T] -> dict of [G,N,7] booleans"""
    G, N, T = X.shape; h = day // 24; d = X.reshape(G, N, 7, day); E = d.sum(-1); med = np.median(E, -1, keepdims=True)
    night = d[..., :5 * h].sum(-1); nm = np.median(night, -1, keepdims=True); base = d[..., h:5 * h].mean(-1).mean(-1)[..., None, None]
    morn = d[..., 5 * h:11 * h] > 2 * base; first = np.where(morn.any(-1), morn.argmax(-1), 6 * h)
    return {'away': E < .6 * med, 'night': night > 1.4 * nm, 'wake': first < 2 * h, 'peak': d[..., 17 * h:21 * h].max(-1) > 2.5 * d.mean((-1, -2))[..., None]}


def ctx_feats(R, C, day, B):
    """features available from the totals alone: the home's bills, its rank, the feeder's profile on that day and on the week"""
    G, N, K = R.shape; c = C.reshape(G, 7, day); lr = np.log(R + .01); rk = np.argsort(np.argsort(R.sum(-1), 1), 1) / N
    a = np.concatenate([lr, lr - lr.mean(1, keepdims=True), (R / R.sum(-1, keepdims=True)), rk[..., None]], -1); a = np.repeat(a[:, :, None], 7, 2)
    q = c.reshape(G, 7, 12, day // 12).sum(-1); b = np.concatenate([np.log(q) - np.log(q.mean(1, keepdims=True)), np.log(q / q.sum(-1, keepdims=True))], -1); b = np.repeat(b[:, None], N, 1)
    dw = np.broadcast_to(np.arange(7)[None, None, :, None], (G, N, 7, 1)); I = (R / R.sum(1, keepdims=True)) @ B * C[:, None]; return np.concatenate([a, b, dw, rel_feats(I, day)], -1)              # I: the table the totals imply under independence


def rel_feats(Y, day):
    G, N, T = Y.shape; d = np.maximum(Y, 0).reshape(G, N, 7, day); E = d.sum(-1); s = d.reshape(G, N, 7, 24, day // 24).sum(-1); m = s.mean(2, keepdims=True) + 1e-3
    return np.concatenate([np.log(s + .005), np.log((s + .005) / (m + .005)), (E / (np.median(E, -1, keepdims=True) + 1e-6))[..., None], d.max(-1, keepdims=True) / (d.mean((-1, -2), keepdims=True) + 1e-6)], -1)


def attr_attack(lab, F, seed=0):
    """AUC of a LightGBM attacker; F [G,N,7,p]"""
    G, N = F.shape[:2]; g = np.repeat(np.arange(G) % 2 == 0, N * 7); X = F.reshape(G * N * 7, -1); y = lab.reshape(-1); out = []
    for a in (g, ~g): out.append(roc_auc_score(y[a], lgb.LGBMClassifier(n_estimators=150, learning_rate=.05, num_leaves=15, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.5, verbose=-1, n_jobs=1, random_state=seed).fit(X[~a], y[~a]).predict_proba(X[a])[:, 1]))
    return float(np.mean(out))


def inter(Y, B):
    """interaction part (double-centred log load), row-normalised"""
    n = B.sum(1); L = np.log(np.maximum(Y, 0) + .01); L = L - ((L @ B.T) / n) @ B; L = L - L.mean(-2, keepdims=True); return L / (np.linalg.norm(L, axis=-1, keepdims=True) + 1e-9)


def link_attack(Y, R, Xs, B, day, seed=0):
    """re-identification: match every released row with the owner's real week recorded earlier. Y None = the attacker sees only the totals.
    returns top-1 accuracy within the neighbourhood"""
    G, N = R.shape[:2]; Rs = Xs @ B.T; lr, ls = np.log(R + .01), np.log(Rs + .01); d = lr[:, :, None] - ls[:, None]; f = [np.abs(d).mean(-1), np.abs(d.mean(-1)), np.abs(d - d.mean(-1, keepdims=True)).mean(-1)]
    f += [np.argsort(np.argsort(f[0], -1), -1), np.argsort(np.argsort(f[0], -2), -2)]
    if Y is not None:
        a, b = inter(Y, B), inter(Xs, B); c = a @ b.swapaxes(1, 2); sh = lambda Z: (lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9))(Z.reshape(G, N, 7, day).mean(2)); c2 = sh(a) @ sh(b).swapaxes(1, 2)
        q = lambda Z: np.log(np.quantile(np.maximum(Z, 0), .05, -1) + .005); q1, q2 = q(Y), q(Xs); f += [c, c2, np.abs(q1[:, :, None] - q2[:, None]), np.argsort(np.argsort(-c, -1), -1), np.argsort(np.argsort(-c2, -1), -1)]
    F = np.stack(f, -1); y = np.broadcast_to(np.eye(N), (G, N, N)); g = np.arange(G) % 2 == 0; hit = np.zeros((G, N))
    for a in (g, ~g):
        m = lgb.LGBMClassifier(n_estimators=150, learning_rate=.05, num_leaves=15, min_child_samples=40, verbose=-1, n_jobs=1, random_state=seed).fit(F[~a].reshape(-1, F.shape[-1]), y[~a].reshape(-1))
        s = m.predict_proba(F[a].reshape(-1, F.shape[-1]))[:, 1].reshape(-1, N, N); hit[a] = s.argmax(-1) == np.arange(N)
    return hit                                                                # [G,N] so that intervals can be computed over neighbourhoods


def dcr(Y, lib, ref, day, chunk=256):
    """distance to the closest training record in standardised log-profile space. Returns the share of released rows that lie closer to the training library
    than 95 % of never-seen real homes do (5 % = no memorisation)."""
    z = lambda Y: (lambda l: torch.tensor((l - l.mean(1, keepdims=True)) / (l.std(1, keepdims=True) + 1e-6), dtype=torch.float32))(np.log(np.maximum(Y.reshape(-1, Y.shape[-1]), 0) + .01))
    L = z(lib); n = lambda A: torch.cat([(a @ L.T).amax(1) for a in z(A).split(chunk)]).numpy() / Y.shape[-1]
    a, b = n(Y), n(ref); return float((a > np.quantile(b, .95)).mean()), a, b
