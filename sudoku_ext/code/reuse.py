"""Analyses of the stored tables, without sampling from the networks. usage: reuse.py <study> <seed> <dataset>
 table   relations between homes after the scaling: correlations, peaks of groups, classifier for eight homes
 before  the same classifier before the scaling to the totals
 boot    classifier scores of every home-week, for intervals over groups of homes
 matched generated weeks assigned to the homes with the closest bills before the scaling to the totals
 abl     classifier for eight homes for the variants without guidance and before the rounding
"""
from stored import *
out = {}
def save(): json.dump(out, open(f'{OUT}/res/{st}_{ds}_{seed}.json', 'w'))


if st == 'table':
    r = np.random.default_rng(0); FR, gid = groupstats(X, r); y = np.r_[np.ones(len(FR)), np.zeros(len(FR))]; half = np.r_[gid, gid] % 2 == 0; sub = {k: [np.random.default_rng(k).permutation(N)[:k] for _ in range(1)][0] for k in (5, 10, 15)}
    PR = {k: np.stack([X[:, np.random.default_rng(100 * k + j).permutation(N)[:k]].sum(1).max(-1) for j in range(20)], 1) for k in (5, 10, 15)}; out['real'] = dict(corr=float(FR[:, 0].mean()), corr_step=float(FR[:, 4].mean()), coin=float(FR[:, 8].mean()))
    for m in ALL:
        Y = tab_(m); FY, _ = groupstats(Y, r); Q = np.r_[FR, FY]; s = []
        for a in (half, ~half): s.append(roc_auc_score(y[a], lgb.LGBMClassifier(n_estimators=100, min_child_samples=10, verbose=-1, n_jobs=1, random_state=0).fit(Q[~a], y[~a]).predict_proba(Q[a])[:, 1]))
        pk = {}
        for k in PR: v = np.stack([Y[:, np.random.default_rng(100 * k + j).permutation(N)[:k]].sum(1).max(-1) for j in range(20)], 1); pk[k] = dict(bias=float((v.mean() / PR[k].mean() - 1) * 100), mae=float((np.abs(v - PR[k]) / PR[k]).mean() * 100), dist=float(np.abs(np.quantile(v, np.linspace(.02, .98, 97)) - np.quantile(PR[k], np.linspace(.02, .98, 97))).mean() / PR[k].mean() * 100))
        out[m] = dict(auc8=float(np.mean(s)), corr=float(FY[:, 0].mean()), corr_step=float(FY[:, 4].mean()), coin=float(FY[:, 8].mean()), peak=pk); print(ds, seed, m, {k: round(v, 3) if not isinstance(v, dict) else {a: {c: round(d_, 1) for c, d_ in b.items()} for a, b in v.items()} for k, v in out[m].items()}, flush=True)
    save()

if st == 'before':                                                           # the same group statistics before the scaling to the totals
    r = np.random.default_rng(0); FR, gid = groupstats(X, r); y = np.r_[np.ones(len(FR)), np.zeros(len(FR))]; half = np.r_[gid, gid] % 2 == 0
    for m in ('hotdeck', 'gmm', 'timevae', 'faraday', 'wgan', 'energydiff', 'smartmeterfm', 'pcfm', 'laplace', 'zerosum', 'micro') + (('condflow',) if ds == 'lcl' else ()):
        Y = np.maximum(z[m] * D.unit, 0); FY, _ = groupstats(Y, r); Q = np.r_[FR, FY]; s = [roc_auc_score(y[a], lgb.LGBMClassifier(n_estimators=100, min_child_samples=10, verbose=-1, n_jobs=1, random_state=0).fit(Q[~a], y[~a]).predict_proba(Q[a])[:, 1]) for a in (half, ~half)]
        out[m] = dict(auc8=float(np.mean(s)), corr=float(FY[:, 0].mean()), corr_step=float(FY[:, 4].mean())); print(ds, seed, m, out[m], flush=True)
    save()

if st == 'boot':
    rk = Rocket(T); fr, rr = feats(X, day), rk(X); S = {}; g = split(n, N); y = np.r_[np.ones(n * N), np.zeros(n * N)]; g2 = np.r_[g, g]
    for m in ('ours', 'hotdeck+P', 'energydiff+P', 'smartmeterfm+P', 'pcfm+P', 'hotdeck'):
        Y = tab_(m); FY, RY = feats(Y, day), rk(Y)
        for nm, a0, a1 in (('c2st', fr, FY), ('rocket', rr, RY)):
            Q = np.r_[a0, a1]; sc = np.zeros(len(y))
            for a in (g2, ~g2):
                if nm == 'c2st': sc[a] = lgb.LGBMClassifier(n_estimators=100, min_child_samples=10, verbose=-1, n_jobs=1, random_state=0).fit(Q[~a], y[~a]).predict_proba(Q[a])[:, 1]
                else: mu, sd = Q[~a].mean(0), Q[~a].std(0) + 1e-6; sc[a] = RidgeClassifierCV(alphas=np.logspace(1, 6, 11)).fit((Q[~a] - mu) / sd, y[~a]).decision_function((Q[a] - mu) / sd)
            S[f'{m}|{nm}'] = sc.astype(np.float32); print(ds, seed, m, nm, round(float(np.mean([roc_auc_score(y[a], sc[a]) for a in (g2, ~g2)])), 4), flush=True)
    np.savez_compressed(f'{OUT}/samples/scores_{ds}_{seed}.npz', **S)

if st == 'matched':
    b = Bench(G); q = np.log(b.R + .01)
    for m in ('gmm', 'timevae', 'faraday', 'wgan', 'energydiff'):
        P = np.maximum(z[m] * D.unit, 0).reshape(-1, T); lr = np.log(P @ B.T + .01); Y = np.empty_like(X)
        for g in range(n):
            d = ((q[g][:, None] - lr[None]) ** 2).sum(-1); used = set()
            for i in np.random.default_rng(g).permutation(N): j = next(j for j in np.argsort(d[i]) if j not in used); used.add(j); Y[g, i] = P[j]
        Yp, _ = finish(lg(Y), D, W, np.random.default_rng(seed)); out[m] = dict(raw=b.realism(np.rint(Y / D.unit)), proj=b.realism(Yp)); print(ds, seed, m, {k: {a: round(c, 3) for a, c in v.items()} for k, v in out[m].items()}, flush=True); save()

if st == 'abl':                                                              # group classifier for the variants without guidance and before the rounding
    r = np.random.default_rng(0); FR, gid = groupstats(X, r); y = np.r_[np.ones(len(FR)), np.zeros(len(FR))]; half = np.r_[gid, gid] % 2 == 0
    for m in ('ours', 'ours_w0', 'ours_float'):
        FY, _ = groupstats(z[m] * D.unit, r); Q = np.r_[FR, FY]; s = [roc_auc_score(y[a], lgb.LGBMClassifier(n_estimators=100, min_child_samples=10, verbose=-1, n_jobs=1, random_state=0).fit(Q[~a], y[~a]).predict_proba(Q[a])[:, 1]) for a in (half, ~half)]; out[m] = dict(auc8=float(np.mean(s))); print(ds, seed, m, out[m], flush=True)
    save()
