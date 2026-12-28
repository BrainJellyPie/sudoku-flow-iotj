"""Robustness studies. usage: ext3.py <study> <seed> <dataset>. Results in res/y_<study><TAG>_<ds>_<seed>.json
 pooled  classifier for eight homes that also uses the scores of the single homes
 other   tables generated for the totals of another neighbourhood, rows assigned by bills, then scaled to the right totals
 altcorr corrections of the matched weeks that change only a part of the homes at a time
 attack  attacker on the totals alone, trained with many neighbourhoods of training homes
 zipc    Spanish neighbourhoods made of homes with the same postal code, none of them used for training
 zipf    the same neighbourhoods for the constrained flow
 size2   classifier for eight homes at other feeder sizes (environment variable NN)
 cguide  guidance weight of the constrained flow (environment variable GW)
 oguide  guidance weight of Sudoku Flow (environment variable GW)
 nctrain training and evaluation of the variant with separate homes and known totals
 gmany   classifier for eight homes trained with ten random divisions of each neighbourhood
 gcoarse classifier for eight homes for the tables generated from rounded bills
 misc    coverage of the constrained flow, scaled copies in Spain, intervals of the membership attacks
"""
from stored import *
from sklearn.linear_model import LogisticRegression
from scipy.optimize import linear_sum_assignment
out = {}; RES = f"{OUT}/res/y_{st}{os.environ.get('TAG', '')}_{ds}_{seed}.json"; SM = f'{OUT}/samples'
def put(): json.dump(out, open(RES, 'w'))
def show(*a): print(ds, seed, *a, f'{time.time() - t0:.0f}s', flush=True)
def tabs(m):
    if m in ('hotdeck', 'joint'): return np.load(f'{SM}/season_{m}_{ds}_{seed}.npz')['P'] * D.unit
    if m == 'cflow': return np.load(f'{SM}/cflow_{ds}_{seed}.npz')['P'] * D.unit
    return z[m] * D.unit
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1 - 1e-4))


if st == 'pooled':
    rk = Rocket(T); fr, rr = feats(X, day), rk(X); hg = np.arange(n) % 24; k8 = N // 8; yG = np.r_[np.ones(n * k8), np.zeros(n * k8)]
    def fit(tr, te, F_, Q_, y):                                              # scores of single homes: boosted trees on load features, linear classifier on the raw profile
        a = lgbm().fit(F_[tr], y[tr]).predict_proba(F_[te])[:, 1]; mu, sd = Q_[tr].mean(0), Q_[tr].std(0) + 1e-6; return logit(a), RidgeClassifierCV(alphas=np.logspace(1, 6, 11)).fit((Q_[tr] - mu) / sd, y[tr]).decision_function((Q_[te] - mu) / sd)
    for m in os.environ.get('M', 'ours,joint,hotdeck,cflow,smartmeterfm+P,energydiff+P').split(','):
        Y = tabs(m); F_ = np.r_[fr, feats(Y, day)]; Q_ = np.r_[rr, rk(Y)]; y = np.r_[np.ones(n * N), np.zeros(n * N)]; nb = np.repeat(np.r_[np.arange(n), np.arange(n)], N); hh = hg[nb]; FG = np.r_[FR, groupstats(np.maximum(Y, 0), r0)[0]]; gg = np.r_[gid, gid]; S1 = {'pool': np.zeros(len(yG)), 'all': np.zeros(len(yG))}
        for par in (0, 1):
            te = np.where(hh % 2 == par)[0]; tr = np.where(hh % 2 != par)[0]; s = np.zeros((len(y), 2)); s[te] = np.stack(fit(tr, te, F_, Q_, y), 1)
            for f in range(3): i2 = tr[(hh[tr] // 2) % 3 == f]; i1 = tr[(hh[tr] // 2) % 3 != f]; s[i2] = np.stack(fit(i1, i2, F_, Q_, y), 1)
            e = s.reshape(-1, 8, 2).mean(1); gt = hg[gg] % 2 == par                # 8 consecutive homes form a group
            for nm, Z_ in (('pool', e), ('all', np.c_[e, FG])): mu, sd = Z_[~gt].mean(0), Z_[~gt].std(0) + 1e-9; S1[nm][gt] = LogisticRegression(C=.3, max_iter=2000).fit((Z_[~gt] - mu) / sd, yG[~gt]).decision_function((Z_[gt] - mu) / sd)
        out[m] = {k: float(np.mean([roc_auc_score(yG[hg[gg] % 2 == par], v[hg[gg] % 2 == par]) for par in (0, 1)])) for k, v in S1.items()}; show(m, out[m]); put()

if st == 'other':
    b = Bench(G); Y0 = z['ours'] * D.unit; Y = np.empty_like(X); nw = n // 24
    for g in range(n):
        w_, h_ = divmod(g, 24); Q = Y0[w_ * 24 + (h_ + 1) % 24]; c = ((np.log(b.R[g] + .01)[:, None] - np.log(Q @ B.T + .01)[None]) ** 2).sum(-1); i, j = linear_sum_assignment(c); Y[g] = Q[j]
    P_, _ = finish(lg(Y), D, W, np.random.default_rng(seed)); out = dict(raw=dict(b.realism(np.rint(Y / D.unit)), auc8=gscore(Y)[0], corr_step=gscore(Y)[2]), proj=dict(b.realism(P_), auc8=gscore(P_ * D.unit)[0], corr_step=gscore(P_ * D.unit)[2])); show({k: {a: round(v, 4) for a, v in out[k].items() if a in ('bill', 'feeder', 'c2st', 'rocket', 'auc8', 'corr_step')} for k in out}); put()

if st == 'altcorr':
    b = Bench(G); r = np.random.default_rng(60 + seed)
    def corr(Y, wgt, it=80):
        A = np.maximum(Y, D.floor * .5).copy(); nk = np.einsum('kt->k', B)
        for _ in range(it):
            A *= (b.R / np.maximum(A @ B.T, 1e-9)) @ B; lam = np.zeros((n, 1, T))
            for _ in range(6): E = A * np.exp(lam * wgt); f = E.sum(1, keepdims=True) - b.C[:, None]; g_ = (E * wgt).sum(1, keepdims=True); lam = np.clip(lam - f / np.maximum(g_, 1e-9), -3, 3)
            A *= np.exp(lam * wgt)
        return A
    for m in ('hotdeck', 'joint'):
        Y0 = np.load(f'{SM}/season_{m}_{ds}_{seed}.npz')['Y'] * D.unit
        for nm, wgt in (('quarter per interval', (r.random((n, N, T)) < .25).astype(float)), ('quarter per day', np.repeat((r.random((n, N, 7)) < .25).astype(float), day, 2)), ('weights per home', np.broadcast_to(r.exponential(1., (n, N, 1)), (n, N, T)))):
            Yc = corr(Y0, wgt); res = float((np.abs(Yc.sum(1) - b.C) / b.C).mean() * 100); P_, _ = finish(lg(Yc), D, W, r); Y = P_ * D.unit; g_ = gscore(Y); out[f'{m}|{nm}'] = dict(residual=res, c2st=c2st(b.fr, feats(Y, day), n, N), rocket=c2st(b.rr, b.rk(Y), n, N, 'ridge'), auc8=g_[0], corr_step=g_[2]); show(m, nm, out[f'{m}|{nm}']); put()

if st == 'attack':
    r = np.random.default_rng(77 + seed); M = int(os.environ.get('NB', '1200')); GG = [(r.choice(D.tr, N, replace=False), int(r.choice(D.wtr))) for _ in range(M)]; XA = np.stack([D.W[h, w] for h, w in GG]) * D.unit; FA_ = AT.ctx_feats(XA @ B.T, XA.sum(1), day, B); LA = AT.day_labels(XA, day); F0_ = AT.ctx_feats(X @ B.T, X.sum(1), day, B); L0_ = AT.day_labels(X, day); shr = X.sum(-1) / X.sum((1, 2))[:, None]; big = np.repeat((shr >= np.quantile(shr, .9))[..., None], 7, 2); show('built', FA_.shape)
    for k in LA:
        p = lgb.LGBMClassifier(n_estimators=400, learning_rate=.05, num_leaves=31, min_child_samples=100, subsample=.8, subsample_freq=1, colsample_bytree=.4, verbose=-1, n_jobs=1, random_state=0).fit(FA_.reshape(-1, FA_.shape[-1]), LA[k].reshape(-1)).predict_proba(F0_.reshape(-1, F0_.shape[-1]))[:, 1].reshape(L0_[k].shape)
        out[k] = dict(auc=float(roc_auc_score(L0_[k].ravel(), p.ravel())), top=float(roc_auc_score(L0_[k][big], p[big])), small=float(roc_auc_score(L0_[k][~big], p[~big]))); show(k, out[k]); put()

if st in ('zipc', 'zipf'):
    import pandas as pd; from realweeks import realweeks
    za = np.load(f'{ROOT}/data/goi_all.npz'); mt = pd.read_csv(f'{ROOT}/data/goi_meta.csv', dtype=str).set_index('user'); mt = mt[~mt.index.duplicated()].reindex(za['ids']); ok = mt.cnae.astype(str).str.startswith('98').values & mt.self_consumption_type.isna().values; WA = za['W'][ok]; mm = mt[ok]; p = np.random.default_rng(0).permutation(len(mm)); free = np.r_[p[:768], p[5024:]]
    zc = mm.zip_code.values[free]; r = np.random.default_rng(11); GZ = []
    for c, k in pd.Series(zc).value_counts().items():
        if k < 32: break
        q = r.permutation(free[zc == c]); GZ += [(c, q[i * 32:i * 32 + 32]) for i in range(k // 32)]
    GZ = GZ[:len(GZ) // 2 * 2]; n = 2 * len(GZ); G = [(q, w) for w in (41, 44) for _, q in GZ]; W = np.stack([WA[q, w] for q, w in G]).astype(np.int64); X = W * D.unit; print('neighbourhoods', n, 'postal codes', len({c for c, _ in GZ})); fr, rk = feats(X, day), Rocket(T); rr = rk(X); FR, gid = groupstats(X, r0); R, C = X @ B.T, X.sum(1); tR, tC = torch.tensor(R), torch.tensor(C); out['n'] = n; out['codes'] = len({c for c, _ in GZ}); out['corr_real'] = float(FR[:, 4].mean()); out['corr_level_real'] = float(FR[:, 0].mean())
    def ev(m, Yf, raw=None):
        P_, _ = finish(lg(Yf), D, W, np.random.default_rng(seed)); Y = P_ * D.unit; g_ = gscore(Y, FR, gid); out[m] = dict(c2st=c2st(fr, feats(Y, day), n, N), rocket=c2st(rr, rk(Y), n, N, 'ridge'), auc8=g_[0], corr_step=g_[2])
        if raw is not None: out[m]['raw8'] = gscore(raw, FR, gid)[0]
        show(m, out[m]); put(); return P_
    if st == 'zipc':
        YM, YJ = realweeks(D, R, C, seed); ev('hotdeck', YM, YM); ev('joint', YJ, YJ)
        net = load(D, f'{ds}_ours_{seed}', **SZ); P_ = ev('ours', torch.exp(run_net(net, D, tR, tC, seed) + log_indep(tR, tC, D.B.double())).numpy()); np.savez_compressed(f'{SM}/zip_{ds}_{seed}.npz', Y=P_, X=W)
    else:
        F0 = load(D, f'{ds}_free_{seed}', **SZ, **ARM['free']); ev('cflow', torch.exp(run_net(F0, D, tR, tC, seed, hook=lambda a, c: BL.guidance_hook(D, a, c, both=True))).numpy())

if st == 'size2':
    NN = int(os.environ['NN']); net = load(D, f'{ds}_ours_{seed}', **SZ); G2 = groups(D, NN); W2 = real(D, G2); X2_ = W2 * D.unit; R2, C2 = torch.tensor(X2_ @ B.T), torch.tensor(X2_.sum(1)); Z = finish(run_net(net, D, R2, C2, seed, bs=max(1, 64 // NN)) + log_indep(R2, C2, D.B.double()), D, W2, np.random.default_rng(seed))[0]; Y = Z * D.unit
    n, N = len(G2), NN; X = X2_; FR, gid = groupstats(X, r0); rk = Rocket(T); a, s, c = gscore(Y, FR, gid); out = dict(N=NN, n=n, auc8=a, corr=c, c2st=c2st(feats(X, day), feats(Y, day), n, NN), rocket=c2st((q := rk(X)), rk(Y), n, NN, 'ridge')); show(out); put()

if st == 'cguide':
    b = Bench(G); F0 = load(D, f'{ds}_free_{seed}', **SZ, **ARM['free']); tR, tC = torch.tensor(b.R), torch.tensor(b.C); w_ = float(os.environ['GW']); Y = torch.exp(run_net(F0, D, tR, tC, seed, w=w_, hook=lambda r, c: BL.guidance_hook(D, r, c, both=True))).numpy(); P_, _ = finish(lg(Y), D, W, np.random.default_rng(seed)); out = dict(w=w_, proj=dict(b.realism(P_), auc8=gscore(P_ * D.unit)[0])); show(out); put()

if st == 'misc':
    b = Bench(G); a = b.fr; mu, sd = a.mean(0), a.std(0) + 1e-6; za = (a - mu) / sd; from sklearn.neighbors import NearestNeighbors as NNb; rad = NNb(n_neighbors=6).fit(za).kneighbors(za)[0][:, -1]
    zf = (feats(tabs('cflow'), day) - mu) / sd; dst = np.sqrt(np.maximum((za ** 2).sum(1)[:, None] + (zf ** 2).sum(1)[None] - 2 * za @ zf.T, 0)); out['coverage_cflow'] = float((dst <= rad[:, None]).any(1).mean())
    q = np.load(f'{SM}/mia2_{ds}_0.npz'); L1, L0 = q['L1'].mean(-1), q['L0'].mean(-1); r = np.random.default_rng(0); m = L1.shape[1]; out['mia'] = {}
    for nm, s in (('loss', -L1), ('ratio', np.log(L0 / L1))):
        t = []
        for _ in range(1000): i, j = r.integers(0, m, m), r.integers(0, m, m); t.append((s[0][i] > np.quantile(s[1][j], .99)).mean())
        out['mia'][nm] = dict(tpr1=float((s[0] > np.quantile(s[1], .99)).mean()), ci=np.quantile(t, [.025, .975]).tolist())
    if ds == 'goi':                                                          # test homes with a scaled copy among the training homes
        f = lambda Y: (lambda l: torch.tensor((l - l.mean(1, keepdims=True)) / (l.std(1, keepdims=True) + 1e-6), dtype=torch.float32))(np.log(np.maximum(Y * D.unit, 0) + .01)); te = D.te; Q = f(D.W[te, 41]); v = torch.cat([Q @ f(D.W[h, 41]).T / T for h in np.array_split(D.tr, 20)], 1).max(1).values.numpy(); cp = np.where(v > .97)[0]; out['copies'] = [int(c) for c in cp]; keep = np.ones((n, N), bool); hi = np.array([[int(h) for h in g[0]] for g in G]); keep[np.isin(hi, te[cp])] = False; Yo = tabs('ours'); fo = feats(Yo, day); rk = b.rk; ro = rk(Yo); kk = keep.ravel(); gg = split(n, N)[kk]
        def au(fa, fb, lg_):
            Xq = np.r_[fa[kk], fb[kk]]; y = np.r_[np.ones(kk.sum()), np.zeros(kk.sum())]; g2 = np.r_[gg, gg]; o = []
            for a_ in (g2, ~g2):
                if lg_: o.append(roc_auc_score(y[a_], lgbm().fit(Xq[~a_], y[~a_]).predict_proba(Xq[a_])[:, 1]))
                else: mu, sd = Xq[~a_].mean(0), Xq[~a_].std(0) + 1e-6; o.append(roc_auc_score(y[a_], RidgeClassifierCV(alphas=np.logspace(1, 6, 11)).fit((Xq[~a_] - mu) / sd, y[~a_]).decision_function((Xq[a_] - mu) / sd)))
            return float(np.mean(o))
        out['without_copies'] = [au(b.fr, fo, True), au(b.rr, ro, False)]; out['with_copies'] = [c2st(b.fr, fo, n, N), c2st(b.rr, ro, n, N, 'ridge')]
    show(out); put()

if st == 'nctrain':
    torch.manual_seed(seed); net = Net(D, **SZ, **ARM['nocross']); train(D, net, STEPS, seed, f'{ds}_nocross_{seed}')
if st in ('nctrain', 'nceval'):                                               # every home generated separately, totals known to the model
    b = Bench(G); net = load(D, f'{ds}_nocross_{seed}', **SZ, **ARM['nocross']); tR, tC = torch.tensor(b.R), torch.tensor(b.C); Y = torch.exp(run_net(net, D, tR, tC, seed) + log_indep(tR, tC, D.B.double())).numpy(); P_, _ = finish(lg(Y), D, W, np.random.default_rng(seed)); np.savez_compressed(f'{SM}/nocross_{ds}_{seed}.npz', P=P_); g_ = gscore(P_ * D.unit); out = dict(proj=dict(b.realism(P_), auc8=g_[0], corr_step=g_[2])); show(out); put()

if st == 'oguide':
    b = Bench(G); net = load(D, f'{ds}_ours_{seed}', **SZ); tR, tC = torch.tensor(b.R), torch.tensor(b.C); w_ = float(os.environ['GW']); Y = torch.exp(run_net(net, D, tR, tC, seed, w=w_) + log_indep(tR, tC, D.B.double())).numpy(); P_, _ = finish(lg(Y), D, W, np.random.default_rng(seed)); out = dict(w=w_, proj=dict(b.realism(P_), auc8=gscore(P_ * D.unit)[0])); show(out); put()

if st == 'gmany':                                                            # classifier for eight homes trained on many random groups of each neighbourhood
    K_ = int(os.environ.get('KG', '10')); PM_ = [np.random.default_rng(900 + k).permutation(N) for k in range(K_)]; FA_, GA_ = zip(*[groupstats(X[:, p], r0) for p in PM_]); FA_ = np.concatenate(FA_); GA_ = np.concatenate(GA_); hh = GA_ % 24
    for m in os.environ.get('M', 'ours,joint,hotdeck,cflow,smartmeterfm+P,energydiff+P').split(','):
        Y = np.maximum(tabs(m), 0); FB_ = np.concatenate([groupstats(Y[:, p], r0)[0] for p in PM_]); XX = np.r_[FA_, FB_]; y = np.r_[np.ones(len(FA_)), np.zeros(len(FA_))]; h2 = np.r_[hh, hh]; o = []
        for par in (0, 1): tr = h2 % 2 == par; o.append(roc_auc_score(y[~tr], lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=15, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.7, verbose=-1, n_jobs=1, random_state=0).fit(XX[tr], y[tr]).predict_proba(XX[~tr])[:, 1]))
        out[m] = float(np.mean(o)); show(m, out[m]); put()

if st == 'gcoarse':
    for q in ('1', '5', '10'): out[q] = gscore(np.load(f'{SM}/coarse_{q}_lcl_0.npz')['Y'] * D.unit)[0]; show(q, out[q]); put()
