"""Further methods and attacks. usage: ext2.py <study> <seed> <dataset>. Results in res/x_<study>_<ds>_<seed>.json
 cflow   constrained flow: scaling of the predicted endpoint to all totals in each step
 cextra  peaks of groups and scores of single homes for the constrained flow
 season  matched and jointly matched weeks from the most similar training weeks
 seasonx peaks, scores of single homes and gap to the training weeks for the matched and jointly matched weeks
 month   bills for four weeks, divided among the weeks in proportion to the feeder load
 gboot   scores of the classifier for groups, for intervals over homes
 multi   attacker with three fictional tables of the same totals
 mixnoise noise added to the interaction, totals kept
 mia2    membership attacks with the loss and with the early copy, all available homes
 div     density and coverage
 ctx     classifier for single homes that also receives the totals
"""
from stored import *
out = {}; RES = f"{OUT}/res/x_{st}{os.environ.get('TAG', '')}_{ds}_{seed}.json"
def put(): json.dump(out, open(RES, 'w'))
def show(*a): print(ds, seed, *a, f'{time.time() - t0:.0f}s', flush=True)


if st == 'cflow':
    b = Bench(G); F0 = load(D, f'{ds}_free_{seed}', **SZ, **ARM['free']); tR, tC = torch.tensor(b.R), torch.tensor(b.C)
    Y = torch.exp(run_net(F0, D, tR, tC, seed, hook=lambda r, c: BL.guidance_hook(D, r, c, both=True))).numpy(); show('sampled'); Yi = np.rint(Y / D.unit); P, _ = finish(lg(Y), D, W, np.random.default_rng(seed)); np.savez_compressed(f'{OUT}/samples/cflow_{ds}_{seed}.npz', Y=Yi.astype(np.int32), P=P.astype(np.int32))
    out.update(raw=b.realism(Yi), proj=b.realism(P), **b.privacy(P)); g1, g2 = gscore(Y), gscore(P * D.unit); out['raw'].update(auc8=g1[0], corr_step=g1[2]); out['proj'].update(auc8=g2[0], corr_step=g2[2]); show({k: {a: round(v, 4) for a, v in out[k].items()} for k in ('raw', 'proj')}, out['attr'], out['link']); put()

if st == 'cextra':                                                            # peaks of groups and scores of single homes for the constrained flow
    YC = np.load(f'{OUT}/samples/cflow_{ds}_{seed}.npz')['P'] * D.unit; out['peak'] = {}
    for k in (5, 10, 15):
        sel = [np.random.default_rng(100 * k + j).permutation(N)[:k] for j in range(20)]; a_, b_ = [np.stack([Q_[:, q].sum(1).max(-1) for q in sel], 1) for Q_ in (X, YC)]; out['peak'][str(k)] = dict(bias=float((b_.mean() / a_.mean() - 1) * 100))
    rk = Rocket(T); fr, rr = feats(X, day), rk(X); g_ = split(n, N); g2 = np.r_[g_, g_]; y = np.r_[np.ones(n * N), np.zeros(n * N)]; SS = {}
    for nm, a0, a1 in (('c2st', fr, feats(YC, day)), ('rocket', rr, rk(YC))):
        Q = np.r_[a0, a1]; sc = np.zeros(len(y))
        for a in (g2, ~g2):
            if nm == 'c2st': sc[a] = lgbm().fit(Q[~a], y[~a]).predict_proba(Q[a])[:, 1]
            else: mu, sd = Q[~a].mean(0), Q[~a].std(0) + 1e-6; sc[a] = RidgeClassifierCV(alphas=np.logspace(1, 6, 11)).fit((Q[~a] - mu) / sd, y[~a]).decision_function((Q[a] - mu) / sd)
        SS[f'cflow|{nm}'] = sc.astype(np.float32)
    np.savez_compressed(f'{OUT}/samples/cflowscores_{ds}_{seed}.npz', **SS); show(out); put()

if st == 'season':
    b = Bench(G); M = np.stack([D.W[D.tr][:, w].mean(0) for w in D.wtr]) * D.unit; r = np.random.default_rng(700 + seed); YM, YJ = np.empty_like(X), np.empty_like(X); K = 1000; q = np.log(b.R + .01); cache = {}
    for g in range(n):
        wk = tuple(sorted(np.asarray(D.wtr)[np.argsort(((b.C[g] / N - M) ** 2).sum(1))[:8]].tolist()))
        if wk not in cache:
            if len(cache) > 3: cache.clear()
            L = D.W[D.tr][:, list(wk)].reshape(-1, T); L = L[r.permutation(len(L))[:30000]] * D.unit; cache[wk] = (L, np.log(L @ B.T + .01))
        L, lr_ = cache[wk]; d = ((q[g][:, None] - lr_[None]) ** 2).sum(-1); I = np.argpartition(d, K, 1)[:, :K]; dd = np.take_along_axis(d, I, 1); I10 = np.take_along_axis(I, np.argsort(dd, 1)[:, :10], 1); YM[g] = L[I10[np.arange(N), r.integers(10, size=N)]]
        P = L[I]; P = P * np.einsum('nk,kt->nt', b.R[g], B)[:, None] / np.einsum('nqk,kt->nqt', np.maximum(P @ B.T, 1e-9), B); P = P.astype(np.float32); Cg = b.C[g].astype(np.float32); win = None
        for rs in range(3):
            c = r.integers(K, size=N); S_ = P[np.arange(N), c].sum(0); best = float(((S_ - Cg) ** 2).sum())
            for sw in range(30):
                ch = False
                for i in r.permutation(N):
                    A = S_ - P[i, c[i]]; v = ((P[i] + (A - Cg)) ** 2).sum(1); j = int(v.argmin())
                    if v[j] < best * (1 - 1e-6): S_ = A + P[i, j]; c[i] = j; best = float(v[j]); ch = True
                if not ch: break
            if win is None or best < win[0]: win = (best, c.copy())
        YJ[g] = P[np.arange(N), win[1]]
        if g % 12 == 0: show(g, wk)
    for m, Y in (('hotdeck', YM), ('joint', YJ)):
        P_, _ = finish(lg(Y), D, W, np.random.default_rng(seed)); g1, g2 = gscore(Y), gscore(P_ * D.unit); out[m] = dict(raw=dict(b.realism(np.rint(Y / D.unit)), auc8=g1[0], corr_step=g1[2]), proj=dict(b.realism(P_), auc8=g2[0], corr_step=g2[2]), **b.privacy(P_)); show(m, {k: {a: round(v, 4) for a, v in out[m][k].items() if a in ('bill', 'feeder', 'c2st', 'rocket', 'auc8', 'corr_step')} for k in ('raw', 'proj')}); np.savez_compressed(f'{OUT}/samples/season_{m}_{ds}_{seed}.npz', Y=np.rint(Y / D.unit).astype(np.int32), P=P_.astype(np.int32)); put()

if st == 'seasonx':                                                           # further tests of the real weeks from similar training weeks: peaks, scores of single homes, gap to the training weeks
    SN = {m: np.load(f'{OUT}/samples/season_{m}_{ds}_{seed}.npz') for m in ('hotdeck', 'joint')}
    rk = Rocket(T); fr, rr = feats(X, day), rk(X); g_ = split(n, N); g2 = np.r_[g_, g_]; y = np.r_[np.ones(n * N), np.zeros(n * N)]; SS = {}
    for m in SN:
        YC = SN[m]['P'] * D.unit; o = out[m] = dict(peak={})
        for k in (5, 10, 15):
            sel = [np.random.default_rng(100 * k + j).permutation(N)[:k] for j in range(20)]; a_, b_ = [np.stack([Q_[:, q].sum(1).max(-1) for q in sel], 1) for Q_ in (X, YC)]; o['peak'][str(k)] = dict(bias=float((b_.mean() / a_.mean() - 1) * 100))
        for nm, a0, a1 in (('c2st', fr, feats(YC, day)), ('rocket', rr, rk(YC))):
            Q = np.r_[a0, a1]; sc = np.zeros(len(y))
            for a in (g2, ~g2):
                if nm == 'c2st': sc[a] = lgbm().fit(Q[~a], y[~a]).predict_proba(Q[a])[:, 1]
                else: mu, sd = Q[~a].mean(0), Q[~a].std(0) + 1e-6; sc[a] = RidgeClassifierCV(alphas=np.logspace(1, 6, 11)).fit((Q[~a] - mu) / sd, y[~a]).decision_function((Q[a] - mu) / sd)
            SS[f'{m}|{nm}'] = sc.astype(np.float32)
        a1_, s1_, _ = gscore(YC); SS[f'{m}|g'] = s1_.astype(np.float32); show(m, o)
    zs = lambda Y: (lambda l: torch.tensor((l - l.mean(1, keepdims=True)) / (l.std(1, keepdims=True) + 1e-6)))(np.log(np.maximum(Y.reshape(-1, T) * D.unit, 0) + .01).astype(np.float32)); QQ = {'real': zs(z['real']), **{m: zs(SN[m]['P']) for m in SN}}; best = {m: torch.full((len(q),), -9.) for m, q in QQ.items()}
    for h in np.array_split(D.tr, 40):
        Lb = zs(D.W[h][:, D.wtr]).T
        for m, q in QQ.items(): best[m] = torch.maximum(best[m], (q @ Lb).amax(1) / T)
    ref = np.quantile(best['real'].numpy(), .95); out['share'] = {m: float((b_.numpy() > ref).mean()) for m, b_ in best.items()}; np.savez_compressed(f'{OUT}/samples/seasonscores_{ds}_{seed}.npz', **SS, **{f'gap|{m}': 1 - b_.numpy() for m, b_ in best.items()}); show(out['share']); put()

if st == 'month':                                                             # test weeks 43 and 45, periods of four weeks that begin with them
    G2 = groups(D, 32, (42, 44)); b = Bench(G2); Ci = b.W.sum(1); tot = np.stack([Ci[:, D.bl == k].sum(1) for k in range(D.K)], -1)
    W4 = np.stack([D.W[g[0], g[1]:g[1] + 4] for g in G2]).astype(np.int64)     # n N 4 T
    R4 = np.stack([W4[..., D.bl == k].sum((-1, -2)) for k in range(D.K)], -1); F_ = R4 / R4.sum(1, keepdims=True) * tot[:, None]; Ri = np.maximum(np.floor(F_), 1).astype(np.int64)
    for g in range(b.n):
        for k in range(D.K): m_ = int(tot[g, k] - Ri[g, :, k].sum()); Ri[g, np.argsort(-(F_[g, :, k] - Ri[g, :, k]))[:max(m_, 0)], k] += 1; assert Ri[g, :, k].sum() == tot[g, k]
    Rq = Ri * D.unit; cf = AT.ctx_feats(Rq, b.C, day, B); ref = AT.ctx_feats(b.R, b.C, day, B); e = dict(err=float((np.abs(Rq - b.R) / b.R).mean() * 100), attr_week={k: AT.attr_attack(v, ref) for k, v in b.lab.items()}, link_week=float(AT.link_attack(None, b.R, b.Xs, B, day).mean()), attr_totals={k: AT.attr_attack(v, cf) for k, v in b.lab.items()}, link_totals=float(AT.link_attack(None, Rq, b.Xs, B, day).mean())); show(e)
    net = load(D, f'{ds}_ours_{seed}', **SZ); tR, tC = torch.tensor(Rq), torch.tensor(b.C); Z = finish2(run_net(net, D, tR, tC, seed) + log_indep(tR, tC, D.B.double()), Ri, Ci, np.random.default_rng(seed)); Y = Z * D.unit; np.savez_compressed(f'{OUT}/samples/month_{ds}_{seed}.npz', Y=Z)
    e.update(c2st=c2st(b.fr, feats(Y, day), b.n, b.N), rocket=c2st(b.rr, b.rk(Y), b.n, b.N, 'ridge'), attr={k: AT.attr_attack(v, np.concatenate([cf, AT.rel_feats(Y, day)], -1)) for k, v in b.lab.items()}, link=float(AT.link_attack(Y, Rq, b.Xs, B, day).mean()))
    n = b.n; FR2, gid2 = groupstats(b.X, r0); e['auc8'] = gscore(Y, FR2, gid2)[0]; zo = z['ours'][[i for i, g in enumerate(G) if g[1] in (42, 44)]] * D.unit; e['ref'] = dict(c2st=c2st(b.fr, feats(zo, day), b.n, b.N), rocket=c2st(b.rr, b.rk(zo), b.n, b.N, 'ridge'), auc8=gscore(zo, FR2, gid2)[0]); out = e; show({k: v for k, v in e.items() if k in ('c2st', 'rocket', 'auc8', 'link', 'attr', 'ref')}); put()

if st == 'gboot':                                                             # intervals over the 24 groups of homes (the same homes return in every test week)
    SC = {}; cf_ = f'{OUT}/samples/cflow_{ds}_{seed}.npz'
    for m in [m for m in ALL if m not in ('pcfm+P', 'hotdeck+P')] + (['cflow'] if os.path.exists(cf_) else []):
        Y = np.load(cf_)['P'] * D.unit if m == 'cflow' else tab_(m); a, s, _ = gscore(Y); SC[m] = s.astype(np.float32); out[m] = a
    np.savez_compressed(f'{OUT}/samples/gscores_{ds}_{seed}.npz', gid=gid, **SC); show(out); put()

if st == 'multi':
    b = Bench(G); Ys = [np.load(f'{ROOT}/samples/{ds}_{s}.npz')['ours'] * D.unit for s in range(3)]; ex = np.concatenate([AT.rel_feats(np.exp(np.mean([np.log(y + .005) for y in Ys], 0)), day), AT.rel_feats(np.mean(Ys, 0), day), np.stack([np.mean([AT.day_labels(y, day)[k] for y in Ys], 0) for k in b.lab], -1)] + [AT.rel_feats(y, day) for y in Ys], -1)
    out = dict(totals={k: AT.attr_attack(v, b.cf) for k, v in b.lab.items()}, one={k: AT.attr_attack(v, np.concatenate([b.cf, AT.rel_feats(Ys[0], day)], -1)) for k, v in b.lab.items()}, three={k: AT.attr_attack(v, np.concatenate([b.cf, ex], -1)) for k, v in b.lab.items()}, link_totals=float(AT.link_attack(None, b.R, b.Xs, B, day).mean()), link_three=float(AT.link_attack(np.exp(np.mean([np.log(y + .01) for y in Ys], 0)), b.R, b.Xs, B, day).mean())); show(out); put()

if st == 'mixnoise':
    b = Bench(G); r = np.random.default_rng(850 + seed)
    for lv in (.05, .15, .5, 1., 2., 4.):
        P_, _ = finish(lg(X) + torch.tensor(r.normal(0, lv * D.sd, X.shape)), D, W, r); Y = P_ * D.unit; out[f'{lv:g}'] = dict(c2st=c2st(b.fr, feats(Y, day), n, N), rocket=c2st(b.rr, b.rk(Y), n, N, 'ridge'), auc8=gscore(Y)[0], **b.privacy(P_)); show(lv, out[f'{lv:g}']); put()

if st == 'mia2':
    net = load(D, f'{ds}_ours_{seed}', **SZ); early = net.weak[0]; r = np.random.default_rng(seed); non = r.permutation(np.r_[D.te, D.va]); m = len(non) // 16 * 16; non = non[:m]; mem = r.choice(D.tr, m, replace=False); wk = r.choice(D.wtr, int(os.environ.get('NW', '8')), replace=False); L1, L0 = np.zeros((2, m, len(wk))), np.zeros((2, m, len(wk))); torch.manual_seed(seed)
    with torch.no_grad():
        for iw, w in enumerate(wk):
            pm, pn = r.permutation(m), r.permutation(m)
            for j in range(0, m, 32):
                h = np.stack([np.r_[mem[pm[j + 16 * q_:j + 16 * q_ + 16]], non[pn[j + 16 * q_:j + 16 * q_ + 16]]] for q_ in range(2)]); x_ = torch.tensor(np.maximum((D.W[h, w] + r.uniform(-.5, .5, (2, 32, D.T))) * D.unit, D.floor), dtype=torch.float32); R_, C_ = margins(x_, D.B); x1 = to_state(net, D, x_); cx = net.context(R_, C_)
                for t in (.6, .9):
                    e = center(torch.randn_like(x1), D.B); xt = (1 - t) * e + t * x1; tt = torch.full((2,), t)
                    for nt, LL in ((net, L1), (early, L0)):
                        l = ((nt(xt, tt, cx) - (x1 - e)) ** 2).mean(-1).numpy()
                        for q_ in range(2): LL[0, pm[j + 16 * q_:j + 16 * q_ + 16], iw] += l[q_, :16]; LL[1, pn[j + 16 * q_:j + 16 * q_ + 16], iw] += l[q_, 16:]
            show('week', iw)
    y = np.r_[np.ones(m), np.zeros(m)]; f1 = lambda s: dict(auc=float(roc_auc_score(y, s)), tpr1=float((s[:m] > np.quantile(s[m:], .99)).mean()), tpr01=float((s[:m] > np.quantile(s[m:], .999)).mean()), ci=np.quantile([roc_auc_score(y, np.r_[r.choice(s[:m], m), r.choice(s[m:], m)]) for _ in range(300)], [.025, .975]).tolist())
    a1, a0 = L1.mean(-1), L0.mean(-1); out = dict(homes=m, loss=f1(-np.r_[a1[0], a1[1]]), gain=f1(np.r_[a0[0] - a1[0], a0[1] - a1[1]]), ratio=f1(np.r_[np.log(a0[0] / a1[0]), np.log(a0[1] / a1[1])])); show(out); put(); np.savez_compressed(f'{OUT}/samples/mia2_{ds}_{seed}.npz', L1=L1, L0=L0)

if st == 'div':
    b = Bench(G); from sklearn.neighbors import NearestNeighbors as NNb
    FQ = lambda Y: feats(Y, day); a = b.fr; mu, sd = a.mean(0), a.std(0) + 1e-6; za = (a - mu) / sd; k = 5; rad = NNb(n_neighbors=k + 1).fit(za).kneighbors(za)[0][:, -1]
    def dc(Y): zf = (FQ(Y) - mu) / sd; dst = np.sqrt(np.maximum((za ** 2).sum(1)[:, None] + (zf ** 2).sum(1)[None] - 2 * za @ zf.T, 0)); in_ = dst <= rad[:, None]; return dict(density=float(in_.sum(0).mean() / k), coverage=float(in_.any(1).mean()))
    L_ = np.log(np.maximum(X, 0) + .01)
    for m in [m for m in ALL if m != 'pcfm+P'] + ['hotdeck']: out[m] = dc(tab_(m))
    show({k_: {a_: round(v, 3) for a_, v in o.items()} for k_, o in out.items()}); put()

if st == 'ctx':
    b = Bench(G); cC = np.log(b.C / N + .01); sh = lambda Y: np.stack([[np.corrcoef(np.log(np.maximum(Y[g, i], 0) + .01), cC[g])[0, 1] for i in range(N)] for g in range(n)]).ravel()[:, None]; tt_ = np.concatenate([np.log(b.R + .01).reshape(n * N, -1), np.repeat(np.log(b.R.sum((1, 2)))[:, None], N, 0).reshape(n * N, 1), np.repeat(cC.reshape(n, 7, 12, day // 12).mean((1, 3)), N, 0)], 1); fx = lambda Y: np.c_[feats(Y, day), tt_, sh(Y)]
    fr_ = fx(X)
    for m in ('ours', 'smartmeterfm+P'): out[m] = c2st(fr_, fx(tab_(m)), n, N)
    show(out); put()
