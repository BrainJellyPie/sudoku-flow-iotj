"""Studies that need new samples from the trained networks. usage: ext.py <study> <seed> [dataset]
 noise   perturbation methods at several noise levels
 coarse  bills in steps of Q kWh (environment variable Q; with NOGEN=1 only the attacks on the totals)
 calib   further tables for the test feeder (environment variable DRAW)
 guide   guidance weight of the compared flow methods (environment variable GW)
 growth  growth factor and number of vehicles on the test feeder. PART selects the methods: a without flow model, b and c flow models of single homes, d real weeks, e further tables of Sudoku Flow
"""
from base import *
out = {}
def save(): json.dump(out, open(f'{OUT}/res/{st}_{ds}_{seed}.json', 'w'))


if st == 'noise':
    b = Bench(groups(D)); r = np.random.default_rng(800 + seed)
    for m, L in (('laplace', (.01, .03, .1, .25, .5, 1.)), ('zerosum', (.01, .03, .1, .25, .5, 1.))):
        for lv in L:
            Y = np.stack([getattr(BL, m)(x, D, r, b=lv) for x in b.X]); P, _ = finish(lg(Y), D, b.W, r); Yi = np.rint(Y / D.unit)
            e = dict(scale=lv / .216, proj=dict(c2st=c2st(b.fr, feats(P * D.unit, day), b.n, b.N), rocket=c2st(b.rr, b.rk(P * D.unit), b.n, b.N, 'ridge')), feeder=float((np.abs(Yi.sum(1) * D.unit - b.C) / b.C).mean() * 100), **b.privacy(Yi)); out[f'{m}|{lv}'] = e; print(m, lv, round(time.time() - t0), e, flush=True); save()

if st == 'coarse':                                                           # bills disclosed in steps of q kWh, feeder load exact
    b = Bench(groups(D)); net = None if os.environ.get('NOGEN') else load(D, f'{ds}_ours_{seed}', **SZ); Ci = b.W.sum(1)
    for q in map(float, os.environ.get('Q', '1,5,10').split(',')):
        Rp = np.maximum(np.rint(b.R / q), .5) * q; tot = np.stack([Ci[:, D.bl == k].sum(1) for k in range(D.K)], -1); F_ = Rp / Rp.sum(1, keepdims=True) * tot[:, None]; Ri = np.floor(F_).astype(np.int64)
        for g in range(b.n):
            for k in range(D.K): m_ = int(tot[g, k] - Ri[g, :, k].sum()); Ri[g, np.argsort(-(F_[g, :, k] - Ri[g, :, k]))[:m_], k] += 1
        Rq = Ri * D.unit; cf = AT.ctx_feats(Rq, b.C, day, B); e = dict(err=float((np.abs(Rq - b.R) / b.R).mean() * 100), attr_totals={k: AT.attr_attack(v, cf) for k, v in b.lab.items()}, link_totals=float(AT.link_attack(None, Rq, b.Xs, B, day).mean()), distinct=float(np.mean([len(np.unique(np.rint(Rp[g] / q * 2), axis=0)) for g in range(b.n)]) / b.N)); print(q, e, round(time.time() - t0), flush=True)
        if net is not None:
            tR, tC = torch.tensor(Rq), torch.tensor(b.C); Z = finish2(run_net(net, D, tR, tC, seed) + log_indep(tR, tC, D.B.double()), Ri, Ci, np.random.default_rng(seed)); Y = Z * D.unit
            e.update(c2st=c2st(b.fr, feats(Y, day), b.n, b.N), rocket=c2st(b.rr, b.rk(Y), b.n, b.N, 'ridge'), attr={k: AT.attr_attack(v, np.concatenate([cf, AT.rel_feats(Y, day)], -1)) for k, v in b.lab.items()}, link=float(AT.link_attack(Y, Rq, b.Xs, B, day).mean())); np.savez_compressed(f'{OUT}/samples/coarse_{q:g}_{ds}_{seed}.npz', Y=Z)
        out[f'{q:g}'] = e; print(q, e, round(time.time() - t0), flush=True); json.dump(out, open(f"{OUT}/res/coarse{'T' if net is None else ''}_{os.environ.get('Q', 'all').replace(',', '-')}_{ds}_{seed}.json", 'w'))

if st == 'calib':                                                            # further releases of the feeder study, voltages at three times the demand
    import grid as GR
    G = groups(D, 55, (42, 44, 46)); W = real(D, G); X = W * D.unit; R, C = margins(torch.tensor(X), D.B.double()); zg = np.load(GR.F); Zm, ph = zg['Z'], zg['ph']; net = load(D, f'{ds}_ours_{seed}', **SZ); k0 = int(os.environ.get('DRAW', '1'))
    Z = finish(run_net(net, D, R, C, 5000 + 97 * k0 + seed) + log_indep(R, C, D.B.double()), D, W, np.random.default_rng(3000 + k0))[0]; V = np.stack([GR.solve(y * D.unit * 2 * 3., Zm, ph) for y in Z]); np.savez_compressed(f'{OUT}/samples/calib_{seed}_{k0}.npz', Y=Z, vmin=V.min(1).astype(np.float32), low=V.min((1, 2)), viol=(V < 216.2).mean((1, 2))); print('done', round(time.time() - t0), flush=True)

if st == 'guide':                                                            # guidance weight of the compared flow methods
    b = Bench(groups(D)); F0 = load(D, f'{ds}_free_{seed}', **SZ, **ARM['free']); tR, tC = torch.tensor(b.R), torch.tensor(b.C)
    for w_ in map(float, os.environ.get('GW', '0,0.6').split(',')):
        for m in ('energydiff', 'smartmeterfm'):
            Y = torch.exp(run_net(F0, D, tR, tC, seed, w=w_, hook=(lambda r, c: BL.guidance_hook(D, r, c, both=False)) if m == 'smartmeterfm' else None)).numpy(); Y = BL.calibrate(Y, D, seed, day) if m == 'energydiff' else Y; Yp, _ = finish(lg(Y), D, b.W, np.random.default_rng(seed)); out[f'{m}|{w_:g}'] = dict(proj=b.realism(Yp)); print(m, w_, out[f'{m}|{w_:g}'], round(time.time() - t0), flush=True)
            json.dump(out, open(f"{OUT}/res/guide_{os.environ.get('GW', 'all').replace(',', '-')}_{ds}_{seed}.json", 'w'))

if st == 'growth':                                                           # demand growth that the feeder carries, for tables with exact totals. PART: a (no flow model), b and c (flow models of single homes)
    import grid as GR
    G = groups(D, 55, (42, 44, 46)); W = real(D, G); X = W * D.unit; R, C = margins(torch.tensor(X), D.B.double()); n, N, T = X.shape; zg = np.load(GR.F); Zm, ph = zg['Z'], zg['ph']; pt = os.environ['PART']; rng = np.random.default_rng(1500 + seed + 10 * ord(pt)); LIM = 216.2
    def growth(Y):
        o = []
        for y in Y:
            k = np.union1d(np.argsort(-y.max(0))[:120], np.argsort(-y.sum(0))[:120]); lo, hi = .1, 12.
            for _ in range(18):
                m = (lo + hi) / 2; v = GR.solve(y[:, k] * 2 * m, Zm, ph).min(); lo, hi = (lo, m) if not np.isfinite(v) or v < LIM else (m, hi)
            o.append((lo + hi) / 2)
        return np.array(o)
    gr = growth(X); out['real'] = gr.tolist()
    re_ = np.random.default_rng(4242); NS = 10; tt_ = np.arange(T) / 2; EVP = np.zeros((n, NS, N, T), np.float32); ORD_ = np.stack([[re_.permutation(N) for _ in range(NS)] for _ in range(n)])
    for g in range(n):                                                       # one charge of 10 kWh at 7.2 kW per home and day, plugged in around 18:00 (standard deviation two hours)
        a_ = re_.normal(18, 2, (NS, N, 7)) + 24 * np.arange(7); e_ = a_ + 10 / 7.2
        for d_ in range(7): EVP[g] += np.clip(np.minimum(e_[..., d_, None], tt_ + .5) - np.maximum(a_[..., d_, None], tt_), 0, .5) * 7.2 / .5
    def vehicles(Y):
        o = np.zeros((n, NS))
        for g in range(n):
            for j in range(NS):
                E_ = EVP[g, j]; od = ORD_[g, j]; lo, hi = 0, N + 1
                while hi - lo > 1:
                    m = (lo + hi) // 2; P_ = Y[g] * 2; P_ = P_.copy(); P_[od[:m]] += E_[od[:m]]; k = np.union1d(np.argsort(-P_.sum(0))[:50], np.argsort(-P_.max(0))[:20]); v = GR.solve(P_[:, k], Zm, ph).min(); lo, hi = (lo, m) if not np.isfinite(v) or v < LIM else (m, hi)
                o[g, j] = lo
        return o.mean(1)
    out['real_ev'] = vehicles(X).tolist(); TB = {}
    def put(k, Y, direct=False):
        if k in os.environ.get('SKIP', '').split(','): return
        Yp = Y if direct else finish(lg(Y), D, W, rng)[0] * D.unit; g_ = growth(Yp); ev = vehicles(Yp); TB[k] = np.rint(Yp / D.unit).astype(np.int32); np.savez_compressed(f'{OUT}/samples/feeder_{pt}_{seed}.npz', **TB); lo2 = [float(GR.solve(y * 4., Zm, ph).min()) for y in Yp]; out[k] = dict(growth=g_.tolist(), low2=lo2, ev=ev.tolist()); print(k, 'vehicles', round(float(np.mean(ev - np.array(out['real_ev']))), 2), round(float(np.abs(ev - np.array(out['real_ev'])).mean()), 2), 'bias', round(float((g_ / gr - 1).mean() * 100), 1), 'error', round(float(np.abs(g_ / gr - 1).mean() * 100), 1), round(time.time() - t0), flush=True); json.dump(out, open(f'{OUT}/res/growth_{pt}_{seed}.json', 'w'))
    if pt == 'e': put('ours', np.load(f'{ROOT}/samples/grid_{seed}.npz')['Y'].astype(float), True); put('ours2', np.load(f'{OUT}/samples/calib_{seed}_1.npz')['Y'] * D.unit, True)
    if pt == 'a':
        out['real2'] = [float(GR.solve(x * 4., Zm, ph).min()) for x in X]; put('indep', BL.indep(R, C, D).numpy(), True); put('ours', np.load(f'{ROOT}/samples/grid_{seed}.npz')['Y'].astype(float), True)
        put('laplace', np.stack([BL.laplace(x, D, rng) for x in X])); put('zerosum', np.stack([BL.zerosum(x, D, rng) for x in X])); put('micro', np.stack([BL.micro(x, D, rng) for x in X])); hd = BL.HotDeck(D, seed); put('hotdeck', np.stack([hd(r_.numpy(), rng)[0] for r_ in R])); put('gmm', BL.GMM(D, seed)(n * N, rng).reshape(n, N, T))
        q = np.log(R.numpy() + .01); Y = np.empty_like(X); r = np.random.default_rng(700 + seed)
        for g in range(n):
            I = np.argpartition(((q[g][:, None] - hd.R[None]) ** 2).sum(-1), 200, 1)[:, :200]; P = hd.X[I]; P = P * np.einsum('nk,kt->nt', R.numpy()[g], B)[:, None] / np.einsum('nqk,kt->nqt', np.maximum(P @ B.T, 1e-9), B); c = r.integers(200, size=N); S_ = P[np.arange(N), c].sum(0); Cg = C.numpy()[g]; best = ((S_ - Cg) ** 2).sum()
            for sweep in range(50):
                ch = False
                for i in r.permutation(N):
                    A = S_ - P[i, c[i]] + P[i]; v = ((A - Cg) ** 2).sum(1); j = int(v.argmin())
                    if v[j] < best - 1e-9: S_ = A[j]; c[i] = j; best = v[j]; ch = True
                if not ch: break
            Y[g] = P[np.arange(N), c]
        put('joint', Y); v = BL.VAE(D).fit(seed); put('timevae', v.draw(n * N, rng).reshape(n, N, T)); put('faraday', v.draw(n * N, rng, gmm=True).reshape(n, N, T)); put('wgan', BL.GAN(D, seed)(n * N, rng).reshape(n, N, T))
    elif pt == 'd':
        from realweeks import realweeks; YM, YJ = realweeks(D, R.numpy(), C.numpy(), seed); put('hotdeck', YM); put('joint', YJ)
    elif pt in ('b', 'c'):
        F0 = load(D, f'{ds}_free_{seed}', **SZ, **ARM['free'])
        if pt == 'b': put('energydiff', BL.calibrate(torch.exp(run_net(F0, D, R, C, seed)).numpy(), D, seed, day)); put('smartmeterfm', torch.exp(run_net(F0, D, R, C, seed, hook=lambda r, c: BL.guidance_hook(D, r, c, both=False))).numpy())
        else: put('cflow', torch.exp(run_net(F0, D, R, C, seed, hook=lambda r, c: BL.guidance_hook(D, r, c, both=True))).numpy())
