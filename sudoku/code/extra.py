"""Secondary studies on London. usage: extra.py <study> <seed>
 grid   55-home neighbourhoods on the IEEE European LV feeder: voltages and transformer ageing
 size   neighbourhood size 4..256: realism of the release, and what an attacker learns from the totals alone vs from the release
"""
from run_sudoku import *
import grid as GR
st, seed = sys.argv[1], int(sys.argv[2]); ds = sys.argv[3] if len(sys.argv) > 3 else 'lcl'; D = Data(ds); day = D.perday; rng = np.random.default_rng(500 + seed); B = D.B.numpy().astype(float); out = {}
save = lambda: json.dump(out, open(f'{ROOT}/res/{st}_{ds}_{seed}.json', 'w'))
def tot(W): X = torch.tensor(W * D.unit); return margins(X, D.B.double())
def ours(net, W, sd, D=D, steps=S, bs=2):
    R, C = margins(torch.tensor(W * D.unit), D.B.double()); L = run_net(net, D, R, C, sd, bs=bs, steps=steps); return finish(L + log_indep(R, C, D.B.double()), D, W, rng)[0]

if st == 'grid':
    G = groups(D, 55, (42, 44, 46)); W = real(D, G); X = W * D.unit; R, C = tot(W); n, N, T = W.shape; z = np.load(f'{GR.F}'); Zm, ph = z['Z'], z['ph']; lg = lambda A: torch.log(torch.tensor(np.maximum(A, D.floor * .5))); M = {}
    M['laplace'] = np.maximum(np.stack([BL.laplace(x, D, rng) for x in X]), 0); M['zerosum'] = np.stack([BL.zerosum(x, D, rng) for x in X]); M['micro'] = np.stack([BL.micro(x, D, rng) for x in X]); M['indep'] = BL.indep(R, C, D).numpy()
    hd = BL.HotDeck(D, seed); M['hotdeck'] = np.stack([hd(r.numpy(), rng)[0] for r in R]); F0 = load(D, f'{ds}_free_{seed}', **SZ, **ARM['free']); M['energydiff'] = BL.calibrate(torch.exp(run_net(F0, D, R, C, seed)).numpy(), D, seed, day)
    M['smartmeterfm'] = torch.exp(run_net(F0, D, R, C, seed, hook=lambda r, c: BL.guidance_hook(D, r, c, both=False))).numpy(); g = BL.GMM(D, seed); M['gmm'] = g(n * N, rng).reshape(n, N, T); v = BL.VAE(D).fit(seed); M['faraday'] = v.draw(n * N, rng, gmm=True).reshape(n, N, T); M['wgan'] = BL.GAN(D, seed)(n * N, rng).reshape(n, N, T)
    for k in ('hotdeck', 'energydiff', 'smartmeterfm', 'gmm', 'faraday', 'wgan'): M[k + '+P'] = finish(lg(M[k]), D, W, rng)[0] * D.unit
    M['ours'] = ours(load(D, f'{ds}_ours_{seed}', **SZ), W, seed) * D.unit; ex = {}
    for gf in (1., 2., 3., 4.):                                               # uniform demand growth
        Vr = np.stack([GR.solve(x * 2 * gf, Zm, ph) for x in X]); ar = GR.ageing(C.numpy() * 2 * gf, .5, 60.)
        for k, Y in M.items():
            Vf = np.stack([GR.solve(y * 2 * gf, Zm, ph) for y in Y]); d = Vf - Vr; mn = np.abs(Vf.min(1) - Vr.min(1)); a = GR.ageing(np.maximum(Y.sum(1), 0) * 2 * gf, .5, 60.)
            out.setdefault(k, {})[str(gf)] = dict(vmin=float(mn.mean()), vmin_g=mn.mean(1).tolist(), vrmse=float(np.sqrt((d ** 2).mean())), low=float(np.abs(Vf.min((1, 2)) - Vr.min((1, 2))).mean()), viol=float(np.abs((Vf < 216.2).mean((1, 2)) - (Vr < 216.2).mean((1, 2))).mean() * 100), vr=float((Vr < 216.2).mean() * 100), age=float((np.abs(a - ar) / ar).mean() * 100), peak=float((np.abs(Y.sum(1).max(-1) - C.numpy().max(-1)) / C.numpy().max(-1)).mean() * 100))
            if gf == 3. and k in ('ours', 'hotdeck', 'energydiff', 'smartmeterfm', 'laplace', 'micro'): ex[k] = Vf.astype(np.float32)
        if gf == 3.: ex['real'] = Vr.astype(np.float32)
        print(gf, {k: (round(v[str(gf)]['vmin'], 3), round(v[str(gf)]['age'], 2)) for k, v in out.items()}, flush=True)
    np.savez(f'{ROOT}/samples/grid_{seed}.npz', **ex, X=X.astype(np.float32), Y=M['ours'].astype(np.float32)); save()

if st == 'size':
    net = load(D, f'{ds}_ours_{seed}', **SZ); rk = Rocket(D.T)
    for N in (4, 8, 16, 32, 64, 128, 256):
        G = groups(D, N); W = real(D, G); X = W * D.unit; R, C = X @ B.T, X.sum(1); Z = ours(net, W, seed, bs=max(1, 64 // N)); Y = Z * D.unit; lab = AT.day_labels(X, day); cf = AT.ctx_feats(R, C, day, B)
        out[N] = dict(c2st=c2st(feats(X, day), feats(Y, day), len(G), N), rocket=c2st((a := rk(X)), rk(Y), len(G), N, 'ridge'), attr_totals={k: AT.attr_attack(v, cf) for k, v in lab.items()}, attr_release={k: AT.attr_attack(v, np.concatenate([cf, AT.rel_feats(Y, day)], -1)) for k, v in lab.items()}, attr_real={k: AT.attr_attack(v, np.concatenate([cf, AT.rel_feats(X, day)], -1)) for k, v in lab.items()}, free=float((N - 1) * (D.T - D.K) / (N * D.T)))
        print(N, out[N], flush=True); save()
