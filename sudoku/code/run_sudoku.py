"""Full experiment driver.
  run_sudoku.py train <ds> <seed> <arm>      arm: ours | log | free | nocross
  run_sudoku.py gen   <ds> <seed>            all methods on the fixed test neighbourhoods -> samples/<ds>_<seed>.npz (integer meter units)
  run_sudoku.py eval  <ds> <seed>            metrics -> res/main_<ds>_<seed>.json
"""
import sys, json
from model import *; from metrics import *; import baselines as BL, attacks as AT
torch.set_num_threads(int(os.environ.get('NT', '1')))
SZ = dict(d=128, L=4); STEPS = int(os.environ.get('STEPS', '4000')); S = 32
ARM = dict(ours=dict(), log=dict(chart=False), free=dict(chart=False, cond='none', cross=False), nocross=dict(cross=False))
WK = dict(lcl=(42, 44, 46), goi=(41, 44), heat=(51, 55))


ATT = ('laplace', 'zerosum', 'micro', 'indep+P', 'hotdeck+P', 'gmm+P', 'timevae+P', 'faraday+P', 'wgan+P', 'energydiff+P', 'smartmeterfm+P', 'pcfm+P', 'condflow+P', 'ours')


def groups(D, N=32, wk=None):                                             # test homes in fixed order, 24 groups of 32 homes in each test week
    te = D.te; n = len(te) // N; n = min(n, int(os.environ.get('MAXG', '999'))); return [(te[g * N:g * N + N], w) for w in (wk or WK[D.name]) for g in range(n)]


def real(D, G): W = np.stack([D.W[g[0], g[1]] for g in G]).astype(np.int64); return W


def run_net(net, D, R, C, seed, hook=None, bs=2, steps=S, w=None):
    O = []
    for j in range(0, len(R), bs): h = hook(R[j:j + bs], C[j:j + bs]) if hook else None; O.append(sample(net, D, R[j:j + bs], C[j:j + bs], steps, seed=seed * 1000 + j, hook=h, w=w))
    O = torch.cat(O).double(); return O * D.sd + (0 if net.chart else D.mu)      # log-domain table (up to margins if chart)


def finish(L, D, W, rng):
    """scaling to the true totals + controlled rounding. L log-domain [G,N,T]"""
    Ri = np.stack([W[..., D.bl == k].sum(-1) for k in range(D.K)], -1); Ci = W.sum(1); Z = np.empty(L.shape, np.int32); bad = 0
    for i in range(0, len(L), 8): A = sinkhorn(L[i:i + 8], torch.tensor(Ri[i:i + 8] * 1.), torch.tensor(Ci[i:i + 8] * 1.), D.B, it=3000, tol=1e-12).numpy(); Z[i:i + 8] = [controlled_round(a, D.bl, rng) for a in A]
    for z, a, b in zip(Z, Ri, Ci): bad += repair(z, a, b, D.bl)
    assert all((Z[..., D.bl == k].sum(-1) == Ri[..., k]).all() for k in range(D.K)) and (Z.sum(1) == Ci).all() and Z.min() >= 0
    return Z, bad


def gen(ds, seed):
    D = Data(ds); G = groups(D); W = real(D, G); X = W * D.unit; Xt = torch.tensor(X); R, C = margins(Xt, D.B.double()); rng = np.random.default_rng(100 + seed); torch.manual_seed(seed); n, N, T = W.shape; O = {}; tm = {}
    lg = lambda A: torch.log(torch.tensor(np.maximum(A, D.floor * .5))); rd = lambda A: np.rint(A / D.unit).astype(np.int32); t0 = time.time()
    def put(k, A, proj=True, raw=True):
        if raw: O[k] = rd(A)
        if proj: O[k + '+P'], b = finish(lg(A), D, W, rng); tm[k + '_repair'] = b
        tm[k] = time.time() - t0; print(ds, seed, k, round(tm[k]), flush=True)
    put('laplace', np.stack([BL.laplace(x, D, rng) for x in X])); put('zerosum', np.stack([BL.zerosum(x, D, rng) for x in X])); put('micro', np.stack([BL.micro(x, D, rng) for x in X]))
    put('indep', BL.indep(R, C, D).numpy(), raw=False)
    hd = BL.HotDeck(D, seed); q = [hd(r.numpy(), rng) for r in R]; put('hotdeck', np.stack([a[0] for a in q])); O['hotdeck_src'] = np.stack([a[1] for a in q])
    g = BL.GMM(D, seed); put('gmm', g(n * N, rng).reshape(n, N, T)); v = BL.VAE(D).fit(seed); put('timevae', v.draw(n * N, rng).reshape(n, N, T)); put('faraday', v.draw(n * N, rng, gmm=True).reshape(n, N, T)); put('wgan', BL.GAN(D, seed)(n * N, rng).reshape(n, N, T))
    F0 = load(D, f'{ds}_free_{seed}', **SZ, **ARM['free']); U = torch.exp(run_net(F0, D, R, C, seed)).numpy(); put('energydiff', BL.calibrate(U, D, seed, D.perday))
    put('smartmeterfm', torch.exp(run_net(F0, D, R, C, seed, hook=lambda r, c: BL.guidance_hook(D, r, c, both=False))).numpy())
    Y = [BL.pcfm(F0, D, R[j:j + 2], C[j:j + 2], S, seed=seed * 1000 + j) for j in range(0, n, 2)]; tm['pcfm_res'] = max(y[1] for y in Y); put('pcfm', torch.cat([y[0] for y in Y]).numpy())
    if os.path.exists(f'{ROOT}/ckpt/{ds}_log_{seed}.pt'):
        F2 = load(D, f'{ds}_log_{seed}', **SZ, **ARM['log']); put('condflow', torch.exp(run_net(F2, D, R, C, seed)).numpy())
    if os.path.exists(f'{ROOT}/ckpt/{ds}_nocross_{seed}.pt'): O['nocross+P'], _ = finish(run_net(load(D, f'{ds}_nocross_{seed}', **SZ, **ARM['nocross']), D, R, C, seed), D, W, rng)
    net = load(D, f'{ds}_ours_{seed}', **SZ); L = run_net(net, D, R, C, seed); L = L + log_indep(R, C, D.B.double()); t1 = time.time(); O['ours'], tm['ours_repair'] = finish(L, D, W, rng); tm['ours_finish_sec'] = time.time() - t1
    if ds == 'lcl': O['ours_w0'], _ = finish(run_net(net, D, R, C, seed, w=0.) + log_indep(R, C, D.B.double()), D, W, rng)
    O['ours_float'] = (sinkhorn(L, R, C, D.B, it=500, tol=1e-9) / D.unit).float().numpy()   # before controlled rounding
    O['real'] = W.astype(np.int32); np.savez(f'{ROOT}/samples/{ds}_{seed}.npz', **O); json.dump(tm, open(f'{ROOT}/res/gen_{ds}_{seed}.json', 'w')); print('gen done', round(time.time() - t0), flush=True)


def query(X, Y, day):
    """questions outside the published totals: energy in 17-19 h and energy on each day, as absolute error in % of the home's weekly energy"""
    h = day // 24; f = lambda A: np.concatenate([A.reshape(*A.shape[:2], 7, day)[..., 17 * h:19 * h].sum((-1, -2))[..., None], A.reshape(*A.shape[:2], 7, day).sum(-1)], -1); w = X.sum(-1, keepdims=True); e = np.abs(f(X) - f(Y)) / w * 100; return dict(peak_window=float(e[..., 0].mean()), daily=float(e[..., 1:].mean()))


def evaluate(ds, seed):
    D = Data(ds); z = np.load(f'{ROOT}/samples/{ds}_{seed}.npz'); G = groups(D); W = z['real'].astype(np.int64); X = W * D.unit; n, N, T = X.shape; day = D.perday; B = D.B.numpy().astype(float); R, C = X @ B.T, X.sum(1); Ri = np.rint(R / D.unit); Ci = W.sum(1)
    rk = Rocket(T); fr, rr = feats(X, day), rk(X); half = np.arange(n) % 2 == 0; xt, yt = lagset(X[~half][:, ::3], day); lab = AT.day_labels(X, day); cf = AT.ctx_feats(R, C, day, B); Xs = np.stack([D.W[g[0], g[1] - 2] for g in G]) * D.unit
    r0 = np.random.default_rng(0); sel = r0.choice(D.tr, 700, replace=False); lib = D.W[sel][:, ::4] * D.unit; f = f'{ROOT}/res/main_{ds}_{seed}.json'; out = json.load(open(f)) if os.path.exists(f) else {}
    out['_base'] = dict(tstr_real=tstr(X[half], xt, yt, day), attr={k: AT.attr_attack(v, cf) for k, v in lab.items()}, link=AT.link_attack(None, R, Xs, B, day).mean(), rate={k: float(v.mean()) for k, v in lab.items()}, attr_real={k: AT.attr_attack(v, np.concatenate([cf, AT.rel_feats(X, day)], -1)) for k, v in lab.items()}, link_real=AT.link_attack(X, R, Xs, B, day).mean())
    print(ds, seed, out['_base'], flush=True)
    for m in z.files:
        if m in ('real', 'hotdeck_src') or m in out: continue
        t = time.time(); Yi = z[m]; Y = Yi * D.unit; b = Y @ B.T; c = Y.sum(1); e = dict(bill=float((np.abs(b - R) / np.maximum(R, D.unit)).mean() * 100), feeder=float((np.abs(c - C) / np.maximum(C, D.unit)).mean() * 100))
        e['exact'] = float(((np.rint(b / D.unit) == Ri).sum() + (np.rint(c / D.unit) == Ci).sum()) / (Ri.size + Ci.size)) if m != 'ours_float' else 0.
        e['query'] = query(X, Y, day); e['c2st'] = c2st(fr, feats(Y, day), n, N); e['rocket'] = c2st(rr, rk(Y), n, N, 'ridge'); e['tstr'] = tstr(Y[half], xt, yt, day); e.update(marg(X, Y, day))
        if m in ATT: e['attr'] = {k: AT.attr_attack(v, np.concatenate([cf, AT.rel_feats(Y, day)], -1)) for k, v in lab.items()}; h = AT.link_attack(Y, R, Xs, B, day); e['link'] = float(h.mean()); e['link_g'] = h.mean(1).tolist()
        out[m] = e; print(f"{ds} {seed} {m:20s} bill {e['bill']:6.2f} feeder {e['feeder']:6.2f} exact {e['exact']:.3f} c2st {e['c2st']:.4f} rocket {e['rocket']:.4f} tstr {e['tstr']:.4f} peak {e['w_peak']:.4f} attr {' '.join('%.3f' % v for v in e.get('attr', {}).values())} link {e.get('link', 0):.3f} {time.time() - t:.0f}s", flush=True)
        json.dump(out, open(f, 'w'))


if __name__ == '__main__':
    a = sys.argv[1]; ds, seed = sys.argv[2], int(sys.argv[3])
    if a == 'train':
        arm = sys.argv[4]; D = Data(ds); torch.manual_seed(seed); net = Net(D, **SZ, **ARM[arm]); net.forward_ = net.forward; net.forward = torch.compile(net.forward); train(D, net, STEPS, seed, f'{ds}_{arm}_{seed}')
    elif a == 'gen': gen(ds, seed)
    else: evaluate(ds, seed)
