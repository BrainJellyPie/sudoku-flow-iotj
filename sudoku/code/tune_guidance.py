"""chooses the autoguidance weight on validation homes only (sum of the two classifier AUCs)"""
from run_sudoku import *
D = Data('lcl'); net = load(D, 'lcl_ours_0', **SZ); G = D.groups(D.va, D.wte, 32, 64, 11); X = np.stack([D.kwh(g) for g in G]); R, C = margins(torch.tensor(X), D.B.double()); W = np.rint(X / D.unit).astype(np.int64)
fr = feats(X, 48); rk = Rocket(336); rr = rk(X); xt, yt = lagset(X[32:], 48); out = {}
for w in (0., .3, .6):
    Y = finish(run_net(net, D, R, C, 0, bs=8, w=w) + log_indep(R, C, D.B.double()), D, W, np.random.default_rng(0))[0] * D.unit; out[w] = dict(c2st=c2st(fr, feats(Y, 48), 64, 32), rocket=c2st(rr, rk(Y), 64, 32, 'ridge'), tstr=tstr(Y[:32], xt, yt, 48), **marg(X, Y, 48)); print(w, {k: round(v, 4) for k, v in out[w].items()}, flush=True); json.dump(out, open(f'{ROOT}/res/guide_lcl_0.json', 'w'))
b = min(out, key=lambda w: out[w]['c2st'] + out[w]['rocket']); open(f'{ROOT}/guide.txt', 'w').write(str(b)); open(f'{ROOT}/log/done/guide', 'w').close(); print('chosen', b)
