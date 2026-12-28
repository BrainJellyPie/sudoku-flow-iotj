"""closest-record test against the complete training library (all homes, all training weeks). usage: copy_test.py <ds> <seed>"""
from run_sudoku import *
ds, seed = sys.argv[1], int(sys.argv[2]); D = Data(ds); z = np.load(f'{ROOT}/samples/{ds}_{seed}.npz'); day = D.perday
def zs(Y): l = np.log(np.maximum(Y.reshape(-1, Y.shape[-1]) * D.unit, 0) + .01).astype(np.float32); return torch.tensor((l - l.mean(1, keepdims=True)) / (l.std(1, keepdims=True) + 1e-6))
M = ['real', 'ours', 'hotdeck+P', 'gmm+P', 'timevae+P', 'faraday+P', 'wgan+P', 'energydiff+P', 'smartmeterfm+P', 'pcfm+P', 'laplace', 'zerosum', 'micro']; Q = {m: zs(z[m]) for m in M}; best = {m: torch.full((len(q),), -9.) for m, q in Q.items()}
for h in np.array_split(D.tr, 40):
    L = zs(D.W[h][:, D.wtr]).T
    for m, q in Q.items(): best[m] = torch.maximum(best[m], (q @ L).amax(1) / D.T)
ref = np.quantile(best['real'].numpy(), .95); out = {m: dict(share=float((b.numpy() > ref).mean()), dist=np.sort(1 - b.numpy())[::4].tolist()) for m, b in best.items()}; json.dump(out, open(f'{ROOT}/res/copy_{ds}_{seed}.json', 'w')); print(ds, seed, {m: round(v['share'] * 100, 1) for m, v in out.items()})
