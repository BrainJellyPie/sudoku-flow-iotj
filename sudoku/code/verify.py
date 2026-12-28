"""independent checks of the released matrices and of the data splits (uses only numpy and the raw arrays)"""
import numpy as np, json, glob, os
from core import Data, ROOT
for ds in ('lcl', 'goi', 'heat'):
    D = Data(ds); a, b, c = map(set, (D.tr.tolist(), D.va.tolist(), D.te.tolist())); W = D.W.reshape(len(D.W), -1).astype(np.int64); h = (W * np.random.default_rng(0).integers(1, 2 ** 31, W.shape[1])).sum(1)
    print(ds, 'train/val/test homes', len(a), len(b), len(c), 'overlap', len(a & b), len(a & c), len(b & c), '| identical meters', len(h) - len(np.unique(h)), '| last training week index', D.wtr.max(), 'first test week index', D.wte.min())
    for p in sorted(glob.glob(f'{ROOT}/samples/{ds}_[0-9].npz')):
        z = np.load(p); r = z['real'].astype(np.int64); o = z['ours'].astype(np.int64); bl = D.bl; R = lambda X: np.stack([X[..., bl == k].sum(-1) for k in range(D.K)], -1)
        print('  ', os.path.basename(p), 'neighbourhoods', len(r), '| bills equal', int((R(r) == R(o)).sum()), 'of', R(r).size, '| feeder intervals equal', int((r.sum(1) == o.sum(1)).sum()), 'of', r.sum(1).size, '| min', o.min(), '| cells equal to the truth', round(float((r == o).mean()), 4))
    cp = f'{ROOT}/res/copy_{ds}_0.json'
    if os.path.exists(cp): q = json.load(open(cp)); print('   smallest distance to the training library: real', round(q['real']['dist'][0], 4), 'ours', round(q['ours']['dist'][0], 4), 'hot deck', round(q['hotdeck+P']['dist'][0], 4))
