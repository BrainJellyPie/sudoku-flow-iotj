"""Collects every value that the tables and the figures use into data.json. Run after the two run_all scripts."""
import json, glob, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.dirname(HERE); A, B, SP = f'{TOP}/sudoku/res', f'{TOP}/sudoku_ext/res', f'{TOP}/sudoku_ext/samples'; DS = ('lcl', 'goi', 'heat')
def J(p):
    with open(p) as f: return json.load(f)
ORD = ['laplace', 'zerosum', 'micro', 'indep', 'hotdeck', 'joint', 'gmm', 'timevae', 'faraday', 'wgan', 'energydiff', 'smartmeterfm', 'pcfm', 'ours']; REALW = ('hotdeck', 'joint')
M, TB, BF = [{d: [J(f'{r}/{k}_{d}_{s}.json') for s in range(3)] for d in DS} for r, k in ((A, 'main'), (B, 'table'), (B, 'before'))]
X_ = lambda st, d: [J(p) for p in sorted(glob.glob(f'{B}/x_{st}_{d}_?.json'))]; Y_ = lambda st, d, tag='': [J(p) for p in sorted(glob.glob(f'{B}/y_{st}{tag}_{d}_?.json'))]
CF, CX, SE, SX = [{d: X_(k, d) for d in DS} for k in ('cflow', 'cextra', 'season', 'seasonx')]; D = dict(after={}, before={}, base={}); VAR = ['nocross', 'condflow', 'ours_w0', 'ours_float']; Q3 = ('5', '10', '15')
for d in DS:
    D['base'][d] = {k: [r['_base'][k] for r in M[d]] for k in ('attr', 'attr_real', 'link', 'link_real', 'rate')}; D['base'][d]['corr_step'] = TB[d][0]['real']['corr_step']; a = D['after'][d] = {}; b = D['before'][d] = {}
    for m in ORD + (VAR if d == 'lcl' else []):
        new = m in REALW + ('pcfm',); raw = [r[m] for r in SE[d]] if m in REALW else CF[d] if m == 'pcfm' else [r[m if m.startswith('ours') else m + '+P'] for r in M[d]]      # matched weeks and the constrained flow come from ext2.py
        src = [x['proj'] for x in raw] if new else raw; e = a[m] = {k: [x[k] for x in src] for k in ('c2st', 'rocket')}
        if new:
            for k in ('auc8', 'corr_step'): e[k] = [x[k] for x in src]
            e['peak'] = {q: [(x[m] if m in REALW else x)['peak'][q]['bias'] for x in (SX if m in REALW else CX)[d]] for q in Q3}
        elif m not in ('ours_w0', 'ours_float'): t = [x[m if m == 'ours' else m + '+P'] for x in TB[d]]; e.update(auc8=[x['auc8'] for x in t], corr_step=[x['corr_step'] for x in t], peak={q: [x['peak'][q]['bias'] for x in t] for q in Q3})
        else: e['auc8'] = [J(f'{B}/abl_lcl_{s}.json')[m]['auc8'] for s in range(3)]
        if m not in VAR: at = raw if new else [r[m if m in r and 'attr' in r[m] else m + '+P'] for r in M[d]]; e['attr'] = {k: [x['attr'][k] for x in at] for k in ('away', 'night', 'wake', 'peak')}; e['link'] = [x['link'] for x in at]
        if m in ('indep', 'nocross', 'ours', 'ours_w0', 'ours_float'): continue
        s0 = [x['raw'] for x in raw] if new else [r[m] for r in M[d]]; b[m] = {k: [x[k] for x in s0] for k in ('c2st', 'rocket', 'bill', 'feeder')}; s1 = s0 if new else [x[m] for x in BF[d]]; b[m].update({k: [x[k] for x in s1] for k in ('auc8', 'corr_step')})
D['matched'] = {d: {m: {c: {k: [x[m][c][k] for x in q] for k in ('c2st', 'rocket')} for c in ('raw', 'proj')} for m in q[0]} for d in DS for q in [[J(f'{B}/matched_{d}_{s}.json') for s in range(3)]]}
D['copy'] = {d: [J(f'{A}/copy_{d}_{s}.json') for s in range(3)] for d in DS}; D['share'] = {d: {m: [x['share'][m] for x in SX[d]] for m in REALW} for d in DS}; D['gap_matched'] = np.sort(np.load(f'{SP}/seasonscores_lcl_0.npz')['gap|hotdeck']).tolist()
D['size'] = J(f'{A}/size_lcl_0.json'); D['noise'] = [J(p) for p in sorted(glob.glob(f'{B}/noise_lcl_?.json'))]; D['coarse'] = {q: [J(f'{B}/coarse_{q}_lcl_0.json')[q]] for q in ('1', '5', '10')}; D['coarseT'] = J(f'{B}/coarseT_all_lcl_0.json'); D['guide'] = {k: v for w in ('0', '0.6') for k, v in J(f'{B}/guide_{w}_lcl_0.json').items()}
from sklearn.metrics import roc_auc_score
bs = {}                                                                      # classifiers for single homes: difference to Sudoku Flow, intervals over the 24 groups of homes
rng = np.random.default_rng(0)
for d in DS:
    S = [{**{k: v for k, v in np.load(f'{SP}/scores_{d}_{s}.npz').items() if not k.startswith(('hotdeck', 'pcfm'))}, **{k: v for k, v in np.load(f'{SP}/seasonscores_{d}_{s}.npz').items()}, **{k: v for k, v in np.load(f'{SP}/cflowscores_{d}_{s}.npz').items()}} for s in range(3)]; tot = len(S[0]['ours|c2st']) // 2; n = tot // 32; hg = np.arange(n) % 24
    idx = [np.concatenate([np.arange(g * 32, g * 32 + 32) for g in np.where(hg == h)[0]]) for h in range(24)]; y = np.r_[np.ones(tot), np.zeros(tot)]
    def auc(sc, H): return np.mean([roc_auc_score(y[q], sc[q]) for par in (0, 1) for q in [np.concatenate([np.r_[idx[h], idx[h] + tot] for h in H if h % 2 == par])]])
    DR = [np.r_[rng.integers(0, 12, 12) * 2, rng.integers(0, 12, 12) * 2 + 1] for _ in range(300)]
    for k in ('c2st', 'rocket'):
        A0 = np.array([[auc(q[f'ours|{k}'], H) for H in DR] for q in S]).mean(0); bs[f'{d}|ours|{k}'] = [float(np.mean([auc(q[f'ours|{k}'], range(24)) for q in S])), *np.quantile(A0, [.025, .975]).tolist()]
        for m, m_ in (('hotdeck', 'hotdeck'), ('joint', 'joint'), ('energydiff', 'energydiff+P'), ('smartmeterfm', 'smartmeterfm+P'), ('pcfm', 'cflow')):
            A1 = np.array([[auc(q[f'{m_}|{k}'], H) for H in DR] for q in S]).mean(0); bs[f'{d}|{m}|{k}'] = [float(np.mean([auc(q[f'{m_}|{k}'], range(24)) - auc(q[f'ours|{k}'], range(24)) for q in S])), *np.quantile(A1 - A0, [.025, .975]).tolist()]
D['boot'] = bs; gs = {}
for d in DS:                                                                 # classifier for eight homes: the same
    fs_ = [(f'{SP}/gscores_{d}_{s}.npz', f'{SP}/seasonscores_{d}_{s}.npz') for s in range(3)]
    S = []
    for fg, fs in fs_: g_, s_ = np.load(fg), np.load(fs); gid = g_['gid']; S.append(dict(ours=g_['ours'], energydiff=g_['energydiff+P'], smartmeterfm=g_['smartmeterfm+P'], hotdeck=s_['hotdeck|g'], joint=s_['joint|g'], pcfm=g_['cflow']))
    tot = len(gid); hg = gid % 24; y = np.r_[np.ones(tot), np.zeros(tot)]; ix = [np.where(hg == h)[0] for h in range(24)]; rg = np.random.default_rng(0)
    def ga(v, H): return np.mean([roc_auc_score(y[q], v[q]) for par in (0, 1) for q in [np.concatenate([np.r_[ix[h], ix[h] + tot] for h in H if h % 2 == par])]])
    DR = [np.r_[rg.integers(0, 12, 12) * 2, rg.integers(0, 12, 12) * 2 + 1] for _ in range(300)]; B0 = {m: np.array([[ga(q[m], H) for H in DR] for q in S]).mean(0) for m in S[0]}; F0_ = {m: float(np.mean([ga(q[m], range(24)) for q in S])) for m in S[0]}
    gs[f'{d}|ours'] = [F0_['ours'], *np.quantile(B0['ours'], [.025, .975]).tolist()]
    for m in S[0]:
        if m != 'ours': gs[f'{d}|{m}'] = [F0_[m] - F0_['ours'], *np.quantile(B0[m] - B0['ours'], [.025, .975]).tolist()]
D['gboot8'] = gs
GF, GV, GL = {}, {}, {}; FG = J(f'{B}/fullgrid.json')                         # planning study: growth factor and vehicles from all half hours of the week
for s in range(3):
    for pt in 'abcde':
        for m, e in J(f'{B}/growth_{pt}_{s}.json').items():
            if not isinstance(e, dict) or (pt == 'a' and m in REALW) or (pt == 'e' and m == 'cflow'): continue
            g = FG['indep|0' if m == 'indep' else f'{m}|{s}']; m = {'cflow': 'pcfm', 'ours2': 'ours'}.get(m, m)
            for T_, v in ((GF, g['growth']), (GV, g['ev']), (GL, e['low2'])): T_.setdefault(m, []).append(v)
GF['real'], GV['real'], GL['real'] = FG['real|0']['growth'], FG['real|0']['ev'], J(f'{B}/growth_a_0.json')['real2']; D['growth'], D['vehicles'], D['low2'] = GF, GV, GL
rg = np.random.default_rng(0); gh = np.arange(39) % 13; ix = [np.where(gh == h)[0] for h in range(13)]; BS = [np.concatenate([ix[h] for h in rg.integers(0, 13, 13)]) for _ in range(2000)]; r_, v_ = np.array(GF['real']), np.array(GV['real']); D['plan'] = {}
ci = lambda x: [float(x.mean()), *np.quantile([x[b].mean() for b in BS], [.025, .975]).tolist()]
for m in GF:
    if m == 'real': continue
    e = np.array(GF[m]) / r_ - 1; v = np.array(GV[m]) - v_; w = np.array(GL[m]) - np.array(GL['real']); D['plan'][m] = dict(bias=ci(100 * e.mean(0)), abs=ci(100 * np.abs(e).mean(0)), vbias=ci(v.mean(0)), vabs=ci(np.abs(v).mean(0)), low2=ci(np.abs(w).mean(0)), n=len(e))
D['plan']['real'] = dict(vehicles=[float(v_.mean()), float(v_.min()), float(v_.max())], growth=[float(np.median(r_)), float(r_.min()), float(r_.max())])
for st in ('month', 'multi', 'div', 'ctx', 'mixnoise', 'mia2'): D[st] = {d: q for d in DS if (q := X_(st, d))}
for st in ('pooled', 'other', 'altcorr', 'attack', 'misc', 'gmany'): D[st] = {d: q for d in DS if (q := Y_(st, d))}
D['nc'] = {d: Y_('nctrain', d) for d in ('goi', 'heat')}; D['gcoarse'] = J(f'{B}/y_gcoarse_lcl_0.json'); D['oguide'] = J(f'{B}/y_oguidew6_lcl_0.json'); D['size8'] = {str(n): J(f'{B}/y_size2{n}_lcl_0.json') for n in (8, 128)}; D['cguide'] = {k: J(f'{B}/y_cguide{t}_lcl_0.json') for k, t in (('0', 'w0'), ('0.6', 'w6'))}; D['zip'] = {}
for x in Y_('zipc', 'goi') + Y_('zipf', 'goi'):
    for m, e in x.items():
        if isinstance(e, dict): D['zip'].setdefault('pcfm' if m == 'cflow' else m, []).append(e)
        else: D['zip'][m] = e
with open(f'{HERE}/data.json', 'w') as f: json.dump(D, f)
print('data.json written')
