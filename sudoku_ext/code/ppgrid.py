"""Growth factors of the stored feeder tables with the full unbalanced power flow of pandapower. Needs ../res/fullgrid.json, writes ../res/ppgrid.json and ../res/ppgrid_summary.json"""
import sys, json, os, time, numpy as np
from multiprocessing import Pool
os.environ['OMP_NUM_THREADS'] = '1'; EXT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MAIN = os.path.join(os.path.dirname(EXT), 'sudoku'); sys.path.insert(0, f'{MAIN}/code')
import warnings; warnings.filterwarnings('ignore')
import grid as GR
import pandapower as pp, pandapower.networks as pn
zg=np.load(GR.F); Z,ph,bus=zg['Z'],zg['ph'],zg['bus']; net=pn.ieee_european_lv_asymmetric(); net.ext_grid['vm_pu']=1.0; L=net.asymmetric_load; tq=np.tan(np.arccos(.95)); LIM=216.2; S=f'{EXT}/samples'; RES=f'{EXT}/res'
BI=[(bus[i],f"vm_{'abc'[ph[i]]}_pu") for i in range(55)]
def ppv(p):
    A=np.zeros((55,6))
    for k in range(3): w=ph==k; A[w,k]=p[w]/1e3; A[w,3+k]=p[w]/1e3*tq
    L[['p_a_mw','p_b_mw','p_c_mw','q_a_mvar','q_b_mvar','q_c_mvar']]=A; pp.runpp_3ph(net); q=net.res_bus_3ph; return min(q.at[b,c] for b,c in BI)*416/np.sqrt(3)
def job(a):
    k,g,y,g0=a; V=GR.solve(y*2*g0,Z,ph).min(0); o=np.argsort(V); c=[t for t in o[:4] if V[t]<V[o[0]]+.3]; v=[ppv(y[:,t]*2*g0) for t in c]; j=int(np.argmin(v)); t=c[j]; v0=v[j]
    s=(GR.solve(y[:,[t]]*2*g0*1.01,Z,ph).min()-GR.solve(y[:,[t]]*2*g0*.99,Z,ph).min())/(.02*g0); g1=g0-(v0-LIM)/s; v1=ppv(y[:,t]*2*g1); g2=g1-(v1-LIM)/s
    return k,g,g0,float(g2),float(v0-V[t]),float(v1-LIM),len(c)
if __name__=='__main__':
    FG=json.load(open(f'{RES}/fullgrid.json')); W=np.load(f'{MAIN}/data/lcl.npz'); te=W['te']; X=np.stack([W['W'][te[g*55:g*55+55],w] for w in (42,44,46) for g in range(13)])*.001; T_={'real|0':X}
    for s in range(3):
        for p in 'abcde':
            z=np.load(f'{S}/feeder_{p}_{s}.npz')
            for k in z.files:
                if (p=='a' and k in('hotdeck','joint')) or (p=='e' and k=='cflow') or (k=='indep' and s>0): continue
                T_[f'{k}|{s}']=z[k]*.001
    J=[(k,g,y[g],FG[k]['growth'][g]) for k,y in T_.items() for g in range(39)]; print(sorted(T_),len(J),flush=True); R={}; t0=time.time()
    with Pool(2) as P:
        for i,r in enumerate(P.imap_unordered(job,J,chunksize=3)):
            R.setdefault(r[0],{})[r[1]]=r[2:]
            if i%100==0: print(i,round(time.time()-t0),flush=True); json.dump(R,open(f'{RES}/ppgrid.json','w'))
    json.dump(R,open(f'{RES}/ppgrid.json','w')); print('done',round(time.time()-t0))
    # systematic and absolute error of the growth factor with both power flows, intervals over the 13 groups of homes
    col=lambda k,j: np.array([R[k][g][j] for g in range(39)]); rg=np.random.default_rng(0); gh=np.arange(39)%13; ix=[np.where(gh==h)[0] for h in range(13)]; BS=[np.concatenate([ix[h] for h in rg.integers(0,13,13)]) for _ in range(2000)]; ci=lambda x:[float(x.mean()),*np.quantile([x[b].mean() for b in BS],[.025,.975]).tolist()]; O={}
    for j,nm in ((0,'iteration'),(1,'pandapower')):
        rl=col('real|0',j); E={}
        for k in R:
            m=k.split('|')[0].replace('ours2','ours')
            if m!='real': E.setdefault(m,[]).append(col(k,j)/rl-1)
        for m,e in E.items(): e=np.array(e)*100; O.setdefault(m,{})[nm]=dict(mean=ci(e.mean(0)),absolute=float(np.abs(e).mean()),tables=len(e))
    print('largest change of a growth factor (%)',max(np.abs(col(k,1)/col(k,0)-1).max() for k in R)*100); json.dump(O,open(f'{RES}/ppgrid_summary.json','w'),indent=1)
