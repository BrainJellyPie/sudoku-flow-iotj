"""Growth factor and number of vehicles from all 336 half hours of the week, for the stored feeder tables. Writes ../res/fullgrid.json"""
import sys, json, os, time, numpy as np
from multiprocessing import Pool
os.environ['OMP_NUM_THREADS'] = '1'; EXT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MAIN = os.path.join(os.path.dirname(EXT), 'sudoku'); sys.path.insert(0, f'{MAIN}/code')
import grid as GR
zg=np.load(GR.F); Zm,ph=zg['Z'],zg['ph']; LIM=216.2; S=f'{EXT}/samples'; RES=f'{EXT}/res'; n,N,T=39,55,336
re_=np.random.default_rng(4242); NS=10; tt_=np.arange(T)/2; EVP=np.zeros((n,NS,N,T),np.float32); ORD_=np.stack([[re_.permutation(N) for _ in range(NS)] for _ in range(n)])
for g in range(n):
    a_=re_.normal(18,2,(NS,N,7))+24*np.arange(7); e_=a_+10/7.2
    for d_ in range(7): EVP[g]+=np.clip(np.minimum(e_[...,d_,None],tt_+.5)-np.maximum(a_[...,d_,None],tt_),0,.5)*7.2/.5
def vmin(P): return GR.solve(P,Zm,ph).min()
def growth(y):
    lo,hi=.1,12.
    for _ in range(18): m=(lo+hi)/2; v=vmin(y*2*m); lo,hi=(lo,m) if not np.isfinite(v) or v<LIM else (m,hi)
    return (lo+hi)/2
def veh(y,g):
    o=[]
    for j in range(NS):
        E_=EVP[g,j]; od=ORD_[g,j]; lo,hi=0,N+1
        while hi-lo>1:
            m=(lo+hi)//2; P=y*2; P[od[:m]]=P[od[:m]]+E_[od[:m]]; v=vmin(P); lo,hi=(lo,m) if not np.isfinite(v) or v<LIM else (m,hi)
        o.append(lo)
    return float(np.mean(o))
def job(a):
    k,y=a; r=[growth(y[g]) for g in range(n)]; e=[veh(y[g],g) for g in range(n)]; return k,dict(growth=r,ev=e)
if __name__=='__main__':
    W=np.load(f'{MAIN}/data/lcl.npz'); te=W['te']; X=np.stack([W['W'][te[g*55:g*55+55],w] for w in (42,44,46) for g in range(13)])*.001
    J=[('real|0',X)]
    for s in range(3):
        for p in 'abcde':
            z=np.load(f'{S}/feeder_{p}_{s}.npz')
            for k in z.files:
                if (p=='a' and k in('hotdeck','joint')) or (p=='e' and k=='cflow') or (k=='indep' and s>0): continue
                J.append((f'{k}|{s}',z[k]*.001))
    out={}; t0=time.time(); print(len(J),flush=True)
    with Pool(2) as P:
        for k,r in P.imap_unordered(job,J): out[k]=r; json.dump(out,open(f'{RES}/fullgrid.json','w')); print(k,round(time.time()-t0),flush=True)
