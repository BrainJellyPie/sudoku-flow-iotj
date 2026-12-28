"""Numerical checks of the chart, the decoder and the integer rounding on real London neighbourhoods."""
import time,torch,numpy as np
from core import *
D=Data('lcl');rng=np.random.default_rng(0);G=D.groups(D.te,D.wte,32,6,0);print('mu,sd',D.mu,D.sd,'K',D.K)
for g in G:
    W=D.W[g[0],g[1]].astype(np.int64);Ri=np.stack([W[:,D.bl==k].sum(1) for k in range(D.K)],1);Ci=W.sum(0)
    X=torch.tensor(np.maximum(W,2)*D.unit);R,C=margins(X,D.B.double());Om=encode(X,D.B.double(),.002)
    A,e=decode(Om,R,C,D.B,it=5000,tol=1e-13,info=True)
    rt=((A-X).abs()/X).max().item()                                            # chart followed by decoder is the identity
    Om2=center(torch.randn(32,336,dtype=torch.float64),D.B.double());A2,e2=decode(Om2,R,C,D.B,it=5000,tol=1e-13,info=True)
    rt2=(encode(A2,D.B.double(),0)-Om2).abs().max().item()                      # decoder followed by chart is the identity
    # Pythagorean identity of the I-projection, X against an arbitrary positive table Y
    KL=lambda P,Q:(P*torch.log(P/Q)-P+Q).sum().item();Y=torch.exp(torch.randn(32,336,dtype=torch.float64)-1);PY=sinkhorn(torch.log(Y),R,C,D.B,it=5000,tol=1e-14)
    t=time.time();Z,bad=release(Om2,Ri,Ci,D.bl,D.unit,rng,D.B);dt=time.time()-t
    ok=all((Z[:,D.bl==k].sum(1)==Ri[:,k]).all() for k in range(D.K)) and (Z.sum(0)==Ci).all()
    print(f'round trip {rt:.1e} {rt2:.1e} iters {len(e)} {len(e2)} | KL(X,Y)={KL(X,Y):.6f} KL(X,PY)+KL(PY,Y)={KL(X,PY)+KL(PY,Y):.6f} | integer margins exact {ok} min {Z.min()} repaired {bad} {dt:.2f}s')
# unbiasedness of the rounding
A=decode(Om2,torch.tensor(Ri*D.unit),torch.tensor(Ci*D.unit),D.B,it=5000,tol=1e-13).numpy()/D.unit;S=np.zeros_like(A);n=300
for _ in range(n):S+=controlled_round(A,D.bl,rng)
z=(S/n-A)/np.sqrt(np.maximum((A%1)*(1-A%1),1e-3)/n);print('rounding bias z-score mean %.3f sd %.3f max|Z-A| ok'%(z.mean(),z.std()))
