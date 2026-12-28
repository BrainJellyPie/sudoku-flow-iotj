"""London (Low Carbon London, half-hourly electricity). Output: integer Wh array [homes, 48 weeks, 336] and the split of the homes."""
import pyarrow.parquet as pq,numpy as np,pandas as pd
S=pd.Timestamp('2013-01-07');n=48*7*48
def load(p):
    t=pq.read_table(p).to_pandas();out=[]
    for s,x in zip(t.start,t.target):
        d,h=s.split(' ');st=pd.Timestamp(d+' '+h.replace('-',':'));o=int(round((S-st).total_seconds()/1800))
        if o<0 or o+n>len(x):continue
        y=np.asarray(x[o:o+n],np.float32)
        if np.isfinite(y).all() and (y>=0).all() and y.mean()>.05 and (y==0).mean()<.02:out.append(y)
    return np.stack(out)
A=load('../data/lcl0.parquet');B=load('../data/lcl1.parquet');H=len(A);p=np.random.default_rng(0).permutation(H);print(A.shape,B.shape)
te=p[1500:2300][:768];rest=np.setdiff1d(np.arange(H),te)
X=np.concatenate([A,B]);W=np.rint(X*1000).astype(np.int32).reshape(len(X),48,336)
q=np.random.default_rng(1).permutation(len(B))+H;va=q[:256];tr=np.r_[rest,q[256:]]
print('max rounding gap Wh',np.abs(X*1000-W.reshape(len(X),-1)).max(),'homes',len(X),'train',len(tr),'val',len(va),'test',len(te))
np.savez('../data/lcl.npz',W=W,tr=tr,va=va,te=te,unit=.001,floor=.002,wk_tr=np.arange(40),wk_te=np.arange(40,48))
