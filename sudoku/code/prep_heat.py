"""Danish smart heat meters (Aalborg, hourly). Heating-season weeks only; unit 0.01 kWh. Output [homes, weeks, 168]."""
import numpy as np,pandas as pd,glob,sys
from concurrent.futures import ProcessPoolExecutor
D=lambda s:np.datetime64(s)
SE=[('2018-01-08','2018-03-19'),('2018-11-05','2019-03-25'),('2019-11-04','2020-03-23'),('2020-11-02','2020-12-28')]
wk=np.concatenate([np.arange(D(a),D(b),np.timedelta64(7,'D')) for a,b in SE]);h0=D('2018-01-01T00');N=(D('2021-01-02T00')-h0).astype(int)
def f(p):
    d=pd.read_csv(p,usecols=['time_rounded','energy_heat_kwh']);t=(np.array(d.time_rounded.str.slice(0,13).tolist(),dtype='datetime64[h]')-h0).astype(int)+1   # UTC to standard local time
    r=np.full(N,np.nan);k=(t>=0)&(t<N);r[t[k]]=d.energy_heat_kwh.values[k];o=(wk-D('2018-01-01')).astype(int)*24
    x=np.stack([np.diff(r[a:a+169]) for a in o]);return p,x
if __name__=='__main__':
    P=sorted(glob.glob('../data/heat/*.csv'));out=[];why={}
    with ProcessPoolExecutor(2) as ex:
        for p,x in ex.map(f,P,chunksize=20):
            if not np.isfinite(x).all():why['gap']=why.get('gap',0)+1;continue
            if (x<-1e-6).any():why['neg']=why.get('neg',0)+1;continue
            if x.mean()<.2 or (x<.005).mean()>.1 or x.max()>60:why['range']=why.get('range',0)+1;continue
            out.append(np.rint(np.maximum(x,0)*100).astype(np.int32))
    W=np.stack(out);print(W.shape,why,W.mean()/100,(W==0).mean());np.savez('../data/heat_all.npz',W=W,wk=wk)
