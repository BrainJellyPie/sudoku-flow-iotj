"""GoiEner (Spain, hourly electricity, 2019). Output: integer Wh [homes, weeks, 168]; weeks with a clock change are removed."""
import zstandard,tarfile,io,numpy as np,pandas as pd,sys,csv
S=np.datetime64('2019-01-07T00');nw=48;n=nw*168;meta=pd.read_csv('../data/goi_meta.csv');print(meta.columns.tolist())
out=[];ids=[];c=0;why={}
def it():
    r=zstandard.ZstdDecompressor().stream_reader(open('../data/goi_pre.tzst','rb'));t=tarfile.open(fileobj=r,mode='r|')
    for m in t:
        if m.isfile():yield m.name,t.extractfile(m).read()
c=0
for nm,b in it():
    c+=1
    if c%4000==0:print(c,len(out),why,flush=True)
    i=b.find(b'2019-01-06');j=b.find(b'2019-12-10')
    if i<0 or j<0:why['span']=why.get('span',0)+1;continue
    L=b[i:j].decode().split('\n')[:-1];v=np.full(n,np.nan);im=0
    for l in L:
        a,k,q=l.split(',');o=(int(a[8:10])-0);
        h=(np.datetime64(a[:10]+'T'+a[11:13])-S).astype(int)-1        # stamps mark the end of the hour
        if 0<=h<n:v[h]=float(k) if k else np.nan;im+=q.strip()!='0'
    if np.isnan(v).sum()>2:why['gap']=why.get('gap',0)+1;continue
    if im>.01*n:why['imputed']=why.get('imputed',0)+1;continue
    v=pd.Series(v).interpolate(limit_direction='both').values
    if not(.05<v.mean()<3) or (v==0).mean()>.02 or v.max()>20:why['range']=why.get('range',0)+1;continue
    out.append(np.rint(v*1000).astype(np.int32));ids.append(nm.split('/')[-1][:-4])
W=np.stack(out).reshape(len(out),nw,168);print(W.shape,why)
bad=[k for k in range(nw) if any(np.datetime64('2019-01-07')+7*k<=d<np.datetime64('2019-01-07')+7*k+7 for d in(np.datetime64('2019-03-31'),np.datetime64('2019-10-27')))];print('clock-change weeks',bad)
keep=np.setdiff1d(np.arange(nw),bad);W=W[:,keep];np.savez('../data/goi_all.npz',W=W,ids=np.array(ids),wk=keep)
