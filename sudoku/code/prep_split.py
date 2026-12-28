"""home-disjoint splits; test weeks come after every training week"""
import numpy as np,pandas as pd
z=np.load('../data/goi_all.npz');W=z['W'];m=pd.read_csv('../data/goi_meta.csv').set_index('user');m=m[~m.index.duplicated()].reindex(z['ids'])
ok=m.cnae.astype(str).str.startswith('98').values&m.self_consumption_type.isna().values;W=W[ok];p=np.random.default_rng(0).permutation(len(W));print('goi homes',len(W))
np.savez('../data/goi.npz',W=W[p[:5024]],te=np.arange(768),va=np.arange(768,1024),tr=np.arange(1024,5024),unit=.001,floor=.002,wk_tr=np.arange(40),wk_te=np.arange(40,46))
z=np.load('../data/heat_all.npz');W=z['W'];p=np.random.default_rng(0).permutation(len(W));W=W[p];print('heat homes',len(W),'test weeks',z['wk'][50:])
np.savez('../data/heat.npz',W=W,te=np.arange(768),va=np.arange(768,1024),tr=np.arange(1024,len(W)),unit=.01,floor=.02,wk_tr=np.arange(50),wk_te=np.arange(50,58))
