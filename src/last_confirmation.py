"""Fixed evaluation gallery with mixed encounters and a higher share of new individuals."""
import numpy as np
from robustness_splits import robust_split
from harder_splits import design

def split(d):
    rng=np.random.default_rng(7683149)
    ref=design(d)
    protected=ref['develop'][0]
    selection=np.unique(np.concatenate([*ref['develop'][1].values(),robust_split(d)[1]['selection']]))
    g=[]; allq=[]
    for sp in sorted(set(d.sp)):
        sk=[];su=[]
        for label in np.unique(d.y[d.train_ix[d.sp[d.train_ix]==sp]]):
            rows=np.flatnonzero(d.y==label)
            avail=rng.permutation(np.setdiff1d(rows,np.union1d(protected,selection)))
            if len(avail) and not np.intersect1d(rows,protected).size and rng.random()<.68:
                su.extend(avail[:12]);continue
            n=min(len(avail),len(rows)-1,9,max(1,round(len(rows)*.26)))
            held=avail[:n]
            sk.extend(held);g.extend(np.setdiff1d(rows,held))
        k=min(len(sk),round(len(su)*.65/.35))
        allq.extend(rng.choice(sk,k,replace=False));allq.extend(su)
    g=np.sort(np.array(g,dtype=int));q=np.sort(np.array(allq,dtype=int))
    assert np.isin(protected,g).all() and not np.intersect1d(q,np.r_[g,selection]).size
    return g,{'mixed':q}
