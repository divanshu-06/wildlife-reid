"""An open-set challenge for the descriptor-voting method, with genuinely unused photos retained first."""
import numpy as np
from harder_splits import design
from robustness_splits import robust_split
from fresh_confirmation import previously_scored,split as old_split
from last_confirmation import split as prior_check

def split(d):
    ref=design(d);protected=ref["develop"][0]
    exclude=np.unique(np.r_[protected,*ref["develop"][1].values(),robust_split(d)[1]["selection"],prior_check(d)[1]["mixed"],old_split(d)[1]["mixed"]])
    scored=previously_scored(d);rng=np.random.default_rng(53981841)
    g=[];qs=[]
    for sp in ("hyena","leopard"):
        for lab in np.unique(d.y[d.train_ix[d.sp[d.train_ix]==sp]]):
            m=np.flatnonzero(d.y==lab)
            a=rng.permutation(np.setdiff1d(m,exclude))
            a=np.r_[a[~np.isin(a,scored)],a[np.isin(a,scored)]]
            if not len(a):g.extend(m);continue
            if not np.intersect1d(m,protected).size and rng.random()<.45:
                qs.extend(a[:10]);continue
            k=min(len(a),len(m)-1,12,max(1,round(.3*len(m))))
            qs.extend(a[:k]);g.extend(np.setdiff1d(m,a[:k]))
    q=np.sort(np.array(qs,dtype=int));g=np.sort(np.array(g,dtype=int))
    assert not np.intersect1d(q,np.r_[exclude,g]).size and np.isin(protected,g).all()
    return g,{"mixed":q}
