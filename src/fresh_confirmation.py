"""Extra fixed-seed simulation created after the reranker and settings were frozen."""
import numpy as np
from harder_splits import design
from robustness_splits import robust_split
from episodes import splits


def split(data):
    rng = np.random.default_rng(902661)
    stages = design(data)
    protected = stages["develop"][0]
    selection = np.concatenate([*stages["develop"][1].values(), robust_split(data)[1]["selection"]])
    eligible = np.setdiff1d(data.train_ix, np.r_[protected,selection])
    gallery, query = [], []
    for sp in sorted(set(data.sp)):
        all_rows = data.train_ix[data.sp[data.train_ix] == sp]
        for label in np.unique(data.y[all_rows]):
            rows = all_rows[data.y[all_rows] == label]
            candidates = rng.permutation(np.intersect1d(rows,eligible))
            if not len(candidates):
                gallery.extend(rows)
                continue
            if not np.intersect1d(rows,protected).size and rng.random() < .40:
                query.extend(candidates[:12])
                continue
            count = min(len(rows)-1,len(candidates),12,int(np.floor(.28*len(rows)+rng.random())))
            held = candidates[:count]
            query.extend(held)
            gallery.extend(np.setdiff1d(rows,held))
    g=np.sort(np.array(gallery,dtype=int)); q=np.sort(np.array(query,dtype=int))
    assert not np.intersect1d(g,q).size and not np.intersect1d(q,selection).size
    assert np.isin(protected,g).all()
    return g,{"mixed":q}


def previously_scored(data):
    old=design(data)
    scored=[z for name,(_,ps) in old.items() if name!="test" for z in ps.values()]
    scored.extend(robust_split(data)[1].values())
    scored.extend(z for name,(_,z) in splits(data).items() if name!="final")
    return np.unique(np.concatenate(scored))
