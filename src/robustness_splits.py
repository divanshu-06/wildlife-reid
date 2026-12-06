"""Fixed validation panels for comparing a challenger with the public 0.88331 entry."""
import numpy as np
from episodes import splits
from harder_splits import design
from retrieval import unit


def robust_split(data):
    rng = np.random.default_rng(80421373)
    previous = design(data)
    protected = previous["develop"][0]
    protected_ids = set(data.y[protected])
    old_queries = [rows for stage, (_, cohorts) in previous.items() if stage != "test"
                   for rows in cohorts.values()]
    old_queries.extend(query for stage, (_, query) in splits(data).items() if stage != "final")
    scored = np.unique(np.concatenate(old_queries))
    fresh = np.setdiff1d(data.train_ix, np.r_[protected, scored])
    gallery = []
    panels = {name: [] for name in ["selection","ordinary","shifted","untouched"]}
    for species in sorted(set(data.sp)):
        all_rows = data.train_ix[data.sp[data.train_ix] == species]
        labels, counts = np.unique(data.y[all_rows],return_counts=True)
        bins = np.digitize(counts,[2,4,8,16,40,100])
        # Oversample for the image-disjoint panel only from identities with multiple fresh rows.
        fresh_labels, fresh_n = np.unique(data.y[fresh[data.sp[fresh]==species]],return_counts=True)
        reserved = set()
        for protected_status in [False,True]:
            pool = [x for x,n in zip(fresh_labels,fresh_n) if n>=2 and ((x in protected_ids)==protected_status)]
            count = int(np.ceil(.68*len(pool)))
            reserved.update(rng.choice(pool,count,replace=False))
        assignments = {k:"untouched" for k in reserved}
        for band in np.unique(bins):
            for protected_status in [False,True]:
                group = [k for k in labels[bins==band] if k not in reserved and ((k in protected_ids)==protected_status)]
                offset=int(rng.integers(3))
                for j,k in enumerate(rng.permutation(group)):
                    assignments[k]=["selection","ordinary","shifted"][(j+offset)%3]
        # Unknowns must never enter the global-vocabulary training pool.
        unknown=set()
        for name in panels:
            for band in np.unique(bins):
                possible=[k for k in labels[bins==band] if assignments[k]==name and k not in protected_ids]
                if not possible:
                    continue
                rate=.58 if name=="untouched" else .57
                k=int(np.floor(len(possible)*rate+rng.random()))
                unknown.update(rng.choice(possible,k,replace=False))
        for label in labels:
            name=assignments[label]
            members=rng.permutation(all_rows[data.y[all_rows]==label])
            allowed=np.setdiff1d(members,protected)
            if name=="untouched":
                allowed=np.intersect1d(allowed,fresh)
            allowed=rng.permutation(allowed)
            if label in unknown:
                cap=16 if name=="untouched" else (18 if name=="shifted" else 30)
                panels[name].extend(allowed[:cap])
                continue
            if len(members)==1 or not len(allowed):
                gallery.extend(members)
                continue
            hard=name=="shifted" or (name=="selection" and rng.random()<.48)
            count=min(len(members)-1,len(allowed),max(1,round((.38 if hard else .26)*len(members))),
                      10 if hard else 32)
            if name=="untouched":
                count=min(len(allowed),len(members)-1,20)
            if hard and count>0:
                # Concentrate queries in one view. Prefer a visually coherent encounter within that view.
                z=unit(data.x[allowed])
                same=(data.view[allowed]==data.view[allowed[0]]) & (data.view[allowed]!="missing")
                order=np.argsort(-(z@z[0]+.32*same),kind="stable")
                held=allowed[order[:count]]
            else:
                held=allowed[:count]
            refs=np.setdiff1d(members,held)
            if hard and len(held):
                near=(unit(data.x[refs])@unit(data.x[held]).T).max(1)
                must=np.isin(refs,protected)
                eligible=np.flatnonzero(~must & (near<.84))
                cap=int(rng.choice([2,3,5,8]))
                kept=np.r_[np.flatnonzero(must),rng.permutation(eligible)[:max(0,cap-int(must.sum()))]]
                if len(kept)==0:
                    kept=np.array([near.argmin()])
                refs=refs[kept]
            gallery.extend(refs)
            panels[name].extend(held)
    g=np.sort(np.asarray(gallery,dtype=np.int64))
    qs={k:np.sort(np.asarray(v,dtype=np.int64)) for k,v in panels.items()}
    assert np.isin(protected,g).all()
    union=np.concatenate(list(qs.values()))
    assert not np.intersect1d(g,union).size and len(np.unique(union))==len(union)
    assert not np.intersect1d(qs["untouched"],scored).size
    sets=[set(data.y[v]) for v in qs.values()]
    assert all(not a.intersection(b) for i,a in enumerate(sets) for b in sets[i+1:])
    return g,qs
