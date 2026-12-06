"""Generate nested, open-set trials using competition training identities only."""
import numpy as np
from retrieval import unit

# These seeds define new split assignments. The confirmation gallery encloses development.
CONFIRM_SEED = 867103
DEVELOP_SEED = 294671


def two_cohorts(data, pool, seed):
    """Disjoint query identities, shared gallery, and two different encounter regimes."""
    rng = np.random.default_rng(seed)
    gallery, ordinary, sparse = [], [], []
    for species in sorted(set(data.sp[pool])):
        available = pool[data.sp[pool] == species]
        labels, counts = np.unique(data.y[available], return_counts=True)
        bands = np.digitize(counts, [2, 4, 8, 16, 40, 100])
        for band in np.unique(bands):
            members = rng.permutation(labels[bands == band])
            for side, group in enumerate([members[::2], members[1::2]]):
                novel_count = int(np.floor(.13 * len(group) + rng.random()))
                for j, identity in enumerate(group):
                    rows = rng.permutation(available[data.y[available] == identity])
                    n = len(rows)
                    target = ordinary if side == 0 else sparse
                    if j < novel_count:
                        # Discard excess sightings of withheld animals, leaving no gallery samples.
                        cap = 22 if side == 0 else int(rng.integers(3, 12))
                        target.extend(rows[:cap])
                    elif n == 1:
                        gallery.extend(rows)
                    elif side == 0:
                        count = min(n - 1, int(np.floor(.26 * n + rng.random())))
                        gallery.extend(rows[count:])
                        target.extend(rows[:count])
                    else:
                        keep = min(n - 1, int(rng.choice([1, 2, 3, 4], p=[.32,.30,.20,.18])))
                        x = unit(data.x[rows])
                        order = np.argsort(-(x @ x[0]), kind="stable")
                        gallery.extend(rows[order[:keep]])
                        # Sample harder views from the farther half, up to 14 per animal.
                        tail = order[max(keep, n // 2):]
                        target.extend(rng.choice(rows[tail], min(len(tail), 14), replace=False))
    return tuple(np.asarray(sorted(v), dtype=np.int64) for v in (gallery, ordinary, sparse))


def encounter_panel(data, protected, eligible):
    """A larger gallery with fresh queries and removal of close same-animal gallery shots."""
    rng=np.random.default_rng(450437)
    gallery,query=[],[]
    for sp in sorted(set(data.sp)):
        pool=data.train_ix[data.sp[data.train_ix]==sp]
        labels=np.unique(data.y[eligible[data.sp[eligible]==sp]])
        novel_pool=np.setdiff1d(labels,data.y[protected])
        hidden=set(rng.choice(novel_pool,min(len(novel_pool),max(1,len(novel_pool)//2)),replace=False))
        for identity in np.unique(data.y[pool]):
            all_rows=pool[data.y[pool]==identity]
            avail=rng.permutation(np.intersect1d(all_rows,eligible))
            if not len(avail):
                gallery.extend(all_rows)
                continue
            if identity in hidden:
                query.extend(avail[:16])
                continue
            # Group visually similar sightings into a query encounter using a random anchor.
            vectors=unit(data.x[avail])
            order=np.argsort(-(vectors@vectors[0]),kind="stable")
            take=min(16,len(avail),len(all_rows)-1,max(1,round(.27*len(all_rows))))
            held=avail[order[:take]]
            potential=np.setdiff1d(all_rows,held)
            if not len(held):
                gallery.extend(potential)
                continue
            near=(unit(data.x[potential])@unit(data.x[held]).T).max(1)
            keep=(near<.84)|np.isin(potential,protected)
            if not keep.any():
                keep[near.argmin()]=True
            gallery.extend(potential[keep])
            query.extend(held)
    return np.sort(np.asarray(gallery,dtype=np.int64)),np.sort(np.asarray(query,dtype=np.int64))


def design(data):
    confirm, ordinary, sparse = two_cohorts(data, data.train_ix, CONFIRM_SEED)
    develop, ordinary_dev, sparse_dev = two_cohorts(data, confirm, DEVELOP_SEED)
    eligible=np.setdiff1d(data.train_ix,np.r_[confirm,ordinary,sparse])
    large, encounter=encounter_panel(data,develop,eligible)
    return {"large":(large,{"encounter":encounter}),
            "develop": (develop, {"ordinary": ordinary_dev, "sparse": sparse_dev}),
            "confirm": (confirm, {"ordinary": ordinary, "sparse": sparse}),
            "test": (data.train_ix, {"competition": data.test_ix})}


def get_trial(data,stage):
    if stage=="descriptorcheck":
        from descriptor_check import split
        return split(data)
    if stage=="finalcheck":
        from last_confirmation import split
        return split(data)
    if stage == "fresh":
        from fresh_confirmation import split
        return split(data)
    if stage == "robust":
        from robustness_splits import robust_split
        return robust_split(data)
    return design(data)[stage]
