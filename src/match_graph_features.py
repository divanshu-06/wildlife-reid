"""Build two-covariance linear metrics and geometry candidates for open-set trials."""
import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import linalg, sparse
from sklearn.preprocessing import normalize

from dataset import Catalogue, make_episode
from harder_splits import get_trial, design, two_cohorts
from retrieval import unit, rowsoft, top_indices
from sift_episodes import pair_codes
from sift_pairs import make_cache
from sift_store import SiftStore


@dataclass
class GraphEpisode:
    species: str
    rows: np.ndarray
    gallery: np.ndarray
    labels: np.ndarray
    reference_class: np.ndarray
    support: np.ndarray
    static_names: list
    static: np.ndarray
    sources: np.ndarray
    dest: np.ndarray
    edge: np.ndarray
    edge_names: list
    target: np.ndarray


def training_recipes(data, pool):
    batches = []
    for i, (seed, unknown, known) in enumerate([(3961,.08,.24),(7283,.18,.29),(599,.11,.34)]):
        batches.append((f"random{i}", *make_episode(data,pool,seed,unknown,known)))
    for i,seed in enumerate([4187, 7001, 9613]):
        g, ordinary, few = two_cohorts(data,pool,seed)
        batches.append((f"mixed{i}",g,np.sort(np.r_[ordinary,few])))
    return batches


class SpeciesSpace:
    """Unlabelled transformations fitted inside the outer gallery."""
    def __init__(self, data, gallery, species, visual):
        self.species = species
        ids = np.flatnonzero(data.sp == species)
        self.index = np.full(len(data.meta), -1, np.int32)
        self.index[ids] = np.arange(len(ids))
        train = self.index[gallery[data.sp[gallery]==species]]
        raw = data.x[ids]
        self.raw = unit(raw)
        transformed = unit(np.arcsinh(raw))
        transformed -= transformed[train].mean(0)
        views = data.view[ids]
        for v in np.unique(views[train]):
            group = train[views[train]==v]
            if v != "missing":
                transformed[views==v] -= .4 * len(group)/(len(group)+12) * transformed[group].mean(0)
        self.power = unit(transformed)
        fit = self.power[train]
        cov = fit.T @ fit
        ev, axes = linalg.eigh(cov,driver="evd",check_finite=False)
        dim = min(288,len(train)-1)
        self.projected = (self.power @ axes[:,-dim:]) / np.maximum(ev[-dim:],.035)**.18
        self.asm = np.load(visual/f"{species}_asmk.npy",mmap_mode="r")
        self.bow = np.load(visual/f"{species}_bow.npy",mmap_mode="r")


def linear_metric(z, y, n):
    """Shrinkage two-covariance predictive scores with identity-balanced within scatter."""
    ng = len(y)
    nc = len(n)
    d = z.shape[1]
    one = np.eye(nc,dtype=np.float32)[y]
    centers = (one.T @ z[:ng]) / n[:,None]
    residual = z[:ng] - centers[y]
    weight = n[y]**(-.55)
    denom = np.sum((n-1)*n**(-.55))
    scatter = (residual.T @ (residual * weight[:,None])) / max(1.,denom)
    ridge = max(1e-7,float(np.trace(scatter)/d) * .55)
    scatter.flat[::d+1] += ridge
    # Regularize between-identity variation for small catalogues.
    mass = n/(n+3.)
    origin = np.average(centers,axis=0,weights=mass).astype(np.float32)
    lower = linalg.cholesky(scatter,lower=True,check_finite=False)
    whiten = linalg.solve_triangular(lower,(z-origin).T,lower=True,check_finite=False).T
    m = (one.T @ whiten[:ng]) / n[:,None]
    covariance = m.T @ (m*mass[:,None]) / mass.sum()
    eigen, axes = linalg.eigh(covariance,driver="evd",check_finite=False)
    b = np.maximum(eigen-.65*np.average(1/n,weights=mass),.015).astype(np.float32)
    s = np.ascontiguousarray(whiten @ axes,dtype=np.float32)
    length = np.sqrt(np.maximum(np.mean(s*s/(1+b),axis=1),1e-6))
    s /= length[:,None]**.7
    metric = unit(s*np.sqrt(b/(1+b)))
    k = b/(1+2*b)
    penalty = .5*np.sum(s*s*(b*b/((1+2*b)*(1+b))),axis=1)
    m = (one.T @ s[:ng]) / n[:,None]
    shrink = n[:,None]*b/(1+n[:,None]*b)
    pred_mean = m*shrink
    variance = 1+b/(1+n[:,None]*b)
    q = s[ng:]
    class_score = ((q @ (pred_mean/variance).T) +
        .5*q**2 @ (1/(1+b)-1/variance).T -
        .5*np.sum(pred_mean**2/variance+np.log(variance/(1+b)),axis=1)) / d
    return metric,s,k,penalty,class_score.astype(np.float32)


def local_graph(space, ix, metric):
    """Union of KNN graphs in global-feature and local-descriptor spaces."""
    n = len(ix)
    k, kv = min(18,n-1), min(9,n-1)
    all_cols, all_values = [],[]
    local_scale = np.zeros((n,2),np.float32)
    raw, power = space.raw[ix], space.power[ix]
    for start in range(0,n,192):
        sl = slice(start,min(start+192,n))
        ids = np.arange(n)[sl]
        blend = .38*(raw[sl]@raw.T) + .18*(power[sl]@power.T) + .44*(metric[sl]@metric.T)
        visual = np.asarray(space.asm[np.ix_(ix[sl],ix)])
        j = np.arange(len(ids))
        blend[j,ids] = -3.
        visual[j,ids] = -3.
        neigh = top_indices(blend,k)
        vis = top_indices(visual,kv)
        v = np.take_along_axis(blend,neigh,axis=1)
        a = np.take_along_axis(visual,vis,axis=1)
        # A visual edge only contributes appreciably when SIFT descriptors agree.
        trust = np.clip((np.log1p(150*a[:,0])-.35)/4,0,.48)[:,None]
        weight = np.column_stack([(1-trust)*rowsoft(v,.062),trust*rowsoft(np.log1p(150*np.maximum(a,0)),.42)])
        all_cols.append(np.column_stack([neigh,vis]))
        all_values.append(weight)
        local_scale[sl] = np.column_stack([v[:,-1],a[:,-1]])
    cols = np.vstack(all_cols)
    adj = sparse.csr_matrix((np.vstack(all_values).ravel(),cols.ravel(),np.arange(0,(n+1)*(k+kv),k+kv)),shape=(n,n))
    smooth = .28*sparse.eye(n,dtype=np.float32,format="csr") + .53*adj + .19*(adj@adj)
    return normalize(smooth,norm="l2",copy=False), local_scale


def make_episode_graph(data, space, gallery, query):
    sp = space.species
    g = gallery[data.sp[gallery]==sp]
    q = query[data.sp[query]==sp]
    real = np.r_[g,q]
    ix = space.index[real]
    ng,nq = len(g),len(q)
    labels,y,n = np.unique(data.y[g],return_inverse=True,return_counts=True)
    counts = n.astype(np.float32)
    metric,z,k,penalty,proto = linear_metric(space.projected[ix],y,counts)
    graph, scale = local_graph(space,ix,metric)
    cols_order = np.argsort(y,kind="stable")
    starts = np.r_[0,np.cumsum(n)[:-1]]
    def pool(sim):
        return np.maximum.reduceat(np.ascontiguousarray(sim[:,:ng][:,cols_order]),starts,axis=1)
    raw = space.raw[ix[ng:]] @ space.raw[ix].T
    trans = space.power[ix[ng:]] @ space.power[ix].T
    mcos = metric[ng:] @ metric.T
    llr = ((z[ng:]*k)@z.T-penalty[ng:,None]-penalty[None,:])/z.shape[1]
    asmk = np.array(space.asm[np.ix_(ix[ng:],ix)])
    bow = np.array(space.bow[np.ix_(ix[ng:],ix)])
    ctx = (graph[ng:] @ graph.T).toarray()
    blend = .38*raw+.18*trans+.44*mcos
    scored = {"raw":raw, "power":trans, "metric":mcos, "llr":llr,
              "asmk":asmk, "bow":bow, "context":ctx, "blend":blend}
    for a in scored.values():
        a[np.arange(nq),ng+np.arange(nq)] = -10.
    stats = {name:pool(mat) for name,mat in scored.items()}
    stats["predictive"] = proto
    proto_metric = np.eye(len(labels),dtype=np.float32)[y].T @ metric[:ng]
    stats["center"] = metric[ng:] @ unit(proto_metric).T
    stats["view_count"] = np.log1p(np.stack([np.bincount(y[data.view[g]==v],minlength=len(labels))
                        for v in np.unique(data.view[q])])[np.searchsorted(np.unique(data.view[q]),data.view[q])]).astype(np.float32)
    # Compare each query to several independent lists of gallery and query neighbours.
    src_chunks,dest_chunks = [],[]
    for lo,hi,by in [(0,ng,{"blend":26,"llr":14,"asmk":26,"bow":6,"context":14}),
                     (ng,ng+nq,{"blend":12,"llr":6,"asmk":14,"context":8})]:
        chosen = []
        for name,count in by.items():
            mat = scored[name][:,lo:hi]
            if name in ["asmk","bow"]:
                good = np.max(mat,axis=1)>0
                mat = np.where(good[:,None],mat,blend[:,lo:hi])
            chosen.append(lo+top_indices(mat,min(count,hi-lo-(lo>0))))
        if lo==0:
            # The closest reference of each high-likelihood class gets a geometric check.
            candidates = top_indices(proto,min(9,len(labels)))
            ref = np.empty_like(candidates)
            for cid in np.unique(candidates):
                rows,slots = np.where(candidates==cid)
                available = np.flatnonzero(y==cid)
                best = blend[np.ix_(rows,available)].argmax(1)
                ref[rows,slots] = available[best]
            chosen.append(ref)
        choices = np.column_stack(chosen)
        keys = np.unique((np.arange(nq)[:,None]*(ng+nq)+choices).ravel())
        src,dst = np.divmod(keys,ng+nq)
        src_chunks.append(src.astype(np.int32))
        dest_chunks.append(dst.astype(np.int32))
    src,dst = np.concatenate(src_chunks),np.concatenate(dest_chunks)
    is_query = dst>=ng
    edge = {}
    for name,mat in scored.items():
        val = mat[src,dst]
        if name=="asmk":
            val = np.log1p(150*np.maximum(0,val))
        edge[name] = val
        for lo,hi,mask in [(0,ng,~is_query),(ng,ng+nq,is_query)]:
            small = mat[:,lo:hi]
            best = np.max(small,axis=1)
            r = min(8,hi-lo-(lo>0))
            kth = np.partition(small,hi-lo-r,axis=1)[:,hi-lo-r]
            for label,ref in [("gap",best),("density",kth)]:
                key = name+"_"+label
                if key not in edge:
                    edge[key]=np.zeros(len(src),np.float32)
                comp=ref[src[mask]]
                if name=="asmk":
                    comp=np.log1p(150*np.maximum(0,comp))
                edge[key][mask]=val[mask]-comp
    edge["endpoint_density"]=blend[src,dst]-scale[dst,0]
    edge["endpoint_visual"]=edge["asmk"]-np.log1p(150*np.maximum(0,scale[dst,1]))
    edge["same_view"]=(data.view[q[src]]==data.view[real[dst]]) & (data.view[q[src]]!="missing")
    edge["both_lateral"]=np.isin(data.view[q[src]],["left","right"]) & np.isin(data.view[real[dst]],["left","right"])
    edge["query_edge"]=is_query
    edge["leopard"]=np.full(len(src),sp=="leopard")
    truth = np.searchsorted(labels,data.y[q])
    truth = np.where(np.isin(data.y[q],labels),truth,-1)
    return GraphEpisode(sp,q,g,labels,y.astype(np.int32),counts,list(stats),
                        np.stack(list(stats.values()),axis=-1).astype(np.float16),
                        src,dst,np.column_stack(list(edge.values())).astype(np.float16),list(edge),truth)


def build_stage(data, store, old, cache, stage, workers, features_only=False):
    folder = cache / stage / "graph"
    folder.mkdir(parents=True,exist_ok=True)
    gallery, cohorts = get_trial(data,stage)
    batches = training_recipes(data,gallery) + [(name,gallery,q) for name,q in cohorts.items()]
    keys=[]
    for sp in sorted(set(data.sp)):
        space = SpeciesSpace(data,gallery,sp,Path(old)/"visual" if not (cache/"visual").is_dir() else cache/"visual")
        for name,g,q in batches:
            path=folder/f"{name}_{sp}.pkl"
            if not path.exists():
                ep=make_episode_graph(data,space,g,q)
                with path.open("wb") as f:
                    pickle.dump(ep,f,protocol=5)
            else:
                with path.open("rb") as f:
                    ep=pickle.load(f)
            ends=np.r_[ep.gallery,ep.rows][ep.dest]
            keys.append(pair_codes(ep.rows[ep.sources],ends,len(data.meta)))
            print(stage,name,sp,len(ep.rows),len(ends),flush=True)
    pairfile=folder/"geometry_pairs.npy"
    np.save(pairfile,np.unique(np.concatenate(keys)))
    if not features_only:
        make_cache(store,old/"pairs",pairfile,workers)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["data","old","cache","stage"]:
        p.add_argument("--"+name,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--features-only",action="store_true")
    a=p.parse_args()
    old=Path(a.old)
    # Import by module name so that stored dataclasses also load from other entry points.
    from match_graph_features import build_stage as build
    build(Catalogue(a.data),SiftStore(old/"store"),old,Path(a.cache),a.stage,a.workers,a.features_only)
