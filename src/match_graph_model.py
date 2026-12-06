"""Learn image matches out of identity folds and propagate them through the query graph."""
import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dataset import Catalogue
from harder_splits import get_trial, design
from match_graph_features import training_recipes
from retrieval import top_indices
from sift_pairs import PairBank
from sift_store import SiftStore


def edge_examples(data, ep, bank):
    src, dst = ep.sources, ep.dest
    real = np.r_[ep.gallery,ep.rows]
    vals = bank.lookup(ep.rows[src],real[dst])
    cols = [ep.edge.astype(np.float32), vals]
    strength = vals[:,8]+.55*vals[:,10]+.4*vals[:,3]+.3*vals[:,13]
    for sel in [dst<len(ep.gallery),dst>=len(ep.gallery)]:
        group = src[sel]
        peak = np.zeros(len(ep.rows),np.float32)
        np.maximum.at(peak,group,strength[sel])
        cols.append(np.where(sel,strength-peak[src],0.)[:,None])
    return np.column_stack(cols).astype(np.float32), vals


def balanced_ids(labels):
    _,lookup,n=np.unique(labels,return_inverse=True,return_counts=True)
    w=n[lookup].astype(np.float64)**(-.55)
    return .5+.5*w/np.mean(w)


class EdgeLearner:
    def fit(self, x, y, weights, seed):
        rng=np.random.default_rng(seed)
        indices=[]
        adjusted=[]
        # Sample within outcome, correcting the class odds after subsampling.
        for cls,cap in [(False,155000),(True,75000)]:
            candidates=np.flatnonzero(y==cls)
            ids=rng.choice(candidates,min(cap,len(candidates)),replace=False)
            indices.append(ids)
            adjusted.append(weights[ids]*len(candidates)/len(ids))
        ids=np.concatenate(indices)
        w=np.concatenate(adjusted)
        perm=rng.permutation(len(ids))
        ids,w=ids[perm],w[perm]
        self.tree=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=17,
            learning_rate=.08,l2_regularization=8.,min_samples_leaf=50,
            early_stopping=False,random_state=seed)
        self.tree.fit(x[ids],y[ids],sample_weight=w/w.mean())
        return self

    def predict(self,x):
        batches=[self.tree.predict_proba(x[i:i+45000])[:,1] for i in range(0,len(x),45000)]
        return np.clip(np.concatenate(batches),.0001,.9999).astype(np.float32)


def score_edges(data, train, outer, bank):
    tr_x, tr_y, tr_w, fa, fb, sizes = [],[],[],[],[],[]
    identities=np.unique(np.concatenate([data.y[e.gallery] for e in train]+[data.y[e.rows] for e in train]))
    permutation=np.random.default_rng(34129).permutation(len(identities))
    fold=permutation%3
    for e in train:
        x,_=edge_examples(data,e,bank)
        a=data.y[e.rows[e.sources]]
        b=data.y[np.r_[e.gallery,e.rows][e.dest]]
        fa.append(fold[np.searchsorted(identities,a)])
        fb.append(fold[np.searchsorted(identities,b)])
        tr_x.append(x)
        tr_y.append(a==b)
        tr_w.append(balanced_ids(data.y[e.rows])[e.sources])
        sizes.append(len(a))
    x,y,w,fa,fb=map(np.concatenate,[tr_x,tr_y,tr_w,fa,fb])
    del tr_x,tr_y,tr_w
    oof=np.empty(len(y),np.float32)
    for f in range(3):
        trainmask=(fa!=f)&(fb!=f)
        learner=EdgeLearner().fit(x[trainmask],y[trainmask],w[trainmask],412+f)
        oof[fa==f]=learner.predict(x[fa==f])
    full=EdgeLearner().fit(x,y,w,419)
    print("cross-fitted",len(y),"edges",int(y.sum()),"positive",flush=True)
    return np.split(oof,np.cumsum(sizes)[:-1]),[full.predict(edge_examples(data,e,bank)[0]) for e in outer]


def maxima_by_class(shape,rows,cols,value):
    result=np.zeros(shape,np.float32)
    np.maximum.at(result,(rows,cols),value)
    return result


def propagated_scores(direct,adj):
    # Symmetric corroboration and a weaker allowance for one-way neighbour links.
    adj=.67*adj.minimum(adj.T)+.33*adj.maximum(adj.T)
    adj=adj.tocsr()
    adj.data[adj.data<.14]=0.
    adj.eliminate_zeros()
    nq=len(direct)
    def max_step(previous):
        result=direct.copy()
        for i in range(nq):
            a,b=adj.indptr[i:i+2]
            if b>a:
                linked=np.max(previous[adj.indices[a:b]]*(.965*adj.data[a:b,None]),axis=0)
                result[i]=np.maximum(result[i],linked)
        return result
    path1=max_step(direct)
    path3=max_step(max_step(path1))
    weights=adj.copy()
    weights.data **= 3.
    sums=np.asarray(weights.sum(axis=1)).ravel()
    smooth=direct.copy()
    for _ in range(4):
        smooth=(direct+weights@smooth)/(1+sums[:,None])
    group_scores={}
    qcols={"link_mass":np.log1p(sums)}
    for thresh in [.83,.96]:
        conn=adj.copy()
        conn.data=(conn.data>=thresh).astype(np.float32)
        conn.eliminate_zeros()
        _,groups=connected_components(conn,directed=False)
        size=np.bincount(groups)
        maximum=np.zeros((len(size),direct.shape[1]),np.float32)
        np.maximum.at(maximum,groups,direct)
        group_scores["component_"+str(thresh)]=maximum[groups]
        qcols["component_size_"+str(thresh)]=np.log(size[groups])
    return {"path1":path1,"path3":path3,"diffusion":smooth,**group_scores},qcols


@dataclass
class CandidateEpisode:
    species: str
    rows: np.ndarray
    labels: np.ndarray
    target: np.ndarray
    candidates: np.ndarray
    features: np.ndarray
    feature_names: list
    query: np.ndarray
    query_names: list
    bench: dict


def candidate_example(data,ep,pair,bank,with_graph):
    n=len(ep.rows)
    c=len(ep.labels)
    shape=(n,c)
    ng=len(ep.gallery)
    src,dst=ep.sources,ep.dest
    is_g=dst<ng
    qg=src[is_g]
    cg=ep.reference_class[dst[is_g]]
    scores={key:ep.static[:,:,i].astype(np.float32) for i,key in enumerate(ep.static_names)}
    qcols={"leopard":np.full(n,ep.species=="leopard"),"lateral":np.isin(data.view[ep.rows],["left","right"]),
           "log_gallery":np.full(n,np.log(ng)),"gallery_share":np.full(n,ng/(ng+n))}
    direct=maxima_by_class(shape,qg,cg,pair[is_g])
    scores["edge"]=direct
    scores["second_edge"]=maxima_by_class(shape,qg,cg,np.where(pair[is_g]<direct[qg,cg],pair[is_g],0))
    density=np.zeros(shape,np.float32)
    np.add.at(density,(qg,cg),pair[is_g]**2)
    scores["votes"]=np.log1p(density)
    raw=bank.lookup(ep.rows[src],np.r_[ep.gallery,ep.rows][dst])
    for i,k in [(3,"ratio"),(8,"similarity_inliers"),(10,"affine_inliers"),(12,"weighted_inliers"),(13,"coverage")]:
        scores[k]=maxima_by_class(shape,qg,cg,raw[is_g,i])
    edge_strength=raw[:,8]+.55*raw[:,10]+.4*raw[:,3]+.3*raw[:,13]
    scores["geometry"]=maxima_by_class(shape,qg,cg,edge_strength[is_g])
    if with_graph:
        qq=~is_g
        adj=sparse.csr_matrix((pair[qq],(src[qq],dst[qq]-ng)),shape=(n,n))
        path,query_graph=propagated_scores(direct,adj)
        scores.update(path)
        qcols.update(query_graph)
        for name,col in [("prob",pair),("geometry",edge_strength),("asmk",ep.edge[:,ep.edge_names.index("asmk")])]:
            value=np.zeros(n,np.float32)
            np.maximum.at(value,src[qq],col[qq])
            qcols["qq_"+name]=value
    method_keys=["raw","power","metric","llr","asmk","context","predictive","center","geometry","edge"]
    if with_graph:
        method_keys+=["path3","diffusion"]
    votes=np.zeros(shape,np.float32)
    bench={}
    for key in method_keys:
        r=top_indices(scores[key],min(32,c))
        np.add.at(votes,(np.arange(n)[:,None],r),1./(3+np.arange(r.shape[1])))
        bench[key]=r[:,:5].astype(np.int32)
    chosen=top_indices(votes,min(36,c))
    features={}
    for name,mat in scores.items():
        value=np.take_along_axis(mat,chosen,axis=1)
        features[name]=value
        if name not in ["view_count","coverage"]:
            best=top_indices(mat,2)
            first,second=np.take_along_axis(mat,best,axis=1).T
            features[name+"_margin"]=value-np.where(value==first[:,None],second[:,None],first[:,None])
            qcols[name+"_peak"]=first
            qcols[name+"_margin"]=first-second
            if name in ["blend","asmk","predictive","edge","path3","geometry","diffusion"]:
                qcols[name+"_best_support"]=np.log1p(ep.support[best[:,0]])
    features["votes_fusion"]=np.take_along_axis(votes,chosen,axis=1)
    features["log_support"]=np.log1p(ep.support[chosen])
    for name in ["leopard","lateral","gallery_share","edge_peak","edge_margin","geometry_peak"]:
        features["query_"+name]=np.broadcast_to(qcols[name][:,None],chosen.shape)
    return CandidateEpisode(ep.species,ep.rows,ep.labels,ep.target,chosen,
        np.stack(list(features.values()),axis=-1).astype(np.float32),list(features),
        np.column_stack(list(qcols.values())).astype(np.float32),list(qcols),bench)


class RankedCandidates:
    def fit(self,data,episodes):
        rank_x,rank_y,rank_w=[],[],[]
        new_x,new_y,new_w=[],[],[]
        for e in episodes:
            known=e.target>=0
            x=e.features[known]
            pair=e.candidates[known]==e.target[known,None]
            w=balanced_ids(data.y[e.rows[known]])
            rank_x.append(x.reshape(-1,x.shape[-1]))
            rank_y.append(pair.ravel())
            rank_w.append(np.repeat(w,x.shape[1]))
            new=~known
            if 0<new.sum()<len(new):
                # Fit balanced likelihoods separately within each pseudo-episode and species.
                wt=np.empty(len(new),np.float64)
                for group in [new,known]:
                    local=balanced_ids(data.y[e.rows[group]])
                    wt[group]=.5*len(new)/group.sum()*local
                new_x.append(e.query)
                new_y.append(new)
                new_w.append(wt)
        x=np.vstack(rank_x)
        y=np.concatenate(rank_y)
        w=np.concatenate(rank_w)
        self.ranker=HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=14,learning_rate=.067,
                    min_samples_leaf=43,l2_regularization=6.,early_stopping=False,random_state=912)
        self.ranker.fit(x,y,sample_weight=w)
        z=np.vstack(new_x)
        u=np.concatenate(new_y)
        v=np.concatenate(new_w)
        self.std=StandardScaler().fit(z,sample_weight=v)
        self.linear=LogisticRegression(C=.075,max_iter=500).fit(self.std.transform(z),u,sample_weight=v)
        self.novel=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,learning_rate=.065,
                    min_samples_leaf=35,l2_regularization=8.,early_stopping=False,random_state=986)
        self.novel.fit(z,u,sample_weight=v)
        return self

    def predict(self, e):
        n,k,d=e.features.shape
        values=self.ranker.predict_proba(e.features.reshape(-1,d))[:,1].reshape(n,k).astype(np.float32)
        rank=np.zeros((n,len(e.labels)),np.float32)
        rank[np.arange(n)[:,None],e.candidates]=np.clip(values,1e-6,1.)
        rank /= rank.sum(1,keepdims=True)
        return dict(rows=e.rows,labels=e.labels,target=e.target,rank=rank,
                    linear=self.linear.predict_proba(self.std.transform(e.query))[:,1],
                    tree=self.novel.predict_proba(e.query)[:,1],bench=e.bench)


def train_stage(data,old,cache,stage):
    folder=cache/stage/"graph"
    gallery,cohorts=get_trial(data,stage)
    species=sorted(set(data.sp))
    def load(name,sp):
        with (folder/f"{name}_{sp}.pkl").open("rb") as f:
            return pickle.load(f)
    train=[load(name,sp) for name,_,_ in training_recipes(data,gallery) for sp in species]
    keys=[(cohort,sp) for cohort in cohorts for sp in species]
    evaluate=[load(*key) for key in keys]
    bank=PairBank(SiftStore(old/"store"),old/"pairs")
    train_scores,outer_scores=score_edges(data,train,evaluate,bank)
    # Retain the supervised affinities used by the query-neighbour ensemble.
    for (cohort,sp),episode,scores in zip(keys,evaluate,outer_scores):
        mask=episode.dest>=len(episode.gallery)
        np.savez_compressed(folder/f"affinity_{cohort}_{sp}.npz",
            rows=episode.rows,src=episode.sources[mask],dst=episode.dest[mask]-len(episode.gallery),
            probability=scores[mask])

    result={}
    for mode in ["direct","graph"]:
        records=[candidate_example(data,e,s,bank,mode=="graph") for e,s in zip(train,train_scores)]
        ranker=RankedCandidates().fit(data,records)
        del records
        for key,e,s in zip(keys,evaluate,outer_scores):
            evidence=candidate_example(data,e,s,bank,mode=="graph")
            result[mode,*key]=ranker.predict(evidence)
        print(stage,mode,"scored",flush=True)
    with (folder/"output.pkl").open("wb") as f:
        pickle.dump(result,f,protocol=5)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["data","old","cache","stage"]:
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    train_stage(Catalogue(a.data),Path(a.old),Path(a.cache),a.stage)
