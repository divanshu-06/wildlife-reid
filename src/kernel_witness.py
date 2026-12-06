"""A nonlinear gallery metric and local ridge reconstruction for open-set re-identification."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from scipy import linalg
from sklearn.preprocessing import normalize

from dataset import Catalogue
from harder_splits import get_trial
from match_graph_features import SpeciesSpace, training_recipes, linear_metric
from match_graph_model import CandidateEpisode, RankedCandidates
from retrieval import unit, top_indices, rowsoft


def landmarks(labels,limit):
    """Represent rare identities while also capturing variation within common identities."""
    rng=np.random.default_rng(23917)
    groups=[list(rng.permutation(np.flatnonzero(labels==k))) for k in np.unique(labels)]
    chosen=[]
    while groups and len(chosen)<limit:
        rng.shuffle(groups)
        for group in groups:
            chosen.append(group.pop())
            if len(chosen)==limit:
                break
        groups=[x for x in groups if x]
    return np.sort(chosen)


def map_kernel(raw,power,anchors):
    # A positive sum of two RBF kernels and a linear kernel. Each operand has unit norm.
    def measure(a):
        r=raw[a]@raw[anchors].T
        p=power[a]@power[anchors].T
        return .32*np.exp(3.2*(r-1))+.45*np.exp(6.5*(p-1))+.23*p
    gram=measure(anchors)
    ev,basis=linalg.eigh(.5*(gram+gram.T),driver="evd",check_finite=False)
    count=min(384,len(ev))
    basis=basis[:,-count:]/np.sqrt(np.maximum(ev[-count:],.025))
    return np.ascontiguousarray(measure(slice(None))@basis,dtype=np.float32)


def collaborative(qg,gg,y,n,features,k=36):
    """Regularised joint reconstruction, with coverage of plausible catalogue identities."""
    nq,ng=qg.shape
    shortlist=top_indices(qg,min(k,ng))
    classes=top_indices(features,min(10,len(n)))
    votes=np.zeros((nq,len(n)),np.float32)
    explained=np.zeros_like(votes)
    ridge=np.zeros_like(votes)
    residual=np.zeros(nq,np.float32)
    by_id=[np.flatnonzero(y==c) for c in range(len(n))]
    for i in range(nq):
        refs=np.array([a[np.argmax(qg[i,a])] for a in (by_id[c] for c in classes[i])])
        use=np.unique(np.r_[shortlist[i],refs])
        K=gg[np.ix_(use,use)]
        v=qg[i,use]
        target=y[use]
        regularized=K.copy()
        regularized.flat[::len(use)+1]+=.13
        coef=linalg.solve(regularized,v,assume_a="pos",check_finite=False)
        residual[i]=max(0.,1-2*coef@v+coef@K@coef)
        mass=np.maximum(coef,0.)
        votes[i]=np.bincount(target,weights=mass,minlength=len(n))
        ridge[i]=np.bincount(target,weights=coef,minlength=len(n))
        group_term=coef*((K*(target[:,None]==target[None,:]))@coef)
        explained[i]=np.bincount(target,weights=2*coef*v-group_term,minlength=len(n))
    return {"local_votes":votes,"signed_ridge":ridge,"reconstruction":explained},residual


def exemplars(data,space,gallery,query):
    g=gallery[data.sp[gallery]==space.species]
    q=query[data.sp[query]==space.species]
    ix=space.index[np.r_[g,q]]
    ng=len(g); nq=len(q)
    labels,y,counts=np.unique(data.y[g],return_inverse=True,return_counts=True)
    n=counts.astype(np.float32)
    one=np.eye(len(n),dtype=np.float32)[y]
    raw,power=space.raw[ix],space.power[ix]
    z=map_kernel(raw,power,landmarks(y,min(640,ng)))
    metric,_,_,_,predictive=linear_metric(z,y,n)
    # Preserve unsupervised directions when an identity has few exemplars.
    unwhitened=unit(z-z[:ng].mean(0))
    def similarity(a,b):
        return .50*(metric[a]@metric[b].T)+.20*(unwhitened[a]@unwhitened[b].T)+.30*(power[a]@power[b].T)
    gg=similarity(slice(ng),slice(ng))
    qg=similarity(slice(ng,None),slice(ng))
    order=np.argsort(y,kind="stable")
    starts=np.r_[0,np.cumsum(counts)[:-1]]
    def pool(a):
        return np.maximum.reduceat(np.ascontiguousarray(a[:,order]),starts,axis=1)
    scores={}
    scores["nonlinear_match"]=pool(qg)
    scores["class_likelihood"]=predictive
    scores["metric"]=pool(metric[ng:]@metric[:ng].T)
    scores["prototype"]=metric[ng:]@unit(one.T@metric[:ng]).T
    scores["power"]=pool(power[ng:]@power[:ng].T)
    visual=np.asarray(space.asm[np.ix_(ix[ng:],ix[:ng])])
    scores["visual"]=np.log1p(175.*np.maximum(0,pool(visual)))
    # Estimate the background distribution of difficult negatives separately per reference.
    kth=min(24,ng-int(np.max(n)))
    impostor=np.empty((ng,kth),np.float32)
    positive=np.zeros(ng,np.float32)
    for i in range(0,ng,160):
        block=gg[i:i+160]
        same=y[i:i+len(block),None]==y[None,:]
        positives=np.where(same,block,-2.)
        positives[np.arange(len(block)),i+np.arange(len(block))]=-2.
        positive[i:i+len(block)]=positives.max(1)
        negatives=np.where(same,-2.,block)
        impostor[i:i+len(block)]=np.take_along_axis(negatives,top_indices(negatives,kth),axis=1)
    high=impostor[:,0]; low=impostor[:,-1]
    relative=(qg-high[None,:])/np.maximum(.08,high-low)[None,:]
    scores["reference_tail"]=pool(np.clip(relative,-12.,12.))
    boundary=.67*high+.33*np.maximum(high,positive)
    scores["reference_margin"]=pool(qg-boundary[None,:])
    scores["inverse_softmax"]=pool(qg-.56*impostor.mean(1)[None,:])
    scores["smooth_density"]=np.log(np.maximum((np.exp((qg-1)/.068)@one)/n,1e-25))
    extras,residual=collaborative(qg,gg,y,n,scores["reference_margin"])
    scores.update(extras)
    del gg
    same_view=data.view[q,None]==data.view[g][None,:]
    scores["same_view"]=pool(np.where(same_view,qg,-1.))
    scores["other_view"]=pool(np.where(~same_view,qg,-1.))
    # Conditional pathway through a strongly matching unlabelled neighbour to its gallery exemplars.
    qq=similarity(slice(ng,None),slice(ng,None))
    np.fill_diagonal(qq,-4.)
    nn=top_indices(qq,min(12,nq-1))
    v=np.take_along_axis(qq,nn,axis=1)
    vlocal=np.maximum(0,space.asm[np.ix_(ix[ng:],ix[ng:])][np.arange(nq)[:,None],nn])
    edge=v+.027*np.log1p(170*vlocal)
    weights=rowsoft(edge,.072)
    direct=scores["reference_margin"]
    # Absolute support from the query's strongest close gallery anchor.
    anchor=np.clip((direct.max(1)+.12)/.26,.03,1.)
    routed=weights*anchor[nn]
    scores["neighbor_evidence"]=np.einsum("ij,ijk->ik",routed,rowsoft(direct,.065)[nn])
    scores["joint_reconstruction"]=.64*scores["reconstruction"]+.36*np.einsum("ij,ijk->ik",weights,scores["reconstruction"][nn])
    supporting={}
    fusion=np.zeros_like(predictive)
    for name in ["metric","class_likelihood","reference_margin","local_votes","reconstruction","smooth_density",
                 "prototype","visual","neighbor_evidence","joint_reconstruction"]:
        r=top_indices(scores[name],min(32,len(n)))
        np.add.at(fusion,(np.arange(nq)[:,None],r),1./(4+np.arange(r.shape[1])))
        supporting[name]=r[:,:5].astype(np.int32)
    candidates=top_indices(fusion,min(40,len(n)))
    qcols={"leopard":np.full(nq,space.species=="leopard"),"lateral":np.isin(data.view[q],["left","right"]),
           "log_gallery":np.full(nq,np.log(ng)),"gallery_proportion":np.full(nq,ng/(ng+nq)),
           "reconstruction_error":residual,"query_nearest":v[:,0],"query_density":v.mean(1),
           "gallery_anchor":anchor,"neighbour_gallery_anchor":routed.sum(1),
           "query_advantage":v[:,0]-qg.max(1)}
    features={}
    for name,score in scores.items():
        chosen=np.take_along_axis(score,candidates,axis=1)
        head=top_indices(score,2)
        first,second=np.take_along_axis(score,head,axis=1).T
        features[name]=chosen
        features[name+"_margin"]=chosen-np.where(chosen==first[:,None],second[:,None],first[:,None])
        qcols[name+"_best"]=first
        qcols[name+"_gap"]=first-second
        if name in ["reconstruction","nonlinear_match","class_likelihood","reference_tail"]:
            qcols[name+"_support"]=np.log1p(n[head[:,0]])
            qcols[name+"_agrees"]=(head[:,0]==np.argmax(scores["reference_margin"],axis=1))
    features["log_support"]=np.log1p(n[candidates])
    features["fusion"]=np.take_along_axis(fusion,candidates,axis=1)
    for name in ["leopard","lateral","reconstruction_error","gallery_anchor","query_advantage"]:
        features["query_"+name]=np.broadcast_to(qcols[name][:,None],candidates.shape)
    target=np.where(np.isin(data.y[q],labels),np.searchsorted(labels,data.y[q]),-1)
    return CandidateEpisode(space.species,q,labels,target,candidates,np.stack(list(features.values()),axis=-1).astype(np.float32),
        list(features),np.column_stack(list(qcols.values())).astype(np.float32),list(qcols),supporting)


def fit_kernel(data,cache,stage):
    g,cohorts=get_trial(data,stage)
    recipes=training_recipes(data,g)
    records=[];outer={}
    for sp in sorted(set(data.sp)):
        space=SpeciesSpace(data,g,sp,cache/"visual")
        for name,gal,q in recipes+[(name,g,q) for name,q in cohorts.items()]:
            ep=exemplars(data,space,gal,q)
            if name in cohorts:
                outer[name,sp]=ep
            else:
                records.append(ep)
            print(stage,sp,name,len(ep.rows),flush=True)
    model=RankedCandidates().fit(data,records)
    result={k:model.predict(v) for k,v in outer.items()}
    dest=cache/stage/"witness"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"kernel.pkl").open("wb") as f:
        pickle.dump(result,f,protocol=5)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ["data","cache","stage"]:
        p.add_argument("--"+k,required=True)
    a=p.parse_args()
    fit_kernel(Catalogue(a.data),Path(a.cache),a.stage)
