"""Ablations of the gallery and query-link features used for supervised fusion."""
from dataclasses import replace
import numpy as np
from sift_match import FEATURE_NAMES


def global_episode(e):
    p=[i for i,n in enumerate(e.pair_names) if not n.startswith("sift_")]
    q=[i for i,n in enumerate(e.query_names) if not n.startswith("sift_")]
    return replace(e,candidates=e.candidates[:,:24],pair=np.take(e.pair[:,:24],p,axis=2),
                   query=e.query[:,q],pair_names=[e.pair_names[i] for i in p],
                   query_names=[e.query_names[i] for i in q],gallery_refs=None)


def local_evidence(e,bank):
    return bank.lookup(e.rows[:,None,None],e.gallery_refs),bank.lookup(e.rows[:,None],e.rows[e.links])


def strength(v,geometry):
    if geometry:
        return v[...,8]+.55*v[...,10]+.40*v[...,3]+.30*v[...,13]
    return v[...,3]+.45*v[...,4]+.15*v[...,2]


def augment(e,mode,measured=None):
    if mode=="global":
        return global_episode(e)
    if mode=="vlad":
        return e
    use_gallery=mode in {"ratio","gallery","full"}
    use_links=mode in {"ratio","links","full"}
    if not (use_gallery or use_links):
        raise ValueError(mode)
    geometry=mode!="ratio"
    stop=len(FEATURE_NAMES) if geometry else 8
    gallery,links=measured
    qextra,pextra={},{}
    if use_gallery:
        evidence=strength(gallery,geometry)
        pick=np.argmax(evidence,axis=2)
        best=np.take_along_axis(gallery,pick[:,:,None,None],axis=2)[:,:,0,:]
        score=evidence.max(axis=2)
        for j,key in enumerate(FEATURE_NAMES[:stop]):
            pextra["local_"+key]=best[:,:,j]
        pextra["local_second_ref"]=evidence.min(axis=2)
        pextra["local_strength"]=score
        top=np.partition(score,-2,axis=1)[:,-2:]
        runner,first=top.min(1),top.max(1)
        pextra["local_vs_other"]=score-np.where(score==first[:,None],runner[:,None],first[:,None])
        qextra["local_gallery_max"]=first
        qextra["local_gallery_gap"]=first-runner
        qextra["local_gallery_anchor"]=score[:,0]
        qextra["local_global_agreement"]=np.argmax(score,axis=1)==0
        for j in ([3,4,8,10,12,13] if geometry else [3,4,6]):
            qextra["local_best_"+FEATURE_NAMES[j]]=best[:,:,j].max(1)
    edge=e.link_features
    if use_links:
        edge=np.concatenate([edge,links[:,:,:stop]],axis=2)
        link_score=strength(links,geometry)
        qextra["local_query_max"]=link_score.max(1)
        qextra["local_query_top3"]=np.sort(link_score,axis=1)[:,-3:].mean(1)
        if use_gallery:
            qextra["local_query_advantage"]=link_score.max(1)-qextra["local_gallery_max"]
    px=e.pair
    if pextra:
        px=np.concatenate([px,np.stack(list(pextra.values()),axis=2)],axis=2)
    qx=np.column_stack([e.query,*qextra.values()]).astype(np.float32,copy=False)
    return replace(e,pair=px,query=qx,link_features=edge,pair_names=e.pair_names+list(pextra),query_names=e.query_names+list(qextra))
