"""MAP@5, development-only selection, support and uncertainty diagnostics."""
import itertools
import numpy as np
import pandas as pd
from dataset import NEW
from model import adjusted_prior, predict_ranked


def metric_rows(pred, truth):
    correct = pred==truth[:,None]
    return (correct / np.arange(1,pred.shape[1]+1)).sum(1),correct[:,0],correct.any(1)


def scores(pred,truth):
    rr,one,five=metric_rows(pred,truth)
    return [rr.mean(),one.mean(),five.mean()]


def retrieval_bench(episodes):
    records=[]
    for e in episodes:
        known = e.target!=NEW
        for name,rank in e.baseline.items():
            metrics=scores(rank[known],e.target[known])
            records.append([name,e.species,int(known.sum()),*metrics])
        recall = (e.candidates[known]==e.target[known,None]).any(1).mean()
        records.append(["shortlist_recall",e.species,int(known.sum()),np.nan,np.nan,recall])
    return pd.DataFrame(records,columns=["method","species","n_known","map5","top1","recall"])


def insert_novel(known_labels, positions):
    n=len(known_labels)
    pos = np.broadcast_to(positions,(n,))
    ranks=np.broadcast_to(np.arange(5),(n,5))
    index=np.clip(ranks-(ranks>pos[:,None]),0,4)
    pred=np.take_along_axis(known_labels,index,axis=1).astype("U24")
    pred[ranks==pos[:,None]]=NEW
    return pred


def tune_cosine(episodes):
    thresholds={}
    for e in episodes:
        similarity=e.query[:,e.query_names.index("cosine_max")]
        best=(-1,None)
        for tau in np.round(np.arange(.28,.701,.01),2):
            pos=np.where(similarity<tau,0,1)
            val=scores(insert_novel(e.baseline["cosine"],pos),e.target)[0]
            if val>best[0]:
                best=(val,float(tau))
        thresholds[e.species]=best[1]
    return thresholds


def cosine_predict(e,thresholds):
    sim=e.query[:,e.query_names.index("cosine_max")]
    return insert_novel(e.baseline["cosine"],np.where(sim<thresholds[e.species],0,1))


# Synthetic prior shifts only reweight the development queries for scoring and EM.
# Neither the model inputs nor the held-out audit use these target labels as features.
SCENARIOS = {"native":None,"low": {"hyena":.15,"leopard":.12},
             "high":{"hyena":.55,"leopard":.45}}


def scenario_weights(e,scenario):
    if scenario is None:
        return np.ones(len(e.rows))
    is_new=e.target==NEW
    p=is_new.mean()
    target=scenario[e.species]
    return np.where(is_new,target/p,(1-target)/(1-p))


def select(results):
    grid=[]
    priors={}
    weights={}
    for e,rank,novel in results:
        for scenario,target in SCENARIOS.items():
            w=scenario_weights(e,target)
            weights[e.species,scenario]=w
            for nm,p in novel.items():
                for mode in ["fixed","shrink","em"]:
                    priors[e.species,scenario,nm,mode]=adjusted_prior(p,mode,w)
    for rk,nv,t,pr,mix in itertools.product(["linear","boost","blend"],["linear","boost","blend"],
                                         [.7,1.,1.35],["fixed","shrink","em"],[0.,.55,1.]):
        cfg={"ranker":rk,"novelty":nv,"temperature":t,"prior":pr,"link_mix":mix}
        vals={}
        for scenario in SCENARIOS:
            total,den=0.,0.
            for e,rank,novel in results:
                w=weights[e.species,scenario]
                p,_,_=predict_ranked(e,rank,novel,cfg,prior=priors[e.species,scenario,nv,pr])
                rr,_,_=metric_rows(p,e.target)
                total+=np.dot(rr,w)
                den+=w.sum()
            vals[scenario]=total/den
        grid.append({**cfg,**vals,"objective":.6*vals["native"]+.2*vals["low"]+.2*vals["high"]})
    grid=pd.DataFrame(grid).sort_values("objective",ascending=False,kind="stable")
    cfg=grid.iloc[0][["ranker","novelty","temperature","prior","link_mix"]].to_dict()
    cfg["cosine_thresholds"]=tune_cosine([e for e,_,_ in results])
    return grid,cfg


def audit_table(data,stage,gallery,results,config):
    rows=[]
    priors=[]
    for e,rank,novel in results:
        pred,pnew,pi=predict_ranked(e,rank,novel,config)
        counts=pd.Series(data.y[gallery]).value_counts()
        known=e.target!=NEW
        size=counts.reindex(data.y[e.rows],fill_value=0).to_numpy()
        in_short=(e.candidates==e.target[:,None]).any(1)
        base=cosine_predict(e,config["cosine_thresholds"])
        graph_rank=e.baseline["graph8"]
        comp={"selected":pred,"cosine_threshold":base,
              "cosine_new_second":insert_novel(e.baseline["cosine"],1),
              "cosine_new_first":insert_novel(e.baseline["cosine"],0),
              "cosine_closed":e.baseline["cosine"],
              "graph_new_second":insert_novel(graph_rank,1)}
        for name,labels in comp.items():
            rr,one,five=metric_rows(labels,e.target)
            found = labels==NEW
            novel_rank = np.where(found.any(1),found.argmax(1)+1,0)
            rows.extend(zip([name]*len(rr),data.meta.id.iloc[e.rows],e.rows,
                            [e.species]*len(rr),data.y[e.rows],known,size,data.view[e.rows],
                            in_short,rr,one,five,novel_rank,pnew if name=="selected" else np.full(len(rr),np.nan)))
        priors.append([stage,e.species,len(e.rows),float((~known).mean()),pi,pnew.mean(),
                       np.mean(pred[:,0]==NEW)])
    frame=pd.DataFrame(rows,columns=["method","id","row","species","train_identity","known","support",
                                     "viewpoint","in_shortlist","rr","top1","top5","novel_rank","pnew"])
    prior=pd.DataFrame(priors,columns=["stage","species","queries","observed_novel_rate","ranking_prior",
                                       "mean_p_novel","novel_rank1_rate"])
    return frame,prior


def summarize(frame):
    rec=[]
    for method,rows in frame.groupby("method",sort=False):
        for sp in ["all","hyena","leopard"]:
            sel=rows if sp=="all" else rows[rows.species==sp]
            parts=[("all",sel),("known",sel[sel.known]),("novel",sel[~sel.known])]
            if method=="selected":
                for a,b in [(1,1),(2,4),(5,10),(11,30),(31,10000)]:
                    parts.append((f"gallery_{a}_{b}",sel[sel.support.between(a,b)]))
                for v in sorted(sel.viewpoint.unique()):
                    parts.append(("view_"+v,sel[sel.viewpoint==v]))
            for group,g in parts:
                if len(g):
                    rec.append([method,sp,group,len(g),g.rr.mean(),g.top1.mean(),g.top5.mean()])
    return pd.DataFrame(rec,columns=["method","species","group","n","map5","top1","recall5"])


def bootstrap(frame, replicates=1500):
    # Resample whole animals within species; repeated sightings stay together.
    pivot=frame.pivot(index=["species","train_identity","id"],columns="method",values="rr").reset_index()
    pivot["delta"]=pivot.selected-pivot.cosine_threshold
    groups=pivot.groupby(["species","train_identity"]).agg(
                selected=("selected","sum"),delta=("delta","sum"),n=("id","size"))
    rng=np.random.default_rng(1250)
    totals=np.zeros((replicates,3))
    for _,part in groups.groupby(level="species"):
        v=part[["selected","delta","n"]].to_numpy()
        draws=rng.integers(len(v),size=(replicates,len(v)))
        totals+=v[draws].sum(axis=1)
    matrix=totals[:,:2]/totals[:,2,None]
    return {k:[float(v) for v in np.quantile(matrix[:,i],[.025,.975])]
            for i,k in enumerate(["selected_map5","delta_vs_cosine_threshold"])}
