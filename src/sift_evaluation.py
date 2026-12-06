"""Development-only selection and paired evaluation on the fixed open-set protocol."""
import itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
from dataset import NEW,validate_submission
from episodes import splits
from evaluation import SCENARIOS,scenario_weights,metric_rows,cosine_predict,retrieval_bench
from model import adjusted_prior,predict_distribution
from sift_fit import MODES,fit_modes
from sift_store import SiftStore

BASE=dict(ranker="boost",novelty="linear",temperature=1.35,prior="fixed",link_mix=1.)
THRESHOLDS={"hyena":.50,"leopard":.49}


def settings():
    yield "global",BASE,[0.]
    for m in ["vlad","ratio","gallery","links"]:
        yield m,BASE,[.5,.75,1.]
    learners=[("boost","linear"),("blend","linear"),("boost","blend"),("blend","blend"),("linear","linear"),("boost","boost")]
    for (r,n),t,pr,m in itertools.product(learners,[.85,1.,1.35],["fixed","shrink","em"],[.55,1.]):
        yield "full",dict(ranker=r,novelty=n,temperature=t,prior=pr,link_mix=m),[.5,.75,1.]


class Comparison:
    def __init__(self,data,stage,outer,records):
        self.outer=outer
        self.records={m:{s:(r,n) for s,r,n in pred} for m,pred in records.items()}
        g,_=splits(data)[stage]
        self.labels={e.species:np.r_[np.unique(data.y[g[data.sp[g]==e.species]]),np.array([NEW])] for e in outer}
        self.priors,self.weights,self.global_probs={},{},{}
        for e in outer:
            for name,target in SCENARIOS.items():
                if stage=="final" and name!="native":
                    continue
                self.weights[e.species,name]=np.ones(len(e.rows)) if stage=="final" else scenario_weights(e,target)
            self.global_probs[e.species]=self.distribution(e,"global",BASE,"native")[0]

    def distribution(self,e,mode,cfg,scenario):
        r,n=self.records[mode][e.species]
        key=(e.species,mode,cfg["novelty"],cfg["prior"],scenario)
        if key not in self.priors:
            self.priors[key]=adjusted_prior(n[cfg["novelty"]],cfg["prior"],self.weights[e.species,scenario])
        prior=self.priors[key]
        prob,_=predict_distribution(e,r,n,cfg,prior=prior)
        dest=self.labels[e.species]
        if np.array_equal(dest,r["labels"]):
            return prob,prior
        out=np.zeros((len(e.rows),len(dest)),dtype=prob.dtype)
        cols=np.searchsorted(dest,r["labels"])
        if not np.array_equal(dest[cols],r["labels"]):
            raise ValueError("Gallery label alignment failed.")
        out[:,cols]=prob
        return out,prior

    def mix(self,e,cfg):
        base=self.global_probs[e.species]
        if cfg["mode"]=="global":
            return base,.30
        local,prior=self.distribution(e,cfg["mode"],cfg,"native")
        w=cfg["local_weight"]
        return w*local+(1-w)*base,prior


def ranked(p,labels):
    return labels[np.argsort(-p,axis=1,kind="stable")[:,:5]]


def reciprocal(p,labels,target):
    ix=np.searchsorted(labels,target)
    v=p[np.arange(len(ix)),ix]
    pos=1+(p>v[:,None]).sum(1)+((p==v[:,None])&(np.arange(len(labels))<ix[:,None])).sum(1)
    return np.where(pos<=5,1./pos,0.)


def select_model(comp):
    rows=[]
    for mode,cfg,blends in settings():
        sums={w:{s:0. for s in SCENARIOS} for w in blends}
        den={s:0. for s in SCENARIOS}
        for e in comp.outer:
            base=comp.global_probs[e.species]
            for s in SCENARIOS:
                local=base if mode=="global" else comp.distribution(e,mode,cfg,s)[0]
                wq=comp.weights[e.species,s]
                den[s]+=wq.sum()
                for w in blends:
                    rr=reciprocal(w*local+(1-w)*base,comp.labels[e.species],e.target)
                    sums[w][s]+=rr@wq
        for w in blends:
            vals={s:sums[w][s]/den[s] for s in SCENARIOS}
            obj=.6*vals["native"]+.2*vals["low"]+.2*vals["high"]
            rows.append(dict(mode=mode,**cfg,local_weight=w,**vals,objective=obj))
    grid=pd.DataFrame(rows).sort_values("objective",ascending=False,kind="stable")
    return grid,grid.iloc[0][["mode",*BASE.keys(),"local_weight"]].to_dict()


def per_query(data,stage,store,comp,cfg):
    g,_=splits(data)[stage]
    counts=pd.Series(data.y[g]).value_counts()
    frames=[]
    for e in comp.outer:
        labels=comp.labels[e.species]
        p,pi=comp.mix(e,cfg)
        pred=ranked(p,labels)
        old=ranked(comp.global_probs[e.species],labels)
        rr,one,five=metric_rows(pred,e.target)
        br,bo,bf=metric_rows(old,e.target)
        cr,co,cf=metric_rows(cosine_predict(e,THRESHOLDS),e.target)
        nov=pred==NEW
        frames.append(pd.DataFrame(dict(id=data.meta.id.iloc[e.rows].to_numpy(),species=e.species,
            identity=data.y[e.rows],target=e.target,known=e.target!=NEW,
            support=counts.reindex(data.y[e.rows],fill_value=0).to_numpy(),viewpoint=data.view[e.rows],
            keypoints=np.diff(store.offsets[e.rows],axis=1).ravel(),
            base_shortlist=(e.candidates[:,:24]==e.target[:,None]).any(1),expanded_shortlist=(e.candidates==e.target[:,None]).any(1),
            rr=rr,top1=one,recall5=five,global_rr=br,global_top1=bo,global_recall5=bf,cosine_rr=cr,cosine_top1=co,cosine_recall5=cf,
            prediction1=pred[:,0],reference_prediction1=old[:,0],changed_first=pred[:,0]!=old[:,0],
            novel_rank=np.where(nov.any(1),nov.argmax(1)+1,0),pnew=p[:,-1],ranking_prior=pi)))
    return pd.concat(frames,ignore_index=True)


def summarize(f):
    rows=[]
    for sp in ["all","hyena","leopard"]:
        sub=f if sp=="all" else f[f.species==sp]
        groups=[("all",sub),("known",sub[sub.known]),("novel",sub[~sub.known]),("no_keypoints",sub[sub.keypoints==0]),("under_50_keypoints",sub[sub.keypoints<50])]
        for lo,hi in [(1,1),(2,4),(5,10),(11,30),(31,10000)]:
            groups.append((f"gallery_{lo}_{hi}",sub[sub.support.between(lo,hi)]))
        for label,g in groups:
            if len(g):
                rows.append(dict(species=sp,group=label,n=len(g),map5=g.rr.mean(),top1=g.top1.mean(),recall5=g.recall5.mean(),
                        global_map5=g.global_rr.mean(),global_top1=g.global_top1.mean(),global_recall5=g.global_recall5.mean(),
                        cosine_map5=g.cosine_rr.mean(),cosine_top1=g.cosine_top1.mean(),cosine_recall5=g.cosine_recall5.mean(),
                        delta=(g.rr-g.global_rr).mean(),first_changes=g.changed_first.sum()))
    return pd.DataFrame(rows)


def paired_intervals(frame):
    v=frame.assign(delta_global=frame.rr-frame.global_rr,delta_cosine=frame.rr-frame.cosine_rr)
    by=v.groupby(["species","identity"]).agg(score=("rr","sum"),glob=("delta_global","sum"),cosine=("delta_cosine","sum"),n=("id","size"))
    rng=np.random.default_rng(1250)
    total=np.zeros((1500,4))
    for _,g in by.groupby(level="species"):
        x=g.to_numpy()
        total+=x[rng.integers(len(x),size=(len(total),len(x)))].sum(axis=1)
    q=np.quantile(total[:,:3]/total[:,3,None],[.025,.975],axis=0)
    return {k:q[:,i].tolist() for i,k in enumerate(["selected_map5","delta_global","delta_cosine"])}


def submit(data,comp,cfg,out):
    frames,stats=[],[]
    for e in comp.outer:
        labels=comp.labels[e.species]
        p,pi=comp.mix(e,cfg)
        pred=ranked(p,labels)
        old=ranked(comp.global_probs[e.species],labels)
        frames.append(pd.DataFrame(dict(id=data.meta.id.iloc[e.rows].to_numpy(),predictions=[" ".join(row) for row in pred])))
        stats.append(dict(species=e.species,n=len(pred),changed_first=int((pred[:,0]!=old[:,0]).sum()),
                          changed_list=int((pred!=old).any(1).sum()),new_first=int((pred[:,0]==NEW).sum()),
                          new_in_five=int((pred==NEW).any(1).sum()),prior=pi))
    frame=pd.concat(frames).set_index("id").loc[data.sample.id].reset_index()
    validate_submission(data,frame)
    frame.to_csv(out/"submission.csv",index=False,lineterminator="\n")
    pd.DataFrame(stats).to_csv(out/"sift_test_diagnostics.csv",index=False)


def execute(data,cache,stage,out,config_file=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    store=SiftStore(Path(cache)/"store")
    if stage=="tune":
        modes=MODES
    else:
        cfg=json.loads((Path(config_file) if config_file else out/"sift_selection.json").read_text())
        modes=["global",cfg["mode"]]
    outer,fits=fit_modes(data,cache,stage,modes)
    comp=Comparison(data,stage,outer,fits)
    if stage=="tune":
        grid,cfg=select_model(comp)
        grid.to_csv(out/"sift_development_grid.csv",index=False)
        (out/"sift_selection.json").write_text(json.dumps(cfg,indent=2)+"\n")
        rows=[]
        for m in MODES:
            c=dict(**BASE,mode=m,local_weight=0. if m=="global" else 1.)
            t=summarize(per_query(data,stage,store,comp,c))
            t["mode"]=m
            rows.append(t)
        pd.concat(rows).to_csv(out/"sift_development_ablations.csv",index=False)
    if stage=="final":
        submit(data,comp,cfg,out)
    else:
        detail=per_query(data,stage,store,comp,cfg)
        detail.to_csv(out/f"sift_{stage}_per_query.csv",index=False)
        summary=summarize(detail)
        summary.to_csv(out/f"sift_{stage}_metrics.csv",index=False)
        if stage=="audit":
            (out/"sift_audit_bootstrap.json").write_text(json.dumps(paired_intervals(detail),indent=2)+"\n")
        bench=retrieval_bench(outer)
        bench[bench.method.str.startswith("sift_")|bench.method.eq("shortlist_recall")].to_csv(out/f"sift_{stage}_retrieval.csv",index=False)
        print(summary.iloc[0].to_string(),flush=True)


if __name__=="__main__":
    import argparse
    from dataset import Catalogue
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["data","cache","stage","output"]:
        p.add_argument("--"+name,required=True)
    p.add_argument("--config")
    a=p.parse_args()
    execute(Catalogue(a.data),a.cache,a.stage,a.output,a.config)
