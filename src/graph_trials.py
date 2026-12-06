"""Freeze the development choice, evaluate the two confirmation cohorts, and emit a validated CSV."""
import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit

from dataset import Catalogue, NEW, validate_submission
from harder_splits import get_trial, design
from sift_evaluation import Comparison,ranked


BRANCHES={"edge":dict(direct=1.),"graph":dict(graph=1.),"view":dict(view=1.),
          "view_without_mlp_scores":dict(no_mlp_scores=1.),
          "graph_view":dict(graph=.55,view=.45),
          "three_models":dict(direct=.20,graph=.45,view=.35)}
COHORT_WEIGHTS={"ordinary":.65,"sparse":.35}


def read_pickle(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def original_test(data,old,config):
    outer=read_pickle(old/"ep/final_evaluate.pkl")[1]
    fits={k:read_pickle(old/"fit"/f"final_{k}.pkl")[1] for k in ["global","full"]}
    comp=Comparison(data,"final",outer,fits)
    return {("competition",e.species):(e.rows,comp.labels[e.species],comp.mix(e,config)[0]) for e in outer}


def rr(q,p):
    truth=q["truth"]
    correct=p[np.arange(len(truth)),truth]
    pos=1+(p>correct[:,None]).sum(1)+((p==correct[:,None])&(np.arange(p.shape[1])<truth[:,None])).sum(1)
    return np.where(pos<=5,1./pos,0.),pos


def normalize(p):
    return p/np.maximum(p.sum(1,keepdims=True),1e-30)


def prepare(data,old,cache,stage,config,required=None):
    g,_=get_trial(data,stage)
    base=(original_test(data,old,config) if stage=="test" else read_pickle(cache/stage/"baseline.pkl"))
    if required is None:
        required=["direct","graph","view","no_mlp_scores"]
    branches={}
    for folder,available in [("graph",{"direct","graph"}),("view",{"view","no_mlp_scores"})]:
        if available.intersection(required):
            branches.update(read_pickle(cache/stage/folder/"output.pkl"))
    allq={}
    for key,(rows,labels,p) in base.items():
        cohort,sp=key
        gl=data.y[g[data.sp[g]==sp]]
        counts=pd.Series(gl).value_counts().reindex(labels,fill_value=1).to_numpy()
        weights=(np.maximum(counts,1)/10.)**(-.25)
        weights[-1]=.5
        adjusted=normalize(p*weights)
        b={}
        for mode in required:
            x=branches[mode,*key]
            if not np.array_equal(x["rows"],rows) or not np.array_equal(labels[:-1],x["labels"]):
                raise ValueError("Merged query or gallery coordinates disagree")
            b[mode]=x
        y=data.y[rows]
        target=np.where(np.isin(y,labels[:-1]),y,NEW)
        truth=np.searchsorted(labels,target)
        allq[key]=dict(base=adjusted.astype(np.float32),unadjusted=p,rows=rows,labels=labels,
                      truth=truth,target=target,known=target!=NEW,identity=y,counts=counts,models=b)
    return allq


def branch_distribution(x,prior,temperature,novelty):
    cond=normalize(x["rank"]**(1./temperature))
    novelty_score=x["linear"] if novelty=="linear" else .57*x["linear"]+.43*x["tree"]
    pn=expit(logit(np.clip(novelty_score,1e-6,1-1e-6))+logit(prior))
    return np.column_stack([cond*(1-pn[:,None]),pn]).astype(np.float32)


def challenger(q,branch,prior,temperature,novelty):
    return sum(w*branch_distribution(q["models"][name],prior,temperature,novelty)
               for name,w in BRANCHES[branch].items())


def fuse(q,p,fraction,gating):
    old=q["base"]
    w=np.full((len(p),1),fraction,dtype=np.float32)
    if 0<fraction<1 and gating=="support":
        best=p[:,:-1].argmax(1)
        support=q["counts"][best,None]
        w=np.clip(w+np.where(support<=4,.12,np.where(support>=16,-.12,0)),.05,.95)
    return w*p+(1-w)*old


def prediction(q,settings):
    p=challenger(q,**{k:settings[k] for k in ["branch","prior","temperature","novelty"]})
    return fuse(q,p,settings["fraction"],settings["gating"])


def select(data,qs):
    sw=pd.Series(data.sp[data.test_ix]).value_counts(normalize=True).to_dict()
    rows=[]
    base={key:rr(q,q["base"])[0].mean() for key,q in qs.items()}
    for branch,prior,temp,novelty in itertools.product(BRANCHES,[.12,.20,.30,.42],[.85,1.1],["linear","blend"]):
        options={key:challenger(q,branch,prior,temp,novelty) for key,q in qs.items()}
        for fraction in [.30,.55,.75,1.]:
            for gate in (["constant","support"] if fraction<1 else ["constant"]):
                by_cohort={}
                for cohort in COHORT_WEIGHTS:
                    vals=[]
                    for (c,sp),q in qs.items():
                        if c==cohort:
                            p=fuse(q,options[c,sp],fraction,gate)
                            vals.append(sw[sp]*(rr(q,p)[0].mean()-base[c,sp]))
                    by_cohort[cohort]=sum(vals)
                weighted=sum(COHORT_WEIGHTS[k]*v for k,v in by_cohort.items())
                # Penalize a loss on either cohort before choosing a setting.
                obj=weighted+.25*min(0.,*by_cohort.values())
                rows.append(dict(branch=branch,prior=prior,temperature=temp,novelty=novelty,
                         fraction=fraction,gating=gate,**by_cohort,objective=obj))
    grid=pd.DataFrame(rows)
    eligible=grid[grid.objective>=grid.objective.max()-.001]
    # Within one thousandth of the best development gain, prefer mixing independent evidence
    # with the incumbent. Remaining ties use the higher objective.
    balanced=eligible.assign(multi=eligible.branch.isin(["graph_view","three_models"]).astype(int),
                             central=(eligible.fraction-.55).abs()).sort_values(
                                 ["multi","central","objective"],ascending=[False,True,False],kind="stable")
    row=balanced.iloc[0]
    return grid.sort_values("objective",ascending=False),{k:row[k] for k in
           ["branch","prior","temperature","novelty","fraction","gating"]}


def details(data,stage,qs,settings):
    frames=[]; methods=[]
    for (cohort,sp),q in qs.items():
        p=prediction(q,settings)
        score,pos=rr(q,p)
        ref,rpos=rr(q,q["base"])
        original,_=rr(q,q["unadjusted"])
        named=q["truth"]<len(q["labels"])-1
        frames.append(pd.DataFrame(dict(stage=stage,cohort=cohort,species=sp,id=data.meta.id.iloc[q["rows"]].to_numpy(),
             identity=q["identity"],known=named,support=np.where(named,q["counts"][q["truth"]],0),rr=score,
             baseline_rr=ref,unadjusted_rr=original,position=pos,baseline_position=rpos,
             new_first=p.argmax(1)==p.shape[1]-1,baseline_new_first=q["base"].argmax(1)==p.shape[1]-1)))
        for mode in ["direct","graph","view","no_mlp_scores"]:
            x=q["models"][mode]
            decision=branch_distribution(x,.20,1.1,"blend")
            s,_=rr(q,decision)
            methods.append(dict(stage=stage,cohort=cohort,species=sp,method=mode+"_open_set",
                                evaluation="all",n=len(s),map5=s.mean()))
            if mode in ["graph","view"]:
                for name,top in x["bench"].items():
                    score=((top[named]==q["truth"][named,None])/(1.+np.arange(5))).sum(axis=1)
                    methods.append(dict(stage=stage,cohort=cohort,species=sp,method=mode+"_"+name,
                                evaluation="known_only_closed_set",n=len(score),map5=score.mean()))
    return pd.concat(frames,ignore_index=True),pd.DataFrame(methods)


def interval(frame):
    rng=np.random.default_rng(61391)
    totals=np.zeros((2500,2))
    frame=frame.assign(delta=frame.rr-frame.baseline_rr)
    # Resample whole identities within species and cohort to keep repeated sightings together.
    for _,subset in frame.groupby(["species","cohort"]):
        g=subset.groupby("identity").agg(total=("delta","sum"),n=("id","size")).to_numpy()
        draws=rng.integers(0,len(g),(len(totals),len(g)))
        totals+=g[draws].sum(axis=1)
    return np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist()


def summarize(frame):
    rows=[]
    for cohort in ["all",*frame.cohort.unique()]:
        pool=frame if cohort=="all" else frame[frame.cohort==cohort]
        for group,f in [("all",pool),("known",pool[pool.known]),("novel",pool[~pool.known]),
                        ("one_to_four",pool[pool.support.between(1,4)]),
                        ("hyena",pool[pool.species=="hyena"]),("leopard",pool[pool.species=="leopard"])]:
            if not len(f): continue
            lo,hi=interval(f)
            rows.append(dict(stage=f.stage.iloc[0],cohort=cohort,group=group,n=len(f),
              original=f.unadjusted_rr.mean(),incumbent=f.baseline_rr.mean(),candidate=f.rr.mean(),
              delta=(f.rr-f.baseline_rr).mean(),lower=lo,upper=hi,top1=(f.position==1).mean(),
              incumbent_top1=(f.baseline_position==1).mean(),recall5=(f.position<=5).mean(),
              incumbent_recall5=(f.baseline_position<=5).mean()))
    return pd.DataFrame(rows)


def run(data,old,cache,out,stage,base_config):
    out.mkdir(parents=True,exist_ok=True)
    frozen=out/"graph_selection.json"
    required=list(BRANCHES[json.loads(frozen.read_text())["branch"]]) if stage=="test" else None
    qs=prepare(data,old,cache,stage,base_config,required)
    if stage=="develop":
        grid,cfg=select(data,qs)
        grid.to_csv(out/"graph_development_grid.csv",index=False)
        frozen.write_text(json.dumps(cfg,indent=2)+"\n")
    else:
        cfg=json.loads(frozen.read_text())
    if stage!="test":
        frame,methods=details(data,stage,qs,cfg)
        frame.to_csv(out/f"graph_{stage}_queries.csv",index=False)
        methods.to_csv(out/f"graph_{stage}_retrieval.csv",index=False)
        metrics=summarize(frame)
        metrics.to_csv(out/f"graph_{stage}_metrics.csv",index=False)
        print(metrics[metrics.group=="all"].to_string(index=False),flush=True)
        return
    frames=[]; diagnostics=[]
    for (cohort,sp),q in qs.items():
        labels=q["labels"]
        p=prediction(q,cfg)
        guesses=ranked(p,labels)
        before=ranked(q["base"],labels)
        frames.append(pd.DataFrame(dict(id=data.meta.id.iloc[q["rows"]].to_numpy(),
                                        predictions=[" ".join(row) for row in guesses])))
        diagnostics.append(dict(species=sp,n=len(p),first_changed=int((guesses[:,0]!=before[:,0]).sum()),
            list_changed=int((guesses!=before).any(1).sum()),novel_first=int((guesses[:,0]==NEW).sum()),
            baseline_novel_first=int((before[:,0]==NEW).sum())))
    submission=pd.concat(frames).set_index("id").loc[data.sample.id].reset_index()
    validate_submission(data,submission)
    dest=out/"submission_match_graph.csv"
    submission.to_csv(dest,index=False,lineterminator="\n")
    pd.DataFrame(diagnostics).to_csv(out/"graph_test_diagnostics.csv",index=False)
    print("validated",len(submission),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["data","old","cache","output","stage","config"]:
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    run(Catalogue(a.data),Path(a.old),Path(a.cache),Path(a.output),a.stage,
        json.loads(Path(a.config).read_text()))
