"""Select on one panel, freeze a single challenger and evaluate once on held-out panels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit,logit

from dataset import Catalogue,NEW,validate_submission
from graph_trials import prepare,prediction,normalize,read_pickle,rr
from sift_evaluation import ranked


def incidence(path,rows):
    with np.load(path) as z:
        if not np.array_equal(z["rows"],rows):
            raise ValueError("Query links do not align with probability rows")
        a=sparse.csr_matrix((z["probability"],(z["src"],z["dst"])),shape=(len(rows),len(rows)))
    # Reciprocal neighbours support one another. A one-way link carries less evidence.
    both=a.minimum(a.T)
    a=(.56*both+.44*a.maximum(a.T)).tocsr()
    a.data=np.maximum((a.data-.38)/.62,0.)**2
    a.eliminate_zeros()
    return a


def posterior_mix(inc,kernel,fraction,novelty):
    if fraction==0:
        return inc.copy()
    a=normalize(inc[:,:-1])
    b=normalize(kernel["rank"]**(1./.95))
    conditional=(1-fraction)*a+fraction*b
    pnew=inc[:,-1]
    if novelty=="partial":
        balanced=.6*kernel["linear"]+.4*kernel["tree"]
        alternative=expit(logit(np.clip(balanced,1e-5,1-1e-5))+logit(.22))
        pnew=(1-.5*fraction)*pnew+.5*fraction*alternative
    return np.column_stack([(1-pnew[:,None])*conditional,pnew]).astype(np.float32)


def message_scores(p,adj,counts,mode):
    if mode=="off":
        return p
    ix=p.argmax(axis=1)
    strength=p.max(1)
    coordination=adj.tocoo(copy=True)
    i,j=coordination.row,coordination.col
    conflict=(ix[i]!=ix[j]) & (ix[i]!=p.shape[1]-1) & (ix[j]!=p.shape[1]-1)
    coordination.data*=np.where(conflict,1-.82*strength[i]*strength[j],1.)
    a=coordination.tocsr()
    degree=np.asarray(a.sum(axis=1)).ravel()
    # An uncertain image and a duplicate-rich burst should have limited influence.
    confidence=.30+1.9*p[:,:-1].max(1)**1.45+.8*p[:,-1]**1.45
    a=a.multiply((confidence/np.sqrt(1+degree))[None,:]).tocsr()
    total=np.asarray(a.sum(axis=1)).ravel()
    self_weight=.57+.55*strength
    if mode=="mean":
        answer=p.copy()
        for _ in range(2):
            answer=(self_weight[:,None]*p+a@answer)/(self_weight+total)[:,None]
        return normalize(answer)
    if mode!="likelihood":
        raise ValueError(mode)
    # Use gallery support to express each donor's evidence relative to a weak identity prior.
    named=normalize(p[:,:-1])
    prior=np.maximum(counts[:-1],1.)**.32
    prior=prior/prior.sum()
    named_weights=a.multiply((1-p[:,-1])[None,:]).tocsr()
    mass=np.asarray(named_weights.sum(1)).ravel()
    distrib=normalize(named_weights@named)
    trust=np.minimum(.72,mass/(mass+self_weight))
    log_ratio=np.clip(np.log(.23+.77*named/np.maximum(prior,1e-9)),-1.45,3.)
    factor=(named_weights@log_ratio)/np.maximum(mass[:,None],1e-7)
    expansion=(1-.38*trust[:,None])*named+.38*trust[:,None]*distrib
    conditional=normalize(expansion*np.exp(.9*trust[:,None]*factor))
    # Novelty is a separate variable. Pool clipped odds only across verified encounters.
    odds=np.clip(logit(np.clip(p[:,-1],1e-5,1-1e-5)),-4.5,4.5)
    alpha=np.minimum(.65,total/(total+self_weight))
    peer=(a@odds)/np.maximum(total,1e-7)
    new=expit(logit(np.clip(p[:,-1],1e-7,1-1e-7))+alpha*(peer-odds))
    return np.column_stack([(1-new[:,None])*conditional,new]).astype(np.float32)


def full_output(q,cfg):
    p=posterior_mix(q["s3"],q["kernel"],cfg["kernel_fraction"],cfg["novelty_mode"])
    return message_scores(p,q["adj"],q["counts"],cfg["message_mode"])


def conditions(protocol):
    for fraction in protocol["kernel_fractions"]:
        for novelty in (protocol["novelty_modes"] if fraction else ["preserve"]):
            for mode in protocol["message_modes"]:
                yield dict(kernel_fraction=fraction,novelty_mode=novelty,message_mode=mode)


def case_rows(data,q,panel,sp,p):
    r,rank=rr(q,p)
    base,base_rank=rr(q,q["s3"])
    return pd.DataFrame(dict(panel=panel,species=sp,id=data.meta.id.iloc[q["rows"]].to_numpy(),
        identity=q["identity"],known=q["known"],support=np.where(q["known"],q["counts"][q["truth"]],0),
        baseline_rr=base,rr=r,delta=r-base,baseline_rank=base_rank,rank=rank,
        baseline_first=q["labels"][q["s3"].argmax(1)],first=q["labels"][p.argmax(1)]))


def simulated(frame,species_weights,novel_rate):
    if novel_rate is None:
        return frame.delta.mean()
    value=0.
    for sp,w in species_weights.items():
        sub=frame[frame.species==sp]
        value+=w*((1-novel_rate)*sub[sub.known].delta.mean()+novel_rate*sub[~sub.known].delta.mean())
    return value


def assemble(data,old,cache,stage,resources,cohorts):
    settings=json.loads((resources/"graph_selection.json").read_text())
    cfg=json.loads((resources/"sift_selection.json").read_text())
    query=prepare(data,old,cache,stage,cfg,required=["graph"])
    models=read_pickle(cache/stage/"witness/kernel.pkl")
    results={}
    for (panel,sp),q in query.items():
        if panel not in cohorts:
            continue
        k=models[panel,sp]
        if not np.array_equal(k["labels"],q["labels"][:-1]) or not np.array_equal(k["rows"],q["rows"]):
            raise ValueError("Class or query order differs between methods")
        q["kernel"]=k
        q["s3"]=prediction(q,settings)
        q["adj"]=incidence(cache/stage/"graph"/f"affinity_{panel}_{sp}.npz",q["rows"])
        results[panel,sp]=q
    return results


def select_setting(data,records,protocol,out):
    weights=data.test.species.value_counts(normalize=True).to_dict()
    rows=[]
    for cfg in conditions(protocol):
        cases=pd.concat([case_rows(data,q,p,sp,full_output(q,cfg)) for (p,sp),q in records.items()])
        native,low,high=[simulated(cases,weights,s) for s in [None,.15,.5]]
        obj=(native+low+high)/3+.4*min(0.,low,high,native)
        rows.append(dict(**cfg,base=cases.baseline_rr.mean(),candidate=cases.rr.mean(),
                         native=native,low_novelty=low,high_novelty=high,known=cases[cases.known].delta.mean(),
                         novel=cases[~cases.known].delta.mean(),objective=obj))
    grid=pd.DataFrame(rows).sort_values("objective",ascending=False,kind="stable")
    eligible=grid[grid.objective>=grid.objective.max()-.001].copy()
    eligible["message_complexity"]=eligible.message_mode.map({"off":0,"mean":1,"likelihood":2})
    row=eligible.sort_values(["kernel_fraction","message_complexity","objective"],ascending=[True,True,False],kind="stable").iloc[0]
    cfg={k:row[k] for k in ["kernel_fraction","novelty_mode","message_mode"]}
    grid.to_csv(out/"robust_selection_grid.csv",index=False)
    (out/"robust_selection.json").write_text(json.dumps(cfg,indent=2)+"\n")
    return cfg


def paired_ci(case):
    rng=np.random.default_rng(499721)
    totals=np.zeros((5000,2),np.float64)
    for _,f in case.groupby(["panel","species"]):
        g=f.groupby("identity").agg(delta=("delta","sum"),n=("id","size")).to_numpy()
        totals+=g[rng.integers(len(g),size=(len(totals),len(g)))].sum(axis=1)
    return np.quantile(totals[:,0]/totals[:,1],[.025,.975])


def summary(frames):
    records=[]
    for panel,frame in frames.items():
        groups={"all":frame,"known":frame[frame.known],"new":frame[~frame.known],
                "hyena":frame[frame.species=="hyena"],"leopard":frame[frame.species=="leopard"],
                "gallery_1_to_4":frame[frame.support.between(1,4)]}
        for name,g in groups.items():
            if g.empty:
                continue
            lo,hi=paired_ci(g)
            records.append(dict(panel=panel,group=name,n=len(g),identities=g.identity.nunique(),
                baseline=g.baseline_rr.mean(),candidate=g.rr.mean(),delta=g.delta.mean(),ci_low=lo,ci_high=hi,
                baseline_top1=(g.baseline_rank==1).mean(),candidate_top1=(g["rank"]==1).mean(),
                baseline_recall5=(g.baseline_rank<=5).mean(),candidate_recall5=(g["rank"]<=5).mean(),
                improved=int((g.delta>0).sum()),worsened=int((g.delta<0).sum()),
                first_changed=int((g.baseline_first!=g["first"]).sum())))
    return pd.DataFrame(records)


def audit(data,records,cfg,out):
    frames={}
    for (panel,sp),q in records.items():
        frames.setdefault(panel,[]).append(case_rows(data,q,panel,sp,full_output(q,cfg)))
    frames={k:pd.concat(v,ignore_index=True) for k,v in frames.items()}
    cases=pd.concat(list(frames.values()),ignore_index=True)
    cases.to_csv(out/"robust_audit_queries.csv",index=False)
    primary=pd.concat([frames["ordinary"],frames["shifted"]])
    frames["primary"]=primary
    metrics=summary(frames)
    metrics.to_csv(out/"robust_audit_metrics.csv",index=False)
    weights=data.test.species.value_counts(normalize=True).to_dict()
    sc=[]
    for k,f in frames.items():
        for rate in [.15,.5]:
            sc.append(dict(panel=k,novel_rate=rate,delta=simulated(f,weights,rate)))
    pd.DataFrame(sc).to_csv(out/"robust_novelty_sensitivity.csv",index=False)
    def lookup(panel,group):
        return metrics[(metrics.panel==panel)&(metrics.group==group)].iloc[0]
    checks=dict(ordinary_positive=lookup("ordinary","all").delta>0,shifted_positive=lookup("shifted","all").delta>0,
                primary_interval_positive=lookup("primary","all").ci_low>0,untouched_nonnegative=lookup("untouched","all").delta>=0,
                novel_within_margin=lookup("primary","new").delta>=-.005,
                robust_to_novelty=all(row["delta"]>=0 for row in sc if row["panel"]=="primary"))
    disposition="promote" if all(checks.values()) else ("experimental" if lookup("primary","all").delta>0 else "retain")
    result={"decision":disposition,"gates":{k:bool(v) for k,v in checks.items()}}
    (out/"robust_decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(metrics[metrics.group=="all"].to_string(index=False),result,flush=True)


def anchor_incumbent(score, labels, ranked_labels):
    """Keep the frozen predecessor's saved top five and use its refit for score magnitudes."""
    old=np.argsort(-score,axis=1,kind="stable")
    requested=np.searchsorted(labels,ranked_labels)
    if not np.array_equal(labels[requested],ranked_labels):
        raise ValueError("Archived identity outside the current catalogue")
    changed=np.flatnonzero((old[:,:5]!=requested).any(1))
    anchored=score.copy()
    for i in changed:
        desired=np.r_[requested[i],old[i,~np.isin(old[i],requested[i])]]
        value=score[i,old[i]].copy()
        for j in range(4,-1,-1):
            if value[j]<=value[j+1]:
                value[j]=np.nextafter(value[j+1],np.float32(np.inf))
        anchored[i,desired]=value
    if not np.array_equal(ranked(anchored,labels),ranked_labels):
        raise ValueError("Could not preserve the predecessor's submitted label order")
    return anchored


def export(data,qs,cfg,out,reference):
    rows=[]; stats=[]; rebuilt=[]
    recorded=pd.read_csv(reference)
    validate_submission(data,recorded)
    prior=recorded.set_index("id").predictions
    for (_,sp),q in qs.items():
        ids=data.meta.id.iloc[q["rows"]].to_numpy()
        before=ranked(q["s3"],q["labels"])
        anchored=anchor_incumbent(q["s3"],q["labels"],np.stack(prior.loc[ids].str.split()))
        p=full_output(dict(q,s3=anchored),cfg)
        guess=ranked(p,q["labels"])
        rows+=list(zip(ids,[" ".join(v) for v in guess]))
        rebuilt+=list(zip(ids,[" ".join(v) for v in before]))
    frame=pd.DataFrame(rows,columns=["id","predictions"]).set_index("id").loc[data.sample.id].reset_index()
    validate_submission(data,frame)
    by_id=dict(rebuilt)
    if not frame.id.equals(recorded.id):
        raise ValueError("Reference CSV differs in order")
    prev=np.stack(recorded.predictions.str.split())
    predicted=np.stack(frame.predictions.str.split())
    original=np.array([by_id[i].split() for i in frame.id])
    for name in ["all",*sorted(set(data.test.species))]:
        keep=np.ones(len(frame),bool) if name=="all" else (data.test.species.to_numpy()==name)
        a,b,c=prev[keep],predicted[keep],original[keep]
        stats.append(dict(species=name,n=len(a),first_changed=(a[:,0]!=b[:,0]).sum(),list_changed=(a!=b).any(1).sum(),
                         new_to_named=((a[:,0]==NEW)&(b[:,0]!=NEW)).sum(),
                         named_to_new=((a[:,0]!=NEW)&(b[:,0]==NEW)).sum(),
                         new_first=(b[:,0]==NEW).sum(),reference_new_first=(a[:,0]==NEW).sum(),
                         reproduced_s3_first_diffs=(a[:,0]!=c[:,0]).sum(),reproduced_s3_list_diffs=(a!=c).any(1).sum()))
    pd.DataFrame(stats).to_csv(out/"robust_test_diagnostics.csv",index=False)
    path=out/"submission_consensus.csv"
    frame.to_csv(path,index=False,lineterminator="\n")
    print(stats[0],"SHA-256",hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


def main():
    p=argparse.ArgumentParser()
    for k in ["data","old","cache","output","resources"]:
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--stage",choices=["select","audit","final"],required=True)
    p.add_argument("--reference",type=Path)
    a=p.parse_args()
    out=a.output;out.mkdir(exist_ok=True,parents=True)
    data=Catalogue(a.data)
    protocol=json.loads((a.resources/"robustness_protocol.json").read_text())
    if a.stage=="select":
        qs=assemble(data,a.old,a.cache,"robust",a.resources,["selection"])
        cfg=select_setting(data,qs,protocol,out)
        print(cfg,flush=True)
    elif a.stage=="audit":
        cfg=json.loads((out/"robust_selection.json").read_text())
        qs=assemble(data,a.old,a.cache,"robust",a.resources,["ordinary","shifted","untouched"])
        audit(data,qs,cfg,out)
    else:
        if not a.reference:
            raise ValueError("Supply the previous match-graph CSV for direct comparison")
        cfg=json.loads((out/"robust_selection.json").read_text())
        qs=assemble(data,a.old,a.cache,"test",a.resources,["competition"])
        export(data,qs,cfg,out,a.reference)


if __name__=="__main__":
    main()
