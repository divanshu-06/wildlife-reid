"""Regenerate the selected V3, V5 and V8 rankings using only measurements from this run."""
import json,sys,hashlib
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import pandas as pd
from dataset import Catalogue,validate_submission
from graph_trials import prepare,prediction,read_pickle
from robust_choice import full_output,incidence,anchor_incumbent
from rank_rules import Ranking,Rule
from sift_store import SiftStore
def initialize(path):
    global STORE
    STORE=SiftStore(path)

def describe(task):
    row,refs=task
    cap=len(refs);out=np.zeros((cap,10),dtype=np.float32)
    query=STORE[row]
    if len(query.root)<3:return out
    _,ii=np.unique(np.rint(query.xy).astype(np.int32),axis=0,return_index=True)
    z=np.ascontiguousarray(query.root[ii]);coord=query.xy[ii]
    norm=(coord-coord.min(0))/np.maximum(np.ptp(coord,axis=0),1.)
    grid=np.minimum((norm*4).astype(int),3);cell=4*grid[:,0]+grid[:,1]
    vals=np.full((cap,len(z),3),-1.,np.float32)
    for c,ids in enumerate(refs):
        for j,r in enumerate(ids):
            ref=STORE[r]
            if len(ref.root):
                vals[c,:,j]=(z@ref.root.T).max(1)
    vv=np.sort(vals,axis=2)
    dist=np.maximum(1-vv[:,:,-1],1e-6)
    winner=dist.argmin(0);ix=np.arange(len(z))
    ordered=np.partition(dist,1,axis=0)
    best,second=ordered[:2]
    strength=1-np.sqrt(np.minimum(1,best/np.maximum(second,1e-6)))
    repeat=1-np.sqrt(np.minimum(1,np.maximum(1-vv[winner,ix,-2],1e-6)/np.maximum(second,1e-6)))
    for i in np.unique(winner):
        m=winner==i;r=strength[m];t=repeat[m]
        good=r>.12
        # Cap votes per spatial cell to damp repeated local texture.
        bins=np.bincount(cell[m],weights=np.maximum(r-.055,0),minlength=16)
        out[i]=[np.log1p((r>.08).sum()),np.log1p((r>.18).sum()),np.log1p((r>.30).sum()),
                np.log1p(np.maximum(r-.06,0).sum()),np.log1p(np.minimum(bins,1.8).sum()),
                np.log1p((t>.045).sum()),np.log1p((t>.13).sum()),np.log1p(np.unique(cell[m][good]).size),
                max(r),np.log1p(((best[m]<.13)&good).sum())]
    return out

def predict(d,cfg):
    method,a,_=cfg
    if method=="v5":return d["v5"]
    z=d["evidence"];valid=d["mask"];ind=d["index"];labels=d["labels"];isnew=ind==len(labels)-1
    # A vote must beat descriptors from rival identities. Weight high ratio-test and
    # spatially distributed evidence; repeated support uses a second gallery image.
    signal=.44*z[:,:,2]+.36*z[:,:,4]+.34*z[:,:,6]+.14*z[:,:,7]+.16*z[:,:,9]
    rank=np.argsort(-np.where(valid&~isnew,signal,-1),axis=1,kind="stable")
    best=np.take_along_axis(signal,rank[:,:1],axis=1)
    second=np.take_along_axis(signal,rank[:,1:2],axis=1)
    ix=np.arange(len(z));top=rank[:,0];v=z[ix,top]
    ok=(v[:,1]>=np.log(3)-1e-6)&(v[:,7]>=np.log(3)-1e-6)
    if method=="corroborated":
        ok &= (v[:,6]>=np.log(3)-1e-6)|(v[:,2]>=np.log(6)-1e-6)
    delta=np.zeros_like(signal);delta[ix,top]=np.minimum(4.,(best-second)[:,0])*ok
    if method=="unseen_rival":delta[:,:5]=0
    if method=="position":
        # Mature geometric evidence already receives substantial weight in the first two ranks.
        delta[:,:2]*=.45
    scores=np.log(np.maximum(d["anchor"],1e-12))+a*delta
    if method in ("new_fixed","tail"):
        slots=d["v5"]=="new_individual"
        if method=="tail":scores[:,0]=np.where(slots[:,0],scores[:,0],100)
        order=np.argsort(-np.where(valid&~isnew,scores,-1e3),axis=1,kind="stable")[:,:5]
        pos=np.maximum(np.cumsum(~slots,axis=1)-1,0)
        top=labels[np.take_along_axis(ind,np.take_along_axis(order,pos,axis=1),axis=1)]
        return np.where(slots,"new_individual",top)
    order=np.argsort(-np.where(valid,scores,-1e3),axis=1,kind="stable")[:,:5]
    return labels[np.take_along_axis(ind,order,axis=1)]

def measure(data,cache,sp,q,src,old,pool):
    gallery=data.train_ix
    rows=q["rows"];g=gallery[data.sp[gallery]==sp]
    classes=q["labels"];oc=np.searchsorted(classes,data.y[g])
    order=np.argsort(-src,axis=1,kind="stable")[:,:12]
    species_ids=np.flatnonzero(data.sp==sp);lut=np.searchsorted(species_ids,np.r_[rows,g]);n=len(rows)
    visual=np.load(cache/"visual"/f"{sp}_asmk.npy",mmap_mode="r")[np.ix_(lut[:n],lut[n:])]
    def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    cos=unit(data.x[rows])@unit(data.x[g]).T
    groups=[np.flatnonzero(oc==i) for i in range(len(classes)-1)]
    one=np.stack([visual[:,s].max(1) for s in groups],axis=1)
    vn=np.argsort(-one,axis=1,kind="stable")[:,:3]
    idx=np.zeros((n,16),np.int16);mask=np.zeros(idx.shape,bool);tasks=[]
    for i in range(n):
        _,first=np.unique(np.r_[order[i],vn[i],len(classes)-1],return_index=True)
        ids=np.r_[order[i],vn[i],len(classes)-1][np.sort(first)]
        idx[i,:len(ids)]=ids;mask[i,:len(ids)]=True
        refs=[]
        for c in ids:
            if c==len(classes)-1:refs.append([]);continue
            h=groups[c];v=visual[i,h];s=cos[i,h]
            bestv=np.argsort(-v,kind="stable")[:3]
            bests=np.argsort(-s,kind="stable")[:3]
            # Best SIFT hit, best global hit, then next independent exemplar.
            r=np.r_[bestv[0],bests[0],bestv,bests]
            _,keep=np.unique(r,return_index=True)
            refs.append(g[h[r[np.sort(keep)[:3]]]].tolist())
        tasks.append((rows[i],refs))
    vals=np.zeros((*idx.shape,10),np.float32)
    for i,value in enumerate(pool.imap(describe,tasks,chunksize=6)):vals[i,:len(value)]=value
    assert np.array_equal(classes[idx[:,:5]],old)
    return predict(dict(v5=old, evidence=vals, mask=mask, index=idx, labels=classes,
                        anchor=np.take_along_axis(src,idx,axis=1)),("position",.5,0.))

def main(data_dir,cache,out):
    data=Catalogue(data_dir)
    settings=Path(__file__).resolve().parent.parent/"configs"
    def config(name):return json.loads((settings/(name+"_selection.json")).read_text())
    qs=prepare(data,cache,cache,"test",config("sift"),required=["graph"])
    rerank_cache=cache/"rerank"
    rerank=prepare(data,cache,rerank_cache,"test",config("sift"),required=["graph"])
    kernels=read_pickle(cache/"test/witness/kernel.pkl")
    result={version: [] for version in (3,5,8)}
    for (panel,sp),q in qs.items():
        ids=data.meta.id.to_numpy()[q["rows"]];labels=q["labels"]
        q["s3"]=prediction(q,config("graph"))
        q["kernel"]=kernels[panel,sp]
        assert np.array_equal(q["kernel"]["rows"],q["rows"]) and np.array_equal(q["kernel"]["labels"],labels[:-1])
        aff=cache/"test/graph"/f"affinity_{panel}_{sp}.npz"
        q["adj"]=incidence(aff,q["rows"])
        stages=[q["unadjusted"],q["base"],q["s3"],full_output(q,config("robust"))]
        ranks=np.array([np.argsort(-m,axis=1,kind="stable")[:,:5] for m in stages])
        late=rerank[panel,sp]
        assert np.array_equal(late["rows"],q["rows"]) and np.array_equal(late["labels"],labels)
        with np.load(rerank_cache/"test/graph"/f"affinity_{panel}_{sp}.npz") as z:
            assert np.array_equal(z["rows"],q["rows"])
            r=Ranking(dict(ranks=ranks,labels=labels,counts=q["counts"],src=z["src"],dst=z["dst"],affinity=z["probability"]))
        old=labels[r.apply(Rule("peer_abundance",1.4,.95,True))]
        v8=old
        if sp=="leopard":
            src=anchor_incumbent(prediction(late, config("graph")),labels,old)
            with get_context("spawn").Pool(4,initializer=initialize,initargs=(cache/"store",)) as pool:
                v8=measure(data,cache,sp,q,src,old,pool)
        for version,guesses in ((3,labels[ranks[2]]),(5,old),(8,v8)):
            result[version].extend(zip(ids,[" ".join(v) for v in guesses]))
    out.mkdir(parents=True,exist_ok=True)
    for i,rows in result.items():
        frame=pd.DataFrame(rows,columns=["id","predictions"]).set_index("id").loc[data.sample.id].reset_index()
        validate_submission(data,frame)
        path=out/f"submission_v{i}.csv"
        frame.to_csv(path,index=False,lineterminator="\n")
        print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=="__main__": main(*map(Path,sys.argv[1:4]))
