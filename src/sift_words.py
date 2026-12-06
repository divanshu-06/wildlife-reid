"""Fit a 32-word RootSIFT vocabulary on the intersection of all inner galleries."""
import hashlib
from pathlib import Path
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from dataset import make_episode
from episodes import RECIPES


def make_words(data,store,gallery,query,folder,stage):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    anchors=gallery
    for seed,u,k in RECIPES:
        inner,_=make_episode(data,gallery,seed,u,k)
        anchors=np.intersect1d(anchors,inner)
    rows=np.sort(np.r_[gallery,query])
    h=hashlib.sha256(Path(__file__).read_bytes())
    h.update(store.metadata["digest"].encode())
    h.update(data.data_digest)
    h.update(anchors.tobytes())
    h.update(rows.tobytes())
    tag=h.hexdigest()
    path=folder/(stage+"_words.npz")
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            if f["tag"].item()==tag:
                return {k:f[k] for k in ["vlad","bow","counts","anchors","sample_size"]},tag
    rng=np.random.default_rng(191)
    vectors=[]
    for i in anchors:
        root=store[i].root
        take=min(len(root),300)
        if take:
            vectors.append(root[rng.choice(len(root),take,replace=False)])
    sample=np.vstack(vectors)
    if len(sample)>110000:
        sample=sample[rng.choice(len(sample),110000,replace=False)]
    model=MiniBatchKMeans(n_clusters=32,batch_size=1024,n_init=2,max_iter=60,max_no_improvement=12,random_state=191)
    model.fit(sample)
    centers=model.cluster_centers_
    vlad=np.zeros((len(data.meta),centers.size),np.float32)
    bow=np.zeros((len(data.meta),len(centers)),np.float32)
    counts=np.zeros(len(data.meta),np.int32)
    bias=.5*np.einsum("ij,ij->i",centers,centers)
    for chunk in np.array_split(rows,max(1,(len(rows)+15)//16)):
        descs=[store[i].root for i in chunk]
        roots=np.concatenate(descs,axis=0)
        assignments=np.argmax(roots@centers.T-bias,axis=1)
        off=0
        for i,desc in zip(chunk,descs):
            n=len(desc)
            counts[i]=n
            if not n:
                continue
            words=assignments[off:off+n]
            off+=n
            hist=np.bincount(words,minlength=len(centers)).astype(np.float32)
            bow[i]=np.sqrt(hist/n)
            group=np.argsort(words,kind="stable")
            active=np.flatnonzero(hist)
            starts=np.r_[0,np.cumsum(hist[active].astype(int))[:-1]]
            residual=np.zeros_like(centers)
            residual[active]=np.add.reduceat(desc[group],starts,axis=0)-hist[active,None]*centers[active]
            residual=normalize(residual,norm="l2",copy=False)
            vlad[i]=(np.sign(residual)*np.sqrt(np.abs(residual))).ravel()
    vlad=normalize(vlad,norm="l2",copy=False)
    result=dict(vlad=vlad,bow=bow,counts=counts,anchors=anchors,sample_size=np.array(len(sample)))
    np.savez(path,tag=tag,**result)
    print(stage,"vocabulary",len(anchors),len(sample),flush=True)
    return result,tag
