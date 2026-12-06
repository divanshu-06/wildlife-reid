"""RootSIFT matching and deterministic similarity and affine RANSAC on supplied points."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

FEATURE_NAMES=("log_min_keypoints","has_descriptors","log_ratio65","log_ratio75",
               "log_ratio85","log_ratio90","ratio75_fraction","log_unique_matches",
               "log_sim_inliers4","log_sim_inliers8","log_affine_inliers6","inlier_fraction",
               "weighted_inliers","coverage")

@dataclass
class LocalFeatures:
    xy: np.ndarray
    root: np.ndarray


def prepare(xy,desc):
    if xy.shape!=(len(desc),2) or desc.shape!=(len(xy),128) or xy.dtype!=np.float32 or desc.dtype!=np.uint8 or not np.isfinite(xy).all():
        raise ValueError("Invalid supplied SIFT arrays.")
    descriptors=desc.astype(np.float32)
    sums=descriptors.sum(axis=1)
    keep=sums>0
    return LocalFeatures(np.ascontiguousarray(xy[keep]),np.ascontiguousarray(np.sqrt(descriptors[keep]/sums[keep,None])))


def proposals(n,size,seed):
    best=min(n,13 if size==2 else 9)
    head=np.array(list(combinations(range(best),size)),dtype=np.int32)
    if n<=best:
        return head
    rng=np.random.default_rng(seed)
    tail=np.sort(rng.integers(n,size=(90,size)),axis=1)
    tail=tail[np.all(np.diff(tail,axis=1)>0,axis=1)]
    return np.vstack([head,tail])


def select_residual(residual,weights,threshold):
    if not len(residual):
        return np.full(len(weights),np.inf,dtype=np.float32)
    support=np.maximum(1-(residual/threshold)**2,0)@weights
    return residual[np.argmax(support)]


def similarity_residual(p,t,weights):
    pp=p[:,0]+1j*p[:,1]
    tt=t[:,0]+1j*t[:,1]
    first,second=proposals(len(p),2,1719).T
    delta,mapped=pp[second]-pp[first],tt[second]-tt[first]
    valid=(np.abs(delta)>=6)&(np.abs(mapped)>=6)
    a=mapped[valid]/delta[valid]
    origin=first[valid]
    scale=np.abs(a)
    ok=(scale>=.18)&(scale<=5.5)
    a,scale,origin=a[ok],scale[ok],origin[ok]
    b=tt[origin]-a*pp[origin]
    errors=np.abs(a[:,None]*pp+b[:,None]-tt)/np.sqrt(scale[:,None])
    return select_residual(errors,weights,8.)


def affine_residual(p,t,weights):
    i,j,k=proposals(len(p),3,4073).T
    src=np.stack([p[j]-p[i],p[k]-p[i]],axis=1)
    dst=np.stack([t[j]-t[i],t[k]-t[i]],axis=1)
    ok=(np.abs(np.linalg.det(src))>=36)&(np.abs(np.linalg.det(dst))>=36)
    if not ok.any():
        return np.full(len(p),np.inf,dtype=np.float32)
    m=np.linalg.solve(src[ok],dst[ok])
    sv=np.linalg.svd(m,compute_uv=False)
    keep=(sv[:,0]<=6)&(sv[:,1]>=.15)&(sv[:,0]<5*sv[:,1])
    m,origins=m[keep],i[ok][keep]
    predicted=(p[None]-p[origins,None])@m+t[origins,None]
    scale=np.abs(np.linalg.det(m))**.25
    errors=np.linalg.norm(predicted-t,axis=2)/scale[:,None]
    return select_residual(errors,weights,6.)


def match(a,b):
    n,m=len(a.xy),len(b.xy)
    values=np.zeros(len(FEATURE_NAMES),dtype=np.float32)
    values[0]=np.log1p(min(n,m))
    if min(n,m)<2:
        return values
    values[1]=1.
    sim=a.root@b.root.T
    forward,back=sim.argmax(axis=1),sim.argmax(axis=0)
    ii=np.flatnonzero(back[forward]==np.arange(n))
    jj=forward[ii]
    best=sim[ii,jj].copy()
    sim[ii,jj]=-np.inf
    runner_up=np.maximum(sim[ii].max(axis=1),sim[:,jj].max(axis=0))
    d1=np.maximum(1.-best,0.)
    d2=np.maximum(1.-runner_up,0.)
    ratio=np.sqrt(np.divide(d1,d2,out=np.ones_like(d1),where=d2>1e-7))
    counts=np.array([(ratio<v).sum() for v in [.65,.75,.85,.90]])
    values[2:6]=np.log1p(counts)
    values[6]=counts[1]/np.sqrt(n*m)
    good=np.flatnonzero(ratio<.90)
    if len(good)<3:
        values[7]=np.log1p(len(good))
        return values
    good=good[np.argsort(ratio[good],kind="stable")]
    p,t=a.xy[ii[good]],b.xy[jj[good]]
    _,left=np.unique(np.rint(p).astype(np.int16),axis=0,return_index=True)
    _,right=np.unique(np.rint(t).astype(np.int16),axis=0,return_index=True)
    keep=np.intersect1d(left,right,assume_unique=True)
    p,t,good=p[keep],t[keep],good[keep]
    values[7]=np.log1p(len(good))
    if len(good)<3:
        return values
    weights=np.clip((.96-ratio[good])/.30,.12,1.)
    err=similarity_residual(p,t,weights)
    verified=err<=8
    values[8:10]=np.log1p([(err<=4).sum(),verified.sum()])
    if len(good)>=4:
        mask=affine_residual(p,t,weights)<=6
        values[10]=np.log1p(mask.sum())
        if mask.sum()>=4 and weights[mask].sum()>weights[verified].sum():
            verified=mask
    values[11]=verified.mean()
    values[12]=np.log1p(weights[verified].sum())
    if verified.sum()>=3:
        def fraction(points,all_xy):
            return np.prod(np.ptp(points,axis=0)/np.maximum(np.ptp(all_xy,axis=0),1.))
        values[13]=np.sqrt(fraction(p[verified],a.xy)*fraction(t[verified],b.xy))
    return values
