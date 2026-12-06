"""Cache local correspondence measurements by unordered image pair."""
import os
if __name__ in {"__main__","__mp_main__"}:
    for setting in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:
        os.environ[setting]="1"
import argparse,hashlib,multiprocessing as mp,time
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from sift_store import SiftStore
from sift_match import FEATURE_NAMES,match


def initialise(path):
    global store
    store=SiftStore(path)
    image.cache_clear()


@lru_cache(maxsize=12000)
def image(i):
    return store[i]


def score_chunk(keys):
    n=len(store.offsets)
    scores=np.empty((len(keys),len(FEATURE_NAMES)),np.float32)
    for row,key in enumerate(keys):
        a,b=divmod(int(key),n)
        scores[row]=match(image(a),image(b))
    return scores


def folder_for(s,cache):
    h=hashlib.sha256(Path(__file__).with_name("sift_match.py").read_bytes())
    h.update(s.metadata["digest"].encode())
    return Path(cache)/h.hexdigest()[:20]


def make_cache(s,cache,pair_file,workers):
    folder=folder_for(s,cache)
    folder.mkdir(exist_ok=True,parents=True)
    old=[]
    for f in sorted(folder.glob("*.npz")):
        with np.load(f) as z:
            old.append(z["keys"])
    needed=np.load(pair_file)
    missing=np.setdiff1d(needed,np.concatenate(old) if old else np.empty(0,np.int64))
    print(Path(pair_file).stem,len(needed),"needed",len(missing),"new",flush=True)
    if not len(missing):
        return
    start=time.monotonic()
    with mp.get_context("spawn").Pool(workers,initializer=initialise,initargs=(s.path,)) as pool:
        for i in range(0,len(missing),8192):
            keys=missing[i:i+8192]
            chunks=[keys[j:j+96] for j in range(0,len(keys),96)]
            vals=np.vstack(pool.map(score_chunk,chunks,chunksize=1))
            if not np.isfinite(vals).all():
                raise ValueError("Nonfinite SIFT score")
            fn=hashlib.sha256(keys.tobytes()).hexdigest()[:24]+".npz"
            with NamedTemporaryFile(dir=folder,delete=False) as f:
                temp=f.name
                np.savez_compressed(f,keys=keys,features=vals)
            os.replace(temp,folder/fn)
            if i%(8192*8)==0 or i+len(keys)==len(missing):
                done=i+len(keys)
                print(done,"of",len(missing),int(done/(time.monotonic()-start)),"pairs/s",flush=True)


class PairBank:
    def __init__(self,s,cache):
        keys,features=[],[]
        for fn in sorted(folder_for(s,cache).glob("*.npz")):
            with np.load(fn) as z:
                keys.append(z["keys"])
                features.append(z["features"])
        k=np.concatenate(keys)
        order=np.argsort(k)
        self.keys=k[order]
        self.values=np.concatenate(features)[order]
        self.size=len(s.offsets)
        if np.any(np.diff(self.keys)<=0):
            raise ValueError("Duplicate cache key")

    def lookup(self,a,b):
        shape=np.broadcast_shapes(a.shape,b.shape)
        valid=np.broadcast_to(b>=0,shape)
        k=(np.minimum(a,b).astype(np.int64)*self.size+np.maximum(a,b))[valid]
        ix=np.searchsorted(self.keys,k)
        if np.any(ix>=len(self.keys)) or np.any(self.keys[ix]!=k):
            raise ValueError("Missing SIFT measurements for this episode")
        out=np.zeros((*shape,self.values.shape[1]),np.float32)
        out[valid]=self.values[ix]
        return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["store","cache","pairs"]:
        p.add_argument("--"+name,required=True)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    make_cache(SiftStore(a.store),a.cache,a.pairs,a.workers)
