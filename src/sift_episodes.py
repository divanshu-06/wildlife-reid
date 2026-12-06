"""Expand identity shortlists and enumerate the image pairs required by every episode."""
import argparse,hashlib,os,pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from dataset import Catalogue,make_episode
from episodes import RECIPES,splits,fingerprint
from retrieval import retrieve
from sift_store import SiftStore
from sift_words import make_words


def pair_codes(a,b,n):
    return np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b)


def prepare_episodes(data,store,cache,stage):
    cache=Path(cache)
    gallery,outer=splits(data)[stage]
    words,wkey=make_words(data,store,gallery,outer,cache,stage)
    episodes=[(str(i),*make_episode(data,gallery,seed,u,k)) for i,(seed,u,k) in enumerate(RECIPES)]
    episodes.append(("evaluate",gallery,outer))
    codes=[]
    for name,g,q in episodes:
        key=hashlib.sha256((fingerprint(data,g,q)+wkey).encode()+Path(__file__).read_bytes()).hexdigest()
        path=cache/f"{stage}_{name}.pkl"
        live=None
        if path.exists():
            with path.open("rb") as f:
                k,old=pickle.load(f)
            if k==key:
                live=old
        if live is None:
            live=[retrieve(data,g,q,sp,words=words) for sp in np.unique(data.sp[q])]
            with NamedTemporaryFile(dir=cache,delete=False) as f:
                tmp=f.name
                pickle.dump((key,live),f,protocol=5)
            os.replace(tmp,path)
        for e in live:
            refs=e.gallery_refs
            src=np.broadcast_to(e.rows[:,None,None],refs.shape)
            ok=refs>=0
            codes.append(pair_codes(src[ok],refs[ok],len(data.meta)))
            codes.append(pair_codes(e.rows[:,None],e.rows[e.links],len(data.meta)).ravel())
        print(stage,name,"ready",flush=True)
    unique=np.unique(np.concatenate(codes))
    np.save(cache/(stage+"_pairs.npy"),unique)
    print(stage,len(unique),"pairs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["data","store","cache","stage"]:
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    prepare_episodes(Catalogue(a.data),SiftStore(a.store),a.cache,a.stage)
