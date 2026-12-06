"""Validate the supplied SIFT files and build a shared, read-only array cache."""
import argparse,hashlib,json,shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sift_match import prepare,LocalFeatures


def archives(folder,split):
    d=Path(folder)
    for name in [f"sift_features_{split}.npz",f"sift_features_{split}.npz.zip"]:
        if (d/name).exists():
            return [d/name]
    parts=sorted(d.glob(f"sift_{split}_part_*_of_*.zip"))
    if not parts:
        raise FileNotFoundError(f"Missing supplied {split} SIFT archive")
    return parts


def open_npz(stack,path):
    z=stack.enter_context(ZipFile(path))
    names=[n for n in z.namelist() if not n.startswith("__MACOSX/")]
    if any(n.endswith(".npy") for n in names):
        return stack.enter_context(np.load(path,allow_pickle=False))
    inner=[n for n in names if n.endswith(".npz")]
    if len(inner)!=1:
        raise ValueError("Unrecognized SIFT archive "+str(path))
    tmp=Path(stack.enter_context(TemporaryDirectory()))/"data.npz"
    with z.open(inner[0]) as a,tmp.open("wb") as b:
        shutil.copyfileobj(a,b)
    return stack.enter_context(np.load(tmp,allow_pickle=False))


class SiftStore:
    def __init__(self,path):
        self.path=Path(path)
        self.offsets=np.load(self.path/"offsets.npy",mmap_mode="r")
        self.xy=np.load(self.path/"xy.npy",mmap_mode="r")
        self.root=np.load(self.path/"root.npy",mmap_mode="r")
        self.metadata=json.loads((self.path/"metadata.json").read_text())

    def __getitem__(self,i):
        a,b=self.offsets[i]
        return LocalFeatures(self.xy[a:b],self.root[a:b])


def build(data,folder,cache):
    cache=Path(cache)
    cache.mkdir(exist_ok=True,parents=True)
    keys=[pd.read_csv(Path(data)/(s+".csv"),dtype=str).id.tolist() for s in ["train","test"]]
    sources=[archives(folder,s) for s in ["train","test"]]
    hashes={}
    for group in sources:
        for p in group:
            with p.open("rb") as f:
                hashes[p.name]=hashlib.file_digest(f,"sha256").hexdigest()
    tag=hashlib.sha256(json.dumps([hashes,keys,"rootsift-v1"],sort_keys=True).encode()).hexdigest()
    marker=cache/"metadata.json"
    if marker.exists() and json.loads(marker.read_text())["digest"]==tag:
        return SiftStore(cache)
    marker.unlink(missing_ok=True)
    with ExitStack() as stack:
        lookup,counts={},[]
        for ids,group in zip(keys,sources):
            seen=set()
            for p in group:
                z=open_npz(stack,p)
                names=set(z.files)
                imgs={k[:-3] for k in names if k.endswith("_xy")}
                if names!={i+s for i in imgs for s in ["_xy","_desc"]} or imgs&seen or len(names)!=len(z.files):
                    raise ValueError("Unexpected, missing or duplicate array in "+str(p))
                lookup.update(dict.fromkeys(imgs,z))
                seen.update(imgs)
            if seen!=set(ids):
                raise ValueError("Mismatch between SIFT and CSV IDs")
            counts.extend(len(lookup[i][i+"_xy"]) for i in ids)
        total=sum(counts)
        root=np.lib.format.open_memmap(cache/"root.npy",mode="w+",dtype="float32",shape=(total,128))
        xy=np.lib.format.open_memmap(cache/"xy.npy",mode="w+",dtype="float32",shape=(total,2))
        offsets=np.empty((sum(map(len,keys)),2),dtype=np.int64)
        offset=0
        for j,i in enumerate(keys[0]+keys[1]):
            z=lookup[i]
            features=prepare(z[i+"_xy"],z[i+"_desc"])
            end=offset+len(features.xy)
            root[offset:end],xy[offset:end]=features.root,features.xy
            offsets[j]=[offset,end]
            offset=end
        root.flush()
        xy.flush()
        np.save(cache/"offsets.npy",offsets)
    info=dict(digest=tag,source_sha256=hashes,input_keypoints=total,usable=offset)
    for s,c in zip(["train","test"],[counts[:len(keys[0])],counts[len(keys[0]):]]):
        info[s]=dict(images=len(c),keypoints=sum(c),empty=c.count(0),under_50=sum(n<50 for n in c),maximum=max(c))
    marker.write_text(json.dumps(info,indent=2)+"\n")
    return SiftStore(cache)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ["data","archives","cache"]:
        p.add_argument("--"+key,required=True)
    a=p.parse_args()
    print(build(a.data,a.archives,a.cache).metadata)
