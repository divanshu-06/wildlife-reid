"""Fit classical identity, novelty and link models to eight labelled pseudo-query episodes."""
import argparse,hashlib,os,pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from dataset import Catalogue
from model import fit_stage
from sift_fusion import augment,local_evidence
from sift_pairs import PairBank
from sift_store import SiftStore
from episodes import RECIPES

MODES=["global","vlad","ratio","gallery","links","full"]


def load_episodes(cache,stage):
    pseudo,outer,keys=[],[],[]
    for name in [str(i) for i in range(len(RECIPES))]+["evaluate"]:
        with (Path(cache)/"ep"/f"{stage}_{name}.pkl").open("rb") as f:
            key,ep=pickle.load(f)
        keys.append(key)
        if name=="evaluate":
            outer=ep
        else:
            pseudo.extend(ep)
    return pseudo,outer,keys


def fit_modes(data,cache,stage,modes):
    cache=Path(cache)
    d=cache/"fit"
    d.mkdir(exist_ok=True,parents=True)
    pseudo,outer,keys=load_episodes(cache,stage)
    h=hashlib.sha256("|".join(keys).encode())
    for name in ["sift_fit.py","sift_fusion.py","sift_pairs.py","sift_match.py","model.py"]:
        h.update(Path(__file__).with_name(name).read_bytes())
    tag=h.hexdigest()
    bank=None
    measured={}
    records={}
    for mode in dict.fromkeys(modes):
        fn=d/f"{stage}_{mode}.pkl"
        pred=None
        if fn.exists():
            with fn.open("rb") as f:
                old,vals=pickle.load(f)
            if old==tag:
                pred=vals
        if pred is None:
            if mode not in {"global","vlad"} and bank is None:
                bank=PairBank(SiftStore(cache/"store"),cache/"pairs")
                measured={id(e):local_evidence(e,bank) for e in pseudo+outer}
            train=[augment(e,mode,measured.get(id(e))) for e in pseudo]
            ev=[augment(e,mode,measured.get(id(e))) for e in outer]
            result=fit_stage(data,train,ev)
            pred=[(e.species,r,n) for e,r,n in result]
            with NamedTemporaryFile(dir=d,delete=False) as f:
                tmp=f.name
                pickle.dump((tag,pred),f,protocol=5)
            os.replace(tmp,fn)
            del result,train,ev
        records[mode]=pred
        print(stage,mode,"ready",flush=True)
    return outer,records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["data","cache","stage"]:
        p.add_argument("--"+name,required=True)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    a=p.parse_args()
    fit_modes(Catalogue(a.data),a.cache,a.stage,a.modes)
