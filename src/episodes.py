"""Construct and cache independent development, audit, and final retrieval episodes."""
import argparse
import hashlib
import os
import pickle
import time
from tempfile import NamedTemporaryFile
from pathlib import Path
import numpy as np
from dataset import Catalogue, make_episode
from retrieval import retrieve

# Support-stratified unknown identities; varied query fractions help calibrate open-set decisions.
RECIPES = [(113,.09,.20),(229,.14,.24),(353,.07,.28),(461,.17,.18),
           (587,.10,.18),(691,.15,.29),(823,.12,.23),(947,.08,.25)]
PROTOCOL = "reid-global-v1"


def splits(data):
    audit_gallery, audit_query = make_episode(data,data.train_ix,9037,.12,.225)
    dev_gallery, dev_query = make_episode(data,audit_gallery,2719,.12,.225)
    return {"tune":(dev_gallery,dev_query),"audit":(audit_gallery,audit_query),
            "final":(data.train_ix,data.test_ix)}


def fingerprint(data, gallery, query):
    h = hashlib.sha256()
    for path in [Path(__file__),Path(__file__).with_name("dataset.py"),Path(__file__).with_name("retrieval.py")]:
        h.update(path.read_bytes())
    h.update(PROTOCOL.encode())
    h.update(data.data_digest)
    h.update(gallery.tobytes())
    h.update(query.tobytes())
    return h.hexdigest()


def build(data, gallery, query, filename):
    key = fingerprint(data,gallery,query)
    if filename.exists():
        with filename.open("rb") as stream:
            saved, episodes = pickle.load(stream)
        if saved == key:
            return episodes
    result = []
    for species in np.unique(data.sp[query]):
        start = time.time()
        episode = retrieve(data,gallery,query,species)
        print(filename.stem,species,"queries",len(episode.rows),"seconds",round(time.time()-start,1),flush=True)
        result.append(episode)
    with NamedTemporaryFile(dir=filename.parent,suffix=".tmp",delete=False) as stream:
        temp = Path(stream.name)
        try:
            pickle.dump((key,result),stream,protocol=5)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp,filename)
    return result


def get_stage(data, cache, stage):
    cache = Path(cache)
    cache.mkdir(exist_ok=True,parents=True)
    gallery,query = splits(data)[stage]
    pseudo = []
    for i,(seed,u,k) in enumerate(RECIPES):
        g,q = make_episode(data,gallery,seed,u,k)
        pseudo.extend(build(data,g,q,cache/f"{stage}_train_{i}.pkl"))
    evaluate = build(data,gallery,query,cache/f"{stage}_evaluate.pkl")
    return pseudo,evaluate


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True)
    parser.add_argument("--cache",required=True)
    parser.add_argument("--stage",choices=["tune","audit","final"],required=True)
    args=parser.parse_args()
    get_stage(Catalogue(args.data),args.cache,args.stage)
