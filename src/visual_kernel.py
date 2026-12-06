"""Selective matching of aggregated residuals from the supplied SIFT descriptors."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from dataset import Catalogue
from harder_splits import design
from sift_store import SiftStore


def unit_rows(x):
    return normalize(np.ascontiguousarray(x, dtype=np.float32), copy=False)


def fit_vocabulary(store, anchors):
    rng = np.random.default_rng(92173)
    anchors = np.sort(rng.choice(anchors, min(1100, len(anchors)), replace=False))
    sample = []
    for idx in anchors:
        row = store[idx].root
        if len(row):
            sample.append(row[rng.choice(len(row), min(245,len(row)), replace=False)])
    x = np.concatenate(sample)
    mean = x.mean(axis=0)
    x -= mean
    eigen, axes = eigh(x.T @ x / len(x), driver="evd")
    axes = np.ascontiguousarray(axes[:,-48:] / np.maximum(eigen[-48:], 1e-5)**.25)
    z = unit_rows(x @ axes)
    coarse = MiniBatchKMeans(n_clusters=128, batch_size=3000, n_init=2,
                             max_no_improvement=18, random_state=442).fit(z)
    cells = coarse.predict(z)
    fine = []
    for cell in range(128):
        model = MiniBatchKMeans(n_clusters=64, batch_size=512, n_init=1,
                                max_no_improvement=10, random_state=155+cell)
        fine.append(model.fit(z[cells == cell]).cluster_centers_)
    return mean, axes, coarse.cluster_centers_, np.stack(fine), anchors, len(z)


def nearest_words(z, coarse, fine):
    coarse_scores = z @ coarse.T - .5 * np.sum(coarse**2, axis=1)
    nearest = np.argpartition(coarse_scores, -2, axis=1)[:,-2:]
    best_words = np.empty((len(z),2), np.int32)
    best_scores = np.empty((len(z),2), np.float32)
    for j in range(2):
        order = np.argsort(nearest[:,j], kind="stable")
        cells, starts = np.unique(nearest[order,j], return_index=True)
        for cell, ids in zip(cells, np.split(order,starts[1:])):
            centers = fine[cell]
            scores = z[ids] @ centers.T - .5 * np.sum(centers**2, axis=1)
            best = scores.argmax(1)
            best_words[ids,j] = cell * len(centers) + best
            best_scores[ids,j] = scores[np.arange(len(ids)),best]
    idx = best_scores.argmax(1)
    rows = np.arange(len(z))
    return best_words[rows,idx], best_words[rows,1-idx], np.exp(np.clip(
        (best_scores[rows,1-idx]-best_scores[rows,idx])/.055,-12.,0.))


def create_kernel(data, store, output):
    output.mkdir(exist_ok=True,parents=True)
    if (output/"visual_done.json").exists():
        return
    anchors = design(data)["develop"][0]
    mean, axes, coarse, fine, anchors, sample = fit_vocabulary(store, anchors)
    print("visual vocabulary",len(anchors),sample,flush=True)
    centers = fine.reshape(-1,fine.shape[-1])
    nwords = len(centers)
    word_df = np.zeros(nwords,np.int32)
    anchor_mask = np.zeros(len(data.meta),bool)
    anchor_mask[anchors] = True
    # Store image-word postings as temporary arrays by species before evaluating the kernel.
    for species in sorted(set(data.sp)):
        ids = np.flatnonzero(data.sp == species)
        all_i, all_w, all_v, all_f = [],[],[],[]
        for start in range(0,len(ids),32):
            block = ids[start:start+32]
            raw = [store[i].root for i in block]
            lengths = np.array([len(x) for x in raw])
            if not lengths.sum():
                continue
            z = unit_rows((np.concatenate(raw)-mean) @ axes)
            im = np.repeat(np.arange(len(block)),lengths)
            w1,w2,confidence = nearest_words(z,coarse,fine)
            second = confidence > .60
            words = np.r_[w1,w2[second]]
            weights = np.r_[np.ones(len(z),np.float32), .60*confidence[second]]
            imgs = np.r_[im,im[second]]
            residual = (np.vstack([z,z[second]])-centers[words])*weights[:,None]
            key = imgs * nwords + words
            sort = np.argsort(key,kind="stable")
            distinct, starts = np.unique(key[sort],return_index=True)
            image, word = np.divmod(distinct,nwords)
            value = unit_rows(np.add.reduceat(residual[sort],starts,axis=0))
            freq = np.sqrt(np.add.reduceat(weights[sort],starts))
            all_i.append((image+start).astype(np.int32))
            all_w.append(word.astype(np.int32))
            all_v.append(value.astype(np.float16))
            all_f.append(freq)
            word_df += np.bincount(word[anchor_mask[block[image]]],minlength=nwords).astype(np.int32)
        for name, blocks in [("image",all_i),("word",all_w),("vec",all_v),("freq",all_f)]:
            np.save(output/f"{species}_{name}.npy",np.concatenate(blocks))
        print("visual postings",species,len(ids),flush=True)
    idf = np.clip(np.log((len(anchors)+1)/(word_df+1)),.3,5.5).astype(np.float32)
    for species in sorted(set(data.sp)):
        ids = np.flatnonzero(data.sp == species)
        load = lambda n: np.load(output/f"{species}_{n}.npy",mmap_mode="r")
        imgs, words, vectors, freq = [load(n) for n in ["image","word","vec","freq"]]
        order = np.argsort(words,kind="stable")
        vocabulary,starts = np.unique(words[order],return_index=True)
        select = np.zeros((len(ids),len(ids)),np.float32)
        bow = np.zeros_like(select)
        for word, post in zip(vocabulary,np.split(order, starts[1:])):
            image = imgs[post]
            residual = vectors[post].astype(np.float32)
            weights = freq[post] * idf[word]
            for offset in range(0,len(post),200):
                sl = slice(offset,offset+200)
                ix = np.ix_(image[sl],image)
                sim = residual[sl] @ residual.T
                # Positive cubic selectivity rewards closer local descriptor agreement.
                np.maximum(sim, 0., out=sim)
                sim **= 3
                pair_weight = weights[sl,None] * weights[None,:]
                select[ix] += sim * pair_weight
                bow[ix] += pair_weight
        for name, matrix in [("asmk",select),("bow",bow)]:
            scale = np.sqrt(np.maximum(np.diag(matrix).copy(),1e-8))
            matrix /= scale[:,None]
            matrix /= scale[None,:]
            np.save(output/f"{species}_{name}.npy",matrix)
        del imgs, words, vectors, freq, select, bow, matrix
        for name in ["image","word","vec","freq"]:
            (output/f"{species}_{name}.npy").unlink()
        print("visual kernel",species,len(ids),flush=True)
    (output/"visual_done.json").write_text(json.dumps(dict(anchors=len(anchors),descriptors=sample,
        coarse=128,fine=64,dimension=48,seed=92173),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["data","store","output"]:
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    create_kernel(Catalogue(a.data),SiftStore(a.store),Path(a.output))
