"""Build README figures from the competition training photos and supplied SIFT features.

Usage: python scripts/make_readme_figures.py <RAW_DIR> docs/figures
RAW_DIR has main/ (train.csv, miewid_*), img/train_images/, sift/ (tr_*_xy.npy, tr_*_desc.npy)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for f in font_manager.findSystemFonts():
    if "Inter-Regular" in f or "Inter-Medium" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Inter"

TEXT1, TEXT2 = "#191919", "#666666"
LINE = "#f2a600"      # match lines: yellow reads well on photos
GOOD = "#008a17"      # correct identity
rng = np.random.default_rng(7)

train = pd.read_csv(raw / "main/train.csv", dtype=str)
ids = pd.read_csv(raw / "main/miewid_ids.csv", dtype=str)["id"]
feats = np.load(raw / "main/miewid_features.npy")
row = {k: i for i, k in enumerate(ids)}
G = feats[[row[i] for i in train.id]].astype(np.float32)
G /= np.linalg.norm(G, axis=1, keepdims=True)
train["n"] = train.groupby("identity").id.transform("size")


def img(i):
    return cv2.cvtColor(cv2.imread(str(raw / "img/train_images" / f"{i}.jpg")), cv2.COLOR_BGR2RGB)


def rootsift(i):
    xy = np.load(raw / "sift" / f"{i}_xy.npy").astype(np.float32)
    d = np.load(raw / "sift" / f"{i}_desc.npy").astype(np.float32)
    d /= np.maximum(d.sum(1, keepdims=True), 1e-7)
    return xy, np.sqrt(d)


def match(a, b, ratio=0.8):
    """Mutual nearest neighbours + ratio test, then RANSAC similarity fit. Returns (pts_a, pts_b, inlier_mask)."""
    (xa, da), (xb, db) = rootsift(a), rootsift(b)
    if len(da) < 3 or len(db) < 3:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, bool)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2)
    ba = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(db, da, k=2)}
    keep = [m for m, n in ab if m.distance < ratio * n.distance and ba.get(m.trainIdx) == m.queryIdx]
    if len(keep) < 3:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, bool)
    pa = np.float32([xa[m.queryIdx] for m in keep])
    pb = np.float32([xb[m.trainIdx] for m in keep])
    _, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=8.0,
                                          maxIters=5000, confidence=0.999, refineIters=10)
    mask = np.zeros(len(keep), bool) if mask is None else mask.ravel().astype(bool)
    return pa, pb, mask


def side_by_side(a, b, gap=12, h=360):
    ia, ib = img(a), img(b)
    sa, sb = h / ia.shape[0], h / ib.shape[0]
    ra = cv2.resize(ia, (int(ia.shape[1] * sa), h)); rb = cv2.resize(ib, (int(ib.shape[1] * sb), h))
    canvas = np.full((h, ra.shape[1] + gap + rb.shape[1], 3), 255, np.uint8)
    canvas[:, :ra.shape[1]] = ra; canvas[:, ra.shape[1] + gap:] = rb
    return canvas, sa, sb, ra.shape[1] + gap


# ---------- Figure 1: SIFT verification, same leopard vs. look-alike leopard ----------
def pick_pairs(species, tries=400):
    sub = train[(train.species == species) & (train.n >= 3)]
    best = None
    for _ in range(tries):
        q = sub.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        same = sub[(sub.identity == q.identity) & (sub.id != q.id) & (sub.viewpoint == q.viewpoint)]
        if same.empty:
            continue
        p = same.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        pa, pb, m = match(q.id, p.id)
        if not (25 <= m.sum() <= 60):
            continue
        # hard negative: the other animal whose photo is globally most similar to the query
        qi = train.index[train.id == q.id][0]
        others = train[(train.species == species) & (train.identity != q.identity) & (train.viewpoint == q.viewpoint)]
        n = others.loc[others.index[np.argmax(G[others.index] @ G[qi])]]
        _, _, mn = match(q.id, n.id)
        score = m.sum() - 3 * mn.sum()
        if best is None or score > best[0]:
            best = (score, q, p, n)
    return best[1:]


def draw_match(ax, a, b, title):
    canvas, sa, sb, off = side_by_side(a, b)
    pa, pb, m = match(a, b)
    ax.imshow(canvas); ax.axis("off")
    for (x1, y1), (x2, y2) in zip(pa[m], pb[m]):
        ax.plot([x1 * sa, x2 * sb + off], [y1 * sa, y2 * sb], color=LINE, lw=0.9, alpha=0.9)
        ax.plot([x1 * sa, x2 * sb + off], [y1 * sa, y2 * sb], "o", ms=2.5, color=LINE)
    ax.set_title(f"{title}: {int(m.sum())} geometrically consistent matches", loc="left", fontsize=11, color=TEXT1, pad=6)
    return int(m.sum())


q, p, n = pick_pairs("leopard")
c1 = side_by_side(q.id, p.id)[0]; c2 = side_by_side(q.id, n.id)[0]
W = 9.0
fig, axes = plt.subplots(2, 1, figsize=(W, W * (c1.shape[0] / c1.shape[1] + c2.shape[0] / c2.shape[1]) + 1.0), dpi=140,
                         gridspec_kw={"height_ratios": [c1.shape[0] / c1.shape[1], c2.shape[0] / c2.shape[1]]})
k_same = draw_match(axes[0], q.id, p.id, "Same leopard, two sightings")
k_diff = draw_match(axes[1], q.id, n.id, "Different leopard (closest by global descriptor)")
fig.text(0.01, 0.01, "RootSIFT mutual nearest neighbours, ratio test 0.8, RANSAC similarity fit. "
         "Competition training photos.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig(out / "sift_verification.jpg", facecolor="white", pil_kwargs={"quality": 85})
print("fig1", q.id, p.id, n.id, k_same, k_diff)


# ---------- Figure 2: top-5 retrieval, leave-one-out on training photos ----------
def top5(qid):
    qi = train.index[train.id == qid][0]
    sp = train.species[qi]
    gal = train[(train.species == sp) & (train.id != qid)]
    sims = G[gal.index] @ G[qi]
    best = pd.DataFrame({"identity": gal.identity.values, "id": gal.id.values, "s": sims}) \
        .sort_values("s", ascending=False).drop_duplicates("identity").head(5)
    return best


def pick_query(species, want_rank, max_sim=0.55):
    sub = train[(train.species == species) & (train.n >= 4)]
    for _, q in sub.sample(frac=1, random_state=11).iterrows():
        t = top5(q.id)
        hit = np.flatnonzero(t.identity.values == q.identity)
        # skip near-duplicate burst frames so the example is not trivially easy
        if len(hit) and hit[0] + 1 == want_rank and t.s.iloc[hit[0]] < max_sim and t.s.iloc[0] < max_sim:
            return q, t
    raise RuntimeError("no example")


def thumb(i, w=300, h=225):
    im = img(i)
    sc = min(w / im.shape[1], h / im.shape[0])
    r = cv2.resize(im, (int(im.shape[1] * sc), int(im.shape[0] * sc)))
    box = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    box[y:y + r.shape[0], x:x + r.shape[1]] = r
    return box


rows = [("hyena", 1), ("leopard", 2)]
fig, axes = plt.subplots(2, 6, figsize=(13, 5.6), dpi=140, gridspec_kw={"wspace": 0.06, "hspace": 0.38})
for r, (sp, rank) in enumerate(rows):
    q, t = pick_query(sp, rank)
    ax = axes[r, 0]; ax.imshow(thumb(q.id)); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(TEXT1); s.set_linewidth(2)
    ax.set_title(f"Query ({sp})\n{q.identity}", fontsize=9.5, color=TEXT1)
    for k, (_, c) in enumerate(t.iterrows()):
        ax = axes[r, k + 1]; ax.imshow(thumb(c.id)); ax.set_xticks([]); ax.set_yticks([])
        ok = c.identity == q.identity
        for s in ax.spines.values():
            s.set_visible(ok); s.set_color(GOOD); s.set_linewidth(4)
        label = f"#{k + 1}  {c.identity}\n" + ("✓ correct, " if ok else "") + f"cos {c.s:.2f}"
        ax.set_title(label, fontsize=9.5, color=GOOD if ok else TEXT2, fontweight="bold" if ok else "normal")
    print("fig2", sp, q.id, list(t.identity))
fig.text(0.01, 0.03, "First stage only: global-descriptor retrieval, leave-one-out on training photos. Each candidate animal is shown by its most similar photo.\n"
         "Bottom row: the right leopard comes 2nd. Cases like this are what the SIFT verification and reranking stages are for.",
         fontsize=8.5, color=TEXT2, linespacing=1.5)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.13)
fig.savefig(out / "retrieval_examples.jpg", facecolor="white", pil_kwargs={"quality": 85})
