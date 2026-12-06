"""Classical match scores computed from supplied global vectors and gallery labels."""
from dataclasses import dataclass
import numpy as np
from scipy import linalg, sparse
from sklearn.preprocessing import normalize

SHORTLIST = 24


def unit(x):
    return normalize(np.ascontiguousarray(x, dtype=np.float32), copy=True)


def top_indices(x, k):
    k = min(k, x.shape[1])
    ix = np.argpartition(x, x.shape[1] - k, axis=1)[:, -k:]
    vals = np.take_along_axis(x, ix, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(ix, order, axis=1)


def rowsoft(x, scale=1.):
    p = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -75., 0.))
    return p / p.sum(1, keepdims=True)


@dataclass
class Episode:
    rows: np.ndarray
    species: str
    candidates: np.ndarray
    target: np.ndarray | None
    pair: np.ndarray
    query: np.ndarray
    baseline: dict
    pair_names: list
    query_names: list
    links: np.ndarray
    link_features: np.ndarray
    gallery_refs: np.ndarray | None = None


def retrieve(data, gallery, query, species, pilot=False, words=None):
    g = gallery[data.sp[gallery] == species]
    q = query[data.sp[query] == species]
    ids = np.r_[g, q]
    n = len(g)
    x = unit(data.x[ids])
    classes, y, support = np.unique(data.y[g], return_inverse=True, return_counts=True)
    truth = None
    if np.all(data.y[q] != ""):
        truth = np.where(np.isin(data.y[q],classes),data.y[q],"new_individual")
    views = data.view[ids]
    order = np.argsort(y, kind="stable")
    bounds = np.r_[0, np.cumsum(support)]
    y_one = np.eye(len(classes), dtype=np.float32)[y]
    scores, query_feats = {}, {}
    baseline = {}

    def retain(name, matrix, benchmark=False):
        scores[name] = np.asarray(matrix, dtype=np.float32)
        if benchmark:
            baseline[name] = classes[top_indices(matrix, 5)]

    def class_pool(name, sim, extended=False):
        # Gallery columns belonging to one identity form one contiguous block.
        sorted_sim = np.ascontiguousarray(sim[:, order])
        best = np.maximum.reduceat(sorted_sim, bounds[:-1], axis=1)
        retain(name, best, True)
        if extended:
            second, topmean = np.empty_like(best), np.empty_like(best)
            for c, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
                block = sorted_sim[:, a:b]
                top = np.partition(block, max(0, b-a-3), axis=1)[:, -3:]
                topmean[:, c] = top.mean(1)
                second[:, c] = np.sort(top, axis=1)[:, -min(2, b-a)]
            retain(name+"_second", second)
            retain(name+"_top3", topmean, True)
        return best

    raw = x[n:] @ x[:n].T
    class_pool("cosine", raw, True)
    mean = x[:n].mean(0)
    xc = x - mean
    centered = unit(xc)
    sim = centered[n:] @ centered[:n].T
    class_pool("center", sim, True)
    prototypes = unit((y_one.T @ centered[:n]) / support[:, None])
    retain("prototype", centered[n:] @ prototypes.T, True)
    same = views[n:, None] == views[None, :n]
    eligible = same & (views[n:, None] != "missing")
    view_sim = np.where(eligible, sim, -1.)
    class_pool("same_view", view_sim)
    counts_view = np.stack([np.bincount(y[views[:n] == v], minlength=len(classes))
                            for v in np.unique(views[n:])])
    retain("view_support", np.log1p(counts_view[np.searchsorted(np.unique(views[n:]), views[n:])]))
    adjusted = xc.copy()
    for v in np.unique(views[:n]):
        mask = views[:n] == v
        if v != "missing":
            adjusted[views == v] -= .65 * (mask.sum() / (mask.sum()+10)) * xc[:n][mask].mean(0)
    adjusted = unit(adjusted)
    class_pool("view_center", adjusted[n:] @ adjusted[:n].T)
    # PCA and ridge solutions share a gallery-only covariance decomposition.
    cov = xc[:n].T @ xc[:n]
    eigen, axes = linalg.eigh(cov, check_finite=False, driver="evd")
    eigen = np.maximum(eigen[::-1].copy(), 0)
    axes = np.ascontiguousarray(axes[:, ::-1])
    z = xc @ axes
    for dim, exponent, label in [(128,0,"pca128"),(384,0,"pca384"),(384,.25,"pca_white")]:
        dim = min(dim, n-1, z.shape[1])
        proj = unit(z[:, :dim] / (eigen[:dim]+.1)**exponent)
        class_pool(label, proj[n:] @ proj[:n].T)
    targets = z[:n].T @ y_one
    for reg, name in [(.2,"ridge02"),(2.,"ridge2")]:
        pred = (z[n:] / (eigen + reg)) @ targets + (support/n).astype(np.float32)
        retain(name, pred, True)
    # Within-identity residual covariance and a regularized linear metric.
    means = (y_one.T @ x[:n]) / support.astype(np.float32)[:, None]
    residual = x[:n] - means[y]
    within = residual.T @ residual
    tau = np.trace(within) / within.shape[0]
    diag = np.diag_indices_from(within)
    graph_embed = None
    metric_vectors = []
    for reg, name in [(.08,"within008"),(.5,"within05"),(4.,"within4")]:
        matrix = within.copy()
        matrix[diag] += max(float(tau*reg), 1e-6)
        chol = linalg.cholesky(matrix, lower=True, check_finite=False, overwrite_a=True)
        projected = linalg.solve_triangular(chol, xc.T, lower=True, check_finite=False).T
        if name == "within05":
            wmeans = (y_one.T @ projected[:n]) / support.astype(np.float32)[:,None]
            anchor = wmeans * np.sqrt(support/(support+3)).astype(np.float32)[:,None]
            eig, u = linalg.eigh(anchor @ anchor.T, check_finite=False)
            keep = eig > max(eig[-1]*1e-5,1e-7)
            directions = (anchor.T @ u[:,keep]) / np.sqrt(eig[keep]+.15*np.mean(eig[keep]))
            fisher = unit(projected @ directions)
            fscore = fisher[n:] @ fisher[:n].T
            class_pool("fisher", fscore, True)
        projected = unit(projected)
        metric_vectors.append(projected[n:])
        class_pool(name, projected[n:] @ projected[:n].T, True)
        prot = unit((y_one.T @ projected[:n]) / support[:, None])
        retain(name+"_prototype", projected[n:] @ prot.T, True)
        if name == ("within4" if pilot else "within05"):
            graph_embed = projected
        if name == "within05":
            class_pool("fisher_mix", .5*fscore+.5*(projected[n:] @ projected[:n].T), True)
    # Kernel ridge on a gallery-only RBF kernel of unit vectors.
    train_kernel = x[:n] @ x[:n].T
    q_kernel = np.exp(5.*(raw-1.))
    np.subtract(train_kernel, 1., out=train_kernel)
    np.multiply(train_kernel, 5., out=train_kernel)
    np.exp(train_kernel, out=train_kernel)
    for reg, name in [(.12,"rbf012"),(.8,"rbf08")]:
        kernel = train_kernel.copy()
        kernel.flat[::n+1] += reg
        solution = linalg.solve(kernel, y_one, assume_a="pos", check_finite=False, overwrite_a=True)
        retain(name, q_kernel @ solution, True)
    del kernel, train_kernel, q_kernel, solution
    # Retrieve a sparse graph over the episode, with both gallery and unlabelled query nodes.
    # Weighted concatenation gives .20 raw + .15 centered + .65 supervised cosine.
    weights = (.35,.40,.25) if pilot else (.20,.15,.65)
    graph = np.concatenate([np.sqrt(np.float32(w))*v for w,v in
                            zip(weights,[x,centered,graph_embed])], axis=1)
    neighbors = np.empty((len(ids), 32), dtype=np.int32)
    values = np.empty((len(ids), 32), dtype=np.float32)
    local = np.empty((len(q), n), dtype=np.float32)
    links = np.empty((len(q),min(8,len(q)-1)),dtype=np.int32)
    link_sim = np.empty_like(links,dtype=np.float32)
    for a in range(0, len(ids), 300):
        b = min(a+300, len(ids))
        gram = graph[a:b] @ graph.T
        gram[np.arange(b-a), np.arange(a,b)] = -2.
        ranked = top_indices(gram, 32)
        neighbors[a:b] = ranked
        values[a:b] = np.take_along_axis(gram, ranked, axis=1)
        if b > n:
            start = max(a,n)
            local[start-n:b-n] = gram[start-a:, :n]
            qq = gram[start-a:,n:]
            js = top_indices(qq,links.shape[1])
            links[start-n:b-n] = js
            link_sim[start-n:b-n] = np.take_along_axis(qq,js,axis=1)
    del graph
    base = class_pool("blend", local, True)
    # Local scaling discounts gallery images that are neighbours of many sightings.
    density = values[:n, :10].mean(1)
    class_pool("density", local - .42*density[None, :], True)
    for k in [1,3,8,16]:
        query_feats[f"graph_sim{k}"] = values[n:, k-1]
    for k in [3,8,16,32]:
        query_feats[f"gallery_share{k}"] = (neighbors[n:,:k] < n).mean(1)
    query_feats["gallery_fraction"] = np.full(len(q), n/len(ids))
    query_feats["log_gallery"] = np.full(len(q), np.log(n))
    query_feats["log_norm"] = np.log(np.maximum(np.linalg.norm(data.x[q],axis=1),1e-7))
    query_feats["species_leopard"] = np.full(len(q), species == "leopard")
    query_feats["view_missing"] = views[n:] == "missing"
    query_feats["view_lateral"] = np.isin(views[n:], ["left","right"])
    query_feats["view_gallery_freq"] = np.array([np.mean(views[:n] == v) for v in views[n:]])
    # Unlabelled-neighbour strength separate from the number of catalogue neighbours.
    for is_gallery, tag in [(True,"g"),(False,"q")]:
        mask = (neighbors[n:] < n) == is_gallery
        observed = np.where(mask, values[n:], -1.)
        has = mask.any(1)
        query_feats[tag+"_nearest"] = np.where(has, observed.max(1), values[n:,-1]-.05)
        query_feats[tag+"_found"] = has
    query_feats["qq_advantage"] = query_feats["q_nearest"] - query_feats["g_nearest"]
    is_q = neighbors[n:] >= n
    qnbr = np.maximum(neighbors[n:]-n,0)
    qweight = rowsoft(np.where(is_q,values[n:],-3.),.065) * is_q
    for key in ["g_nearest","qq_advantage","gallery_share8"]:
        query_feats["neighbor_"+key] = (query_feats[key][qnbr] * qweight).sum(1)
    # Best weak link along q -> unlabelled neighbour -> gallery identity paths.
    paths = base.copy()
    for step in [1,2]:
        improved = paths.copy()
        for j in range(10):
            via = np.minimum(values[n:,j,None], paths[qnbr[:,j]])
            improved = np.maximum(improved,np.where(is_q[:,j,None],via-.008,-2.))
        paths = improved
        retain("path"+str(step),paths,True)
    prior = rowsoft(base, .055 if pilot else .045)
    for k,temp, name in [(8,.045,"graph8"),(24,.075,"graph24")]:
        adj = sparse.csr_matrix((rowsoft(values[n:,:k],temp).ravel(),neighbors[n:,:k].ravel(),
                                 np.arange(0,(len(q)+1)*k,k)),shape=(len(q),len(ids)))
        anchors = adj[:,:n] @ y_one
        transition = adj[:,n:]
        probs = prior.copy()
        for _ in range(6):
            probs = .12*prior + .88*(anchors + transition @ probs)
        retain(name, probs, True)
        if k == 8:
            reached = anchors.sum(1)
            mass = reached.copy()
            for _ in range(5):
                mass = reached + transition @ mass
            query_feats["anchor_mass6"] = mass
    # Sparse shared-neighbour overlap; four-neighbour expansion smooths near duplicates.
    k=18
    weight = rowsoft(values[:,:k],.085)
    a = sparse.csr_matrix((weight.ravel(),neighbors[:,:k].ravel(),np.arange(0,(len(ids)+1)*k,k)),
                          shape=(len(ids),len(ids)))
    a = .75*a + .25*sparse.eye(len(ids),dtype=np.float32,format="csr")
    k_small=4
    expand = sparse.csr_matrix((rowsoft(values[:,:k_small],.075).ravel(),neighbors[:,:k_small].ravel(),
                                np.arange(0,(len(ids)+1)*k_small,k_small)),shape=a.shape)
    a = normalize(.60*a+.40*(expand @ a), norm="l2", copy=False)
    overlap = (a[n:] @ a[:n].T).toarray()
    class_pool("overlap", overlap)
    class_pool("context", .53*local + .47*overlap, True)
    # Count and consistency of gallery neighbours supporting each candidate identity.
    for k in [5,20]:
        top = top_indices(local,k)
        votes = np.zeros((len(q),len(classes)), dtype=np.float32)
        np.add.at(votes,(np.arange(len(q))[:,None], y[top]),rowsoft(np.take_along_axis(local,top,1),.06))
        retain("votes"+str(k), votes, True)
    if words is not None:
        vlad_sim = words["vlad"][q] @ words["vlad"][g].T
        class_pool("sift_vlad",vlad_sim,True)
        class_pool("sift_bow",words["bow"][q] @ words["bow"][g].T)
        query_feats["sift_log_keypoints"] = np.log1p(words["counts"][q])
    retain("log_support", np.broadcast_to(np.log1p(support), base.shape))
    # Reciprocal-rank fusion prevents a single retrieval measure from setting the shortlist.
    votes = np.zeros_like(base)
    sources = ["cosine","within4","within05","within008","fisher_mix","rbf012",
               "graph8","context","path2","within05_prototype"]
    if pilot:
        sources = ["cosine","within4","center","ridge2","rbf012","graph8","context","within05_prototype"]
    for name in sources:
        ranking = top_indices(scores[name], min(24,len(classes)))
        np.add.at(votes, (np.arange(len(q))[:,None],ranking),1./(4.+np.arange(ranking.shape[1])))
    retain("fusion",votes,True)
    candidates = top_indices(votes, 18 if pilot else SHORTLIST)
    gallery_refs = None
    if words is not None:
        supplement = scores["sift_vlad"].copy()
        empty = words["counts"][q]==0
        supplement[empty] = votes[empty]
        np.put_along_axis(supplement,candidates,-np.inf,axis=1)
        candidates = np.column_stack([candidates,top_indices(supplement,4)])
        gallery_refs = np.full((*candidates.shape,2),-1,dtype=np.int32)
        for c in range(len(classes)):
            qi, ci = np.where(candidates==c)
            if not len(qi):
                continue
            pics = np.flatnonzero(y==c)
            direct = local[np.ix_(qi,pics)]
            nearest = np.argmax(direct,axis=1)
            gallery_refs[qi,ci,0] = g[pics[nearest]]
            if len(pics)>1:
                local_scores = vlad_sim[np.ix_(qi,pics)]
                local_scores[empty[qi]] = direct[empty[qi]]
                local_scores[np.arange(len(qi)),nearest] = -np.inf
                alternate = np.argmax(local_scores,axis=1)
                gallery_refs[qi,ci,1] = g[pics[alternate]]
    paircols, names = [], []
    context_names = ["cosine","center","within4","rbf012","ridge2","graph8","context","fusion",
                     "blend","within05","within008","fisher_mix","path2","within05_prototype","graph24"]
    if words is not None:
        context_names.append("sift_vlad")
    for key, arr in scores.items():
        chosen = np.take_along_axis(arr,candidates,axis=1)
        paircols.append(chosen)
        names.append(key)
        if key in context_names:
            two = np.take_along_axis(arr,top_indices(arr,2),axis=1)
            margin = arr.max(1)-two[:,1]
            query_feats[key+"_max"] = two[:,0]
            query_feats[key+"_gap"] = margin
            paircols.append(chosen - np.where(chosen==two[:,:1],two[:,1:],two[:,:1]))
            names.append(key+"_vs_best_other")
    # Pair evidence for unlabelled sightings. No query identity enters these columns.
    qid = np.arange(len(q))[:,None]
    link_data = [link_sim, link_sim-link_sim[:,0,None], link_sim-link_sim[links,0],
                 link_sim-values[n:,7,None], link_sim-values[n:,7][links],
                 (views[n:,None]==views[n:][links]) & (views[n:,None]!="missing")]
    for emb in [x[n:],centered[n:],adjusted[n:],*metric_vectors,fisher[n:]]:
        link_data.append(np.column_stack([np.einsum("ij,ij->i",emb,emb[links[:,j]])
                                          for j in range(links.shape[1])]))
    qoverlap = (a[n:] @ a[n:].T).toarray()
    link_data.append(qoverlap[qid,links])
    link_data.append(np.any(links[links] == qid[:,:,None],axis=2))
    for name in ["cosine","fisher_mix","graph8","within05","fusion"]:
        topclass = np.argmax(scores[name],axis=1)
        link_data.append(topclass[:,None] == topclass[links])
    for name in ["g_nearest","qq_advantage","graph8_max","within05_max"]:
        col = query_feats[name]
        link_data.extend([np.minimum(col[:,None],col[links]),np.maximum(col[:,None],col[links])])
    link_matrix = np.stack(link_data,axis=2).astype(np.float32)
    qmat = np.stack(list(query_feats.values()),axis=1).astype(np.float32)
    return Episode(q,species,classes[candidates],truth,
                   np.stack(paircols,axis=2),qmat,baseline,names,list(query_feats),links,link_matrix,gallery_refs)
