"""Learn relative identity and novelty probabilities from labelled pseudo-queries."""
import numpy as np
from scipy import sparse
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from dataset import NEW
from retrieval import top_indices


def pair_matrix(e):
    # Most of the query evidence belongs in novelty detection. Condition the pair
    # ranker on a small set of variables describing local matching difficulty.
    extra = ["cosine_max","within05_max","qq_advantage","gallery_share8","view_lateral"]
    context = e.query[:, [e.query_names.index(k) for k in extra]]
    tiled = np.broadcast_to(context[:,None,:], (*e.pair.shape[:2],len(extra)))
    return np.concatenate([e.pair,tiled],axis=2)


def novelty_matrix(e):
    chosen = ["log_support","view_support","same_view","within05","within05_top3","votes5",
              "votes20","prototype","rbf08","center_top3","fisher","path2","density","overlap"]
    top = e.pair[:,0,[e.pair_names.index(k) for k in chosen]]
    return np.column_stack([e.query,top]).astype(np.float32)


class TwoClassifiers:
    def __init__(self, mode):
        self.scale = StandardScaler()
        self.linear = LogisticRegression(C=.16 if mode=="novel" else .09, max_iter=550, tol=0.00025)
        self.tree = HistGradientBoostingClassifier(
            learning_rate=.065,max_iter=125 if mode=="novel" else 115,
            max_leaf_nodes=10 if mode=="novel" else 13,min_samples_leaf=32 if mode=="novel" else 45,
            l2_regularization=5.,early_stopping=False,random_state=71)

    def fit(self,x,y,weights=None):
        xs = self.scale.fit_transform(x,sample_weight=weights)
        self.linear.fit(xs,y,sample_weight=weights)
        self.tree.fit(x,y,sample_weight=weights)
        return self

    def predict(self,x):
        p = self.linear.predict_proba(self.scale.transform(x))[:,1]
        z = self.tree.predict_proba(x)[:,1]
        return {k:np.clip(v,1e-6,1.-1e-6) for k,v in
                [("linear",p),("boost",z),("blend",.5*p+.5*z)]}


def fit_stage(data,pseudo,evaluate):
    result = []
    for e in evaluate:
        records = [r for r in pseudo if r.species==e.species]
        rank_x, rank_y, novel_x, novel_y, novel_w = [],[],[],[],[]
        for r in records:
            unknown = r.target == NEW
            matrix = pair_matrix(r)[~unknown]
            rank_x.append(matrix.reshape(-1,matrix.shape[-1]))
            rank_y.append((r.candidates[~unknown]==r.target[~unknown,None]).ravel())
            novel_x.append(novelty_matrix(r))
            novel_y.append(unknown)
            # Equal total weight for the two classes within EACH episode. This
            # makes the novelty odds interpretable at a reference prior of 1/2.
            p = unknown.mean()
            if not 0 < p < 1:
                raise ValueError("Both known and unknown queries are needed for calibration.")
            novel_w.append(np.where(unknown,.5/p,.5/(1-p)))
        ranker = TwoClassifiers("rank").fit(np.vstack(rank_x),np.concatenate(rank_y))
        novel = TwoClassifiers("novel").fit(np.vstack(novel_x),np.concatenate(novel_y),
                                            np.concatenate(novel_w))
        x = pair_matrix(e)
        rank = {k:v.reshape(x.shape[:2]) for k,v in ranker.predict(x.reshape(-1,x.shape[-1])).items()}
        edges = np.vstack([r.link_features.reshape(-1,r.link_features.shape[-1]) for r in records])
        match = np.concatenate([(data.y[r.rows,None]==data.y[r.rows][r.links]).ravel() for r in records])
        edge_model = TwoClassifiers("edge").fit(edges,match)
        ec = e.link_features.reshape(-1,e.link_features.shape[-1])
        link = edge_model.predict(ec)["blend"].reshape(e.links.shape)
        # Discard weak links and downweight uncertain links quadratically.
        w = np.maximum(2.*link-1.,0.)**2
        nq,k = w.shape
        rank["adj"] = sparse.csr_matrix((w.ravel(),e.links.ravel(),np.arange(0,(nq+1)*k,k)),
                                         shape=(nq,nq),dtype=np.float32)
        classes, indices = np.unique(e.candidates,return_inverse=True)
        rank["labels"] = np.r_[classes,np.array([NEW])]
        rank["indices"] = indices.reshape(e.candidates.shape)
        result.append((e,rank,novel.predict(novelty_matrix(e))))
    return result


def estimate_prior(balanced, weights):
    # EM for two-class label shift, starting from the neutral calibration prior.
    llr = logit(np.clip(balanced,1e-6,1.-1e-6))
    prior = .30
    for _ in range(150):
        changed = float(np.clip(np.average(expit(llr+logit(prior)), weights=weights),.035,.85))
        if abs(changed-prior)<1e-6:
            break
        prior = changed
    return changed


def adjusted_prior(p, mode, weights):
    if mode=="fixed":
        return .30
    em = estimate_prior(p,weights)
    if mode=="shrink":
        return float(expit(.7*logit(em)+.3*logit(.30)))
    if mode=="em":
        return em
    raise KeyError(mode)


def predict_ranked(e, rank, novel, config, weights=None, prior=None):
    cond = rank[config["ranker"]] ** (1./config["temperature"])
    cond /= cond.sum(1,keepdims=True)
    bal = novel[config["novelty"]]
    if prior is None:
        prior = adjusted_prior(bal,config["prior"],weights)
    pnew = expit(logit(bal)+logit(prior))
    mix = config.get("link_mix",0.)
    if mix:
        n = len(pnew)
        prob = np.zeros((n,len(rank["labels"])),dtype=np.float32)
        prob[np.arange(n)[:,None],rank["indices"]] = (1-pnew[:,None])*cond
        prob[:,-1] = pnew
        # A strong link can bring an identity absent from the original shortlist.
        # Give a confident gallery anchor more weight than an ambiguous sighting.
        reliability = .30 + prob[:,:-1].max(1)**2 + .30*prob[:,-1]**2
        donor = prob*reliability[:,None]
        pooled = donor + rank["adj"] @ donor
        weights = reliability + rank["adj"] @ reliability
        prob = (1-mix)*prob + mix*pooled/weights[:,None]
        return rank["labels"][top_indices(prob,5)],prob[:,-1],prior
    prob = np.column_stack([(1-pnew[:,None])*cond, pnew])
    order = np.argsort(-prob,axis=1,kind="stable")[:,:5]
    labels = np.column_stack([e.candidates,np.full(len(pnew),NEW)])
    return np.take_along_axis(labels,order,axis=1),pnew,prior


def predict_distribution(e,rank,novel,config,weights=None,prior=None):
    """Complete catalogue and novelty probabilities for probability-level blending."""
    cond=rank[config["ranker"]]**(1./config["temperature"])
    cond/=cond.sum(1,keepdims=True)
    bal=novel[config["novelty"]]
    if prior is None:
        prior=adjusted_prior(bal,config["prior"],weights)
    pnew=expit(logit(bal)+logit(prior))
    prob=np.zeros((len(pnew),len(rank["labels"])),dtype=np.float32)
    prob[np.arange(len(pnew))[:,None],rank["indices"]]=(1-pnew[:,None])*cond
    prob[:,-1]=pnew
    mix=config.get("link_mix",0.)
    if mix:
        reliability=.30+prob[:,:-1].max(1)**2+.30*prob[:,-1]**2
        donor=prob*reliability[:,None]
        pooled=donor+rank["adj"]@donor
        total=reliability+rank["adj"]@reliability
        prob=(1-mix)*prob+mix*pooled/total[:,None]
    return prob,prior
