"""Rank aggregation for single-label wildlife MAP@5. No access to query outcomes."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse


def ballot(ranks, n, weights):
    result = np.zeros((len(ranks),n),np.float32)
    np.put_along_axis(result,ranks,np.broadcast_to(weights,ranks.shape),axis=1)
    return result


@dataclass(frozen=True)
class Rule:
    family: str
    strength: float = 0.
    threshold: float = 0.
    lock_first: bool = True
    def key(self):
        return f"{self.family}_{self.strength:g}_{self.threshold:g}_{int(self.lock_first)}"


def configurations():
    rules=[Rule("s3"),Rule("both_new"),*[Rule("swap",r) for r in (2,3,4)]]
    for lock in (True,False):
        for a in (.35,.8):
            rules.extend([Rule("fusion",a,0,lock),Rule("abundance",a,0,lock)])
        for t in (.80,.95):
            for a in (.6,1.4):
                rules.extend([Rule("peer",a,t,lock),Rule("peer_abundance",a,t,lock)])
    return rules


class Ranking:
    def __init__(self, data):
        self.ranks=data["ranks"].astype(int)
        self.labels=data["labels"]
        self.new=len(self.labels)-1
        if self.labels[-1]!="new_individual": raise ValueError("Novelty label order")
        self.old=self.ranks[2]
        self.n=len(self.labels)
        self.rows=np.arange(len(self.old))
        pos=np.where(self.old==self.new,np.arange(5)[None,:],5).min(1)
        self.slot=pos
        # Work with named positions, preserving the exact novelty slot on export.
        weights=np.array([1.,.60,.39,.27,.19],dtype=np.float32)
        self.votes=[]
        for ranks in self.ranks:
            idx=np.maximum(np.cumsum(ranks!=self.new,axis=1)-1,0)
            values=np.where(ranks==self.new,0,weights[idx])
            self.votes.append(ballot(ranks,self.n,values))
        self.own=self.votes[2]
        self.back=.20*self.votes[0]+.20*self.votes[1]+.60*self.votes[3]
        anchor=(self.old[:,0]!=self.new)
        corroboration=(self.ranks[1,:,0]==self.old[:,0]).astype(float)+(self.ranks[3,:,0]==self.old[:,0])
        high=anchor*(.45+.275*corroboration)
        mass=ballot(self.old[:,[0]],self.n,high[:,None])
        # Class-presence estimate, excluding the current query's vote.
        other=mass.sum(0,keepdims=True)-mass
        support=np.maximum(data["counts"],1).astype(float)**.55
        support[-1]=0
        expected=(mass.sum()-mass.sum(1)[:,None])*support[None,:]/support.sum()
        self.factor=np.clip(np.log((other+1.8)/(expected+1.8)), -1.4,1.4).astype(np.float32)
        self.factor[:,-1]=0
        a=sparse.csr_matrix((data["affinity"],(data["src"],data["dst"])),shape=(len(self.rows),)*2)
        self.edges=a.minimum(a.T).tocsr()
        self.edges.setdiag(0)
        self.edges.eliminate_zeros()
        self.donor=.48+.52*high
        self.peer_cache={}

    def neighbour_votes(self,threshold):
        if threshold not in self.peer_cache:
            a=self.edges.copy()
            a.data=np.where(a.data>=threshold, a.data**5,0.)
            a.eliminate_zeros()
            a=a.multiply(self.donor[None,:]).tocsr()
            total=np.asarray(a.sum(1)).ravel()
            # Saturate the weight of long image bursts.
            v=(a @ (.85*self.own+.15*self.back))/(.55+total[:,None])
            self.peer_cache[threshold]=v.astype(np.float32)
        return self.peer_cache[threshold]

    def apply(self, rule):
        old=self.old
        if rule.family=="s3": return old.copy()
        if rule.family=="both_new":
            return np.where(((old[:,0]==self.new)&(self.ranks[3,:,0]==self.new))[:,None],self.ranks[3],old)
        if rule.family=="swap":
            a=int(rule.strength)-1;b=a+1
            use=(old[:,a]!=self.new)&(old[:,b]!=self.new)
            for other in (self.ranks[0],self.ranks[1],self.ranks[3]):
                hi=(other==old[:,[a]]);lo=(other==old[:,[b]])
                use&=hi.any(1)&lo.any(1)&(lo.argmax(1)<hi.argmax(1))
            out=old.copy()
            out[use,a]=old[use,b];out[use,b]=old[use,a]
            return out
        if rule.family=="fusion":
            score=self.own+rule.strength*self.back
        elif rule.family=="abundance":
            score=(self.own+.20*self.back)*np.exp(rule.strength*self.factor)
        else:
            score=self.own+.12*self.back+rule.strength*self.neighbour_votes(rule.threshold)
            if rule.family=="peer_abundance":
                score*=np.exp(.35*self.factor)
        score[:,-1]=-np.inf
        if rule.lock_first:
            anchor=old[:,0]!=self.new
            score[self.rows[anchor],old[anchor,0]]=np.inf
        top=np.argsort(-score,axis=1,kind="stable")[:,:5]
        out=top.copy()
        for j in range(5):
            out[self.slot==j,j]=self.new
            out[self.slot<j,j]=top[self.slot<j,j-1]
        if np.any((out==self.new)!=(old==self.new)): raise ValueError("Changed novelty rank")
        if rule.lock_first and np.any(out[:,0]!=old[:,0]): raise ValueError("Changed first prediction")
        return out
