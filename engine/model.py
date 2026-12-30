"""Chronological, match-result-only football models. No odds or provider forecasts."""
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from itertools import groupby
import math
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

@dataclass(frozen=True)
class Match:
    date: date
    home: str
    away: str
    hg: int | None
    ag: int | None
    season: int
    home_name: str = ""
    away_name: str = ""
    kickoff: str | None = None
    status: str = ""
    source: str = ""

    @property
    def finished(self):
        return self.hg is not None and self.ag is not None

    @property
    def outcome(self):
        return 0 if self.hg > self.ag else (1 if self.hg == self.ag else 2)

def points(gf, ga):
    return 3 if gf > ga else (1 if gf == ga else 0)

def result_probs(mat):
    return np.array([np.tril(mat,-1).sum(), np.trace(mat), np.triu(mat,1).sum()])

def normalize(p):
    return np.array(p)/np.sum(p)

class Form:
    """Every row is generated before results from the same date are ingested."""
    def __init__(self):
        self.elo = defaultdict(lambda:1500.)
        self.records = defaultdict(lambda:deque(maxlen=24))
        self.last = {}
        self.n = defaultdict(int)
        self.season = None
    def start_season(self, season):
        if self.season is not None and season != self.season:
            for t in self.elo:
                self.elo[t] = 1500 + .8*(self.elo[t]-1500)
        self.season = season
    def team_features(self, t, venue, day):
        rows = list(self.records[t]); recent = rows[-6:]
        venue_rows = [r for r in rows if r[4] == venue][-8:]
        def summary(rs):
            n=len(rs)
            # Weak shrinkage towards neutral values for promoted/unseen teams.
            return [(sum(r[0] for r in rs)+3*1.35)/(n+3),
                    (sum(r[1] for r in rs)+3*1.35)/(n+3),
                    (sum(r[2] for r in rs)+3*1.25)/(n+3),
                    sum(r[3] for r in rs)/(n+3)]
        return [self.elo[t]-1500, *summary(recent), *summary(venue_rows),
                min((day-self.last[t]).days, 28) if t in self.last else 14,
                min(self.n[t],40),len(recent),len(venue_rows)]
    def features(self, m):
        h=self.team_features(m.home, True, m.date)
        a=self.team_features(m.away, False, m.date)
        return np.array([*h,*a,*[x-y for x,y in zip(h,a)]],dtype=float)
    def update_day(self, matches):
        changes=defaultdict(float)
        for m in matches:
            h,a=m.home,m.away
            e=1/(1+10**((self.elo[a]-self.elo[h]-65)/400))
            actual=1 if m.hg>m.ag else (.5 if m.hg==m.ag else 0)
            delta=24*(actual-e)*math.sqrt(max(1,abs(m.hg-m.ag)))
            changes[h]+=delta; changes[a]-=delta
            self.records[h].append((m.hg,m.ag,points(m.hg,m.ag),actual-e,True))
            self.records[a].append((m.ag,m.hg,points(m.ag,m.hg),(1-actual)-(1-e),False))
            self.last[h]=self.last[a]=m.date
            self.n[h]+=1;self.n[a]+=1
        for t,d in changes.items(): self.elo[t]+=d

def chronological_features(matches):
    form=Form(); rows=[]; ordered=sorted(matches,key=lambda m:(m.date,m.home,m.away))
    for _, group in groupby(ordered,key=lambda m:m.date):
        day=list(group); form.start_season(day[0].season)
        rows.extend((m,form.features(m)) for m in day)
        form.update_day([m for m in day if m.finished])
    return rows,form

class GoalModel:
    """Regularized Poisson attack/defence log-linear fit, with optional DC correction."""
    def __init__(self, matches, asof):
        matches=list(matches)
        self.teams=sorted({t for m in matches for t in (m.home,m.away)})
        self.idx={t:i for i,t in enumerate(self.teams)}
        n=len(self.teams)
        H=np.array([self.idx[m.home] for m in matches]); A=np.array([self.idx[m.away] for m in matches])
        gh=np.array([m.hg for m in matches]); ga=np.array([m.ag for m in matches])
        w=np.array([.5**(max(0,(asof-m.date).days)/365) for m in matches])
        def objective(v):
            at=v[2:2+n];df=v[2+n:]
            lh=np.exp(v[0]+v[1]+at[H]+df[A]);la=np.exp(v[0]+at[A]+df[H])
            resH=w*(lh-gh);resA=w*(la-ga)
            loss=np.sum(w*(lh-gh*np.log(lh)+la-ga*np.log(la)))+2*np.sum(v[2:]**2)+.25*v[1]**2
            grad=np.r_[np.sum(resH+resA),np.sum(resH)+.5*v[1],
                  np.bincount(H,resH,minlength=n)+np.bincount(A,resA,minlength=n)+4*at,
                  np.bincount(A,resH,minlength=n)+np.bincount(H,resA,minlength=n)+4*df]
            return loss,grad
        init=np.r_[math.log(max(.4,np.average(ga,weights=w))),.2,np.zeros(2*n)]
        opt=minimize(objective,init,jac=True,method='L-BFGS-B',bounds=[(-1.5,1.5),(-1,1)]+[(-1.5,1.5)]*(2*n))
        if not opt.success: raise RuntimeError(f"Gol modeli optimizasyonu: {opt.message}")
        self.v=opt.x
        lh,la=np.array([self.rates(m) for m in matches]).T
        lo=-min(.2,.95/max(np.max(lh),np.max(la)))
        hi=min(.2,.95/np.max(lh*la))
        def loss_rho(rho):
            tau=np.ones(len(matches))
            for h,a,f in [(0,0,1-lh*la*rho),(0,1,1+lh*rho),(1,0,1+la*rho),(1,1,1-rho)]:
                mask=(gh==h)&(ga==a);tau[mask]=np.asarray(f)[mask] if np.ndim(f) else f
            return -np.sum(w*np.log(tau))+.5*rho*rho
        self.rho=float(minimize_scalar(loss_rho,bounds=(lo,hi),method='bounded').x)
    def rates(self,m):
        n=len(self.teams);v=self.v
        def coef(team,offset):return v[offset+self.idx[team]] if team in self.idx else 0.
        return (float(np.exp(v[0]+v[1]+coef(m.home,2)+coef(m.away,2+n))),
                float(np.exp(v[0]+coef(m.away,2)+coef(m.home,2+n))))
    def matrices(self,m):
        lh,la=self.rates(m)
        # Adaptive grid virtually eliminates truncation, including rare high rates.
        size=max(16,math.ceil(max(lh,la)+9*math.sqrt(max(lh,la))+8))
        k=np.arange(size)
        p=np.outer(poisson.pmf(k,lh),poisson.pmf(k,la));p/=p.sum()
        dc=p.copy()
        rho=np.clip(self.rho,-.95/max(lh,la),min(.95,.95/(lh*la)))
        dc[0,0]*=1-lh*la*rho;dc[0,1]*=1+lh*rho
        dc[1,0]*=1+la*rho;dc[1,1]*=1-rho
        dc/=dc.sum()
        return p,dc

def fit_classifiers(rows, use_catboost=True):
    X=np.stack([v for _,v in rows]); y=np.array([m.outcome for m,_ in rows])
    if len(set(y))!=3: raise ValueError("Üç maç sonucu sınıfı da eğitimde bulunmalı.")
    # The logistic benchmark uses only pre-match Elo difference.
    elo=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
    elo.fit(X[:,[0,13,26]],y)
    cls={"elo":elo}
    if use_catboost and CatBoostClassifier is not None:
        cat=CatBoostClassifier(iterations=160,depth=4,learning_rate=.045,l2_leaf_reg=6,
                              loss_function="MultiClass",random_seed=2026,thread_count=2,verbose=False,
                              allow_writing_files=False)
        cat.fit(X,y);cls["catboost"]=cat
    return cls

def candidates(goal,cls,m,x):
    po,dc=goal.matrices(m)
    pred={"poisson":result_probs(po),"dixon_coles":result_probs(dc),
          "elo":cls["elo"].predict_proba(x[[0,13,26]].reshape(1,-1))[0]}
    if "catboost" in cls:pred["catboost"]=cls["catboost"].predict_proba(x.reshape(1,-1))[0]
    return pred,dc

def reweight_scores(dc, p):
    """One coherent joint score distribution: DC conditional scores, ensemble 1X2 mass."""
    mat=dc.copy();old=result_probs(dc)
    masks=[np.tril(np.ones(dc.shape,dtype=bool),-1),np.eye(len(dc),dtype=bool),np.triu(np.ones(dc.shape,dtype=bool),1)]
    for i,mask in enumerate(masks): mat[mask]*=p[i]/max(old[i],1e-15)
    return mat/mat.sum()

def metrics(pred, y):
    p=np.array(pred);y=np.array(y);oh=np.eye(3)[y]
    return {"n":len(y),"log_loss":float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),
            "brier":float(np.mean(np.sum((p-oh)**2,axis=1))),
            "rps":float(np.mean(np.sum((np.cumsum(p,axis=1)[:,:2]-np.cumsum(oh,axis=1)[:,:2])**2,axis=1)/2)),
            "accuracy":float(np.mean(p.argmax(axis=1)==y))}

def blend_weights(records,names):
    X=np.array([[p[k] for k in names] for p,_,_,_ in records])
    y=np.array([m.outcome for _,m,_,_ in records])
    def objective(w):
        pp=np.einsum("nmc,m->nc",X,w)
        return -np.log(np.clip(pp[np.arange(len(y)),y],1e-12,1)).mean()
    result=minimize(objective,np.ones(len(names))/len(names),method="SLSQP",
                    bounds=[(0,1)]*len(names),constraints=[{"type":"eq","fun":lambda w:w.sum()-1}])
    if not result.success:return np.eye(len(names))[int(np.argmin([objective(w) for w in np.eye(len(names))]))]
    return normalize(np.maximum(result.x,0))

def backtest(rows, season, use_catboost=True):
    """Train once per calendar month on dates strictly earlier than its first day."""
    target=[(m,x) for m,x in rows if m.season==season and m.finished]
    records=[]
    for _,group in groupby(target,key=lambda z:(z[0].date.year,z[0].date.month)):
        block=list(group); cutoff=block[0][0].date.replace(day=1)
        train=[(m,x) for m,x in rows if m.finished and m.date<cutoff]
        if len(train)<100:continue
        goal=GoalModel([m for m,_ in train],cutoff);cls=fit_classifiers(train,use_catboost)
        y=[m.outcome for m,_ in train];base=(np.bincount(y,minlength=3)+1)/(len(y)+3)
        for m,x in block:
            pred,dc=candidates(goal,cls,m,x)
            records.append((pred,m,dc,base))
    return records

def eval_records(records,names,weights):
    y=[m.outcome for _,m,_,_ in records]
    report={name:metrics([p[name] for p,_,_,_ in records],y) for name in names}
    report["baseline"]=metrics([base for _,_,_,base in records],y)
    ensemble=[normalize(sum(w*p[k] for k,w in zip(names,weights))) for p,_,_,_ in records]
    report["ensemble"]=metrics(ensemble,y)
    correct=0
    for e,(_,m,dc,_) in zip(ensemble,records):
        mat=reweight_scores(dc,e)
        correct+=int(np.unravel_index(mat.argmax(),mat.shape)==(m.hg,m.ag))
    report["ensemble"]["score_accuracy"]=correct/len(y)
    return report

def summarize_matrix(mat):
    p=result_probs(mat);grid=np.indices(mat.shape)
    scores=[]
    for ind in np.argsort(mat.ravel())[-5:][::-1]:
        h,a=np.unravel_index(ind,mat.shape);scores.append({"score":f"{h}-{a}","probability":float(mat[h,a])})
    return {"probabilities":p.tolist(),"expected_home":float((mat*grid[0]).sum()),"expected_away":float((mat*grid[1]).sum()),
            "blank":[float(mat[0,:].sum()),float(mat[:,0].sum())],
            "three_plus":[float(mat[3:,:].sum()),float(mat[:,3:].sum())],
            "over35":float(mat[grid.sum(axis=0)>=4].sum()),
            "top_scores":scores,"over25":float(mat[grid.sum(axis=0)>=3].sum()),"btts":float(mat[1:,1:].sum())}
