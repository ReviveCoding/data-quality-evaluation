"""Reference-query accounting, competing policies and action decomposition."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
SEEDS=(17,29,43)
BUDGETS=(.01,.02,.05,.10)
def fit(x,y):
    if len(np.unique(y))<2:return DummyClassifier(strategy='prior').fit(x,y)
    return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500)).fit(x,y)
def proba(model,x,k):
    pred=model.predict_proba(x)
    out=np.zeros((len(x),k));out[:,model.classes_.astype(int)]=pred
    return out
def learn(feat,y,cand,audit,ref_audit):
    states=np.where(ref_audit==y[audit],0,np.where(ref_audit==cand[audit],1,2))
    assert np.all(y!=cand)
    j=fit(feat[audit],states)
    wrong=states!=0
    a=fit(feat[audit],wrong.astype(int))
    if not wrong.any(): raise ValueError('No errors in audit sample')
    b=fit(feat[audit][wrong],(states[wrong]==1).astype(int))
    return j,a,b
def predictions(models,feat):
    j,a,b=models
    joint=proba(j,feat,3)
    wrong=proba(a,feat,2)[:,1]
    right_alt=proba(b,feat,2)[:,1]
    seq=np.column_stack((1-wrong,wrong*right_alt,wrong*(1-right_alt)))
    return joint,seq
def resolve(y,cand,audit,review,auto,rank,total,reference):
    # Acquisition uses only rank, approved audit IDs and the declared budget.
    eligible=np.ones(len(y),bool);eligible[audit]=False
    pool=np.flatnonzero(eligible)
    count=total-len(audit) if review else 0
    if count<0 or count>len(pool):raise ValueError('Invalid reference budget')
    selected=pool[np.argsort(-rank[pool],kind='stable')[:count]]
    actions=np.zeros(len(y),np.int8)
    actions[auto]=1;actions[audit]=2;actions[selected]=3
    out=y.copy()
    out[actions==1]=cand[actions==1]
    acquired=np.r_[audit,selected]
    out[acquired]=reference[acquired]
    return out,actions
def score(y,out,ref,actions,hard):
    old=y!=ref;new=out!=ref;fixed=old&~new;inj=~old&new
    auto=actions==1;review=actions==3;audit=actions==2
    assert fixed.sum()-inj.sum()==old.sum()-new.sum()
    rate=lambda a,b:float(a/b) if b else np.nan
    return dict(rows=len(y),audit_queries=int(audit.sum()),review_queries=int(review.sum()),before_errors=int(old.sum()),fixed=int(fixed.sum()),injected=int(inj.sum()),residual_errors=int(new.sum()),net_per_1000=1000*(fixed.sum()-inj.sum())/len(y),auto_n=int(auto.sum()),auto_fixed=int((fixed&auto).sum()),auto_injected=int((inj&auto).sum()),auto_precision=rate((fixed&auto).sum(),auto.sum()),auto_coverage=auto.mean(),review_yield=rate((old&review).sum(),review.sum()),hard_correct_n=int((~old&hard).sum()),hard_correct_harmed=int((inj&hard).sum()),residual_rate=new.mean(),injected_per_original_correct=rate(inj.sum(),(~old).sum()))
def arms(j,s,rank,primary):
    yes=np.ones(len(j),bool);no=~yes
    auto=j[:,1]>j[:,0];seqauto=s[:,1]>s[:,0]
    marginal=1-j[:,:2].max(1)
    yield 'joint',marginal,auto,True
    yield 'two_stage',1-s[:,:2].max(1),seqauto,True
    yield 'joint_review_only',marginal,no,True
    yield 'joint_auto_only',marginal,auto,False
    yield 'keep_after_audit',marginal,no,False
    yield 'joint_rank_two_stage_action',marginal,seqauto,True
    yield 'two_stage_rank_joint_action',1-s[:,:2].max(1),auto,True
    yield 'error_probability_review',1-j[:,0],no,True
    for name,v in rank.items():
        yield name+'_review',v,no,True
        if primary:yield name+'_joint_action',v,auto,True
