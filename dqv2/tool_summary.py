"""Estimate paired contrasts using each held-out tool family as the sampling unit."""
import numpy as np,pandas as pd
from pathlib import Path
OUT=Path(__file__).resolve().parent/'results'
def main():
    f=pd.read_csv(OUT/'tool_fixture_rows.csv');rows=[]
    for m,x in f.groupby('method'):
        ok=x.final_ok.to_numpy();orig=x.original_ok.to_numpy()
        rows.append(dict(method=m,N=len(x),original=int(orig.sum()),correct=int(ok.sum()),fixed=int((~orig&ok).sum()),harmed=int((orig&~ok).sum()),unexpected_state=int(x.unexpected_state.sum()),net_per1000=1000*(ok.sum()-orig.sum())/len(x)))
    pd.DataFrame(rows).to_csv(OUT/'tool_methods.csv',index=False)
    piv=f.pivot_table(index='family',columns='method',values='final_ok');a=piv['learned_same_signals']-piv['context_and_execution_rule']
    rng=np.random.default_rng(701);boot=a.to_numpy()[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)*100
    pd.DataFrame([dict(families=len(a),delta_accuracy_pp=a.mean()*100,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),families_won=int((a>0).sum()),families_tied=int((a==0).sum()),families_lost=int((a<0).sum()))]).to_csv(OUT/'tool_paired_family.csv',index=False)
    piv.to_csv(OUT/'tool_family_accuracy.csv')
if __name__=='__main__':main()
