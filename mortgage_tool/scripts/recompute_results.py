import sys, glob, json; sys.path.insert(0,'.')  # lancer depuis le dossier mortgage_tool
import numpy as np, pandas as pd, model as m, curve as cv, engines as en
frames=[]
for f in sorted(glob.glob('data/*.csv')):
    name=f.split('/')[-1]; wide=m.read_snb_csv(open(f,'rb'),name=name.rsplit('.',1)[0])
    cube=next(k for k in ("zikrepro","zimoma") if k in name)
    wide.columns=[cube+c[c.index("|"):] for c in wide.columns]; frames.append(m.friendly_snb_columns(wide))
c=cv.curve_table(pd.concat(frames,axis=1).sort_index())
loan,B,H,al,mg,N,seed=800_000,20_000,10,0.95,1.0,2000,42
b=B/loan*100
P={e:en.scenarios_by_engine(e,c,None,None,True,mg,H,N,seed,0.5,0.0) for e in ("bootstrap","facteurs")}
NA=cv.TRANCHE_NAMES
def mix(w): return " + ".join(f"{w[i]*100:.0f} % {NA[i]}" for i in np.argsort(-w) if w[i]>.005)
res={}
for lab,Pl in (("bootstrap",[P["bootstrap"]]),("facteurs",[P["facteurs"]]),("robuste",[P["bootstrap"],P["facteurs"]])):
    s=cv.solve_cvar(Pl,b,al); bmin,bw=cv.min_feasible_budget(Pl,al,return_w=True)
    cost=np.mean([cv.expected_rate(p,s.w) for p in Pl])/100*loan
    print(lab, mix(s.w), f"cost {cost:,.0f} cvars {[round(x/100*loan) for x in s.cvars]} lam {s.lam:.4f} lams {[round(x,4) for x in s.lams]} bmin {bmin/100*loan:,.0f} ({mix(bw)})")
    print("   diag", {k:f"{v:.1e}" for k,v in s.diag.items()})
    res[lab]=s
# cross-evaluation
for lab,s in res.items():
    print(lab,"-> CVaR boot %.0f fact %.0f ; cost boot %.0f fact %.0f"%tuple(x/100*loan for x in (cv.portfolio_cvar(P["bootstrap"],s.w,al),cv.portfolio_cvar(P["facteurs"],s.w,al),cv.expected_rate(P["bootstrap"],s.w),cv.expected_rate(P["facteurs"],s.w))))
# strategies in robust
def strat(sw):
    z=np.zeros(11); out={}
    a=z.copy(); a[0]=1; out["All SARON"]=a
    a=z.copy(); a[10]=1; out["All fixed 10-year"]=a
    a=z.copy(); a[0]=.5; a[10]=.5; out["50/50"]=a
    return out
for n,w in strat(None).items():
    print(n,"cost %.0f"%np.mean([cv.expected_rate(P[e],w)/100*loan for e in P]),"stress %.0f"%max(cv.portfolio_cvar(P[e],w,al)/100*loan for e in P))
# walk-forward
starts=[d for d in c.index if pd.Timestamp("2013-01-01")<=d<=c.index[-1]-pd.DateOffset(months=60) and d.month in (1,7)]
S=strat(None)
for eng in ("bootstrap","facteurs","robuste"):
    wf=cv.walk_forward(c,starts,loan,B,mg,5,al,True,0.5,1000,seed,None,S,scenario_fn=en.replay_scenario_fn(eng))
    agg=wf.groupby("Strategy").agg(n=("Start","nunique"),interets=("Interest (CHF)","mean"),pire=("Max yearly payment (CHF)","max"),dep=("Exceeds budget","sum")).round(0)
    print("WF",eng,len(starts),"exclus",len(wf.attrs["exclusions"])); print(agg)
print("--- sans centrage")
P2={e:en.scenarios_by_engine(e,c,None,None,False,mg,H,N,seed,0.5,0.0) for e in ("bootstrap","facteurs")}
s=cv.solve_cvar([P2["bootstrap"],P2["facteurs"]],b,al); print("robuste", mix(s.w), "lam %.3f"%s.lam, "cost %.0f"%(np.mean([cv.expected_rate(p,s.w) for p in P2.values()])/100*loan))
s=cv.solve_cvar([P2["bootstrap"]],b,al); print("bootstrap", mix(s.w), "lam %.3f"%s.lam, "cost %.0f"%(cv.expected_rate(P2["bootstrap"],s.w)/100*loan))
