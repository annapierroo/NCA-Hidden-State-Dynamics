import pandas as pd, numpy as np, json, os
import argparse
ap=argparse.ArgumentParser(description="Build the data files of the GitHub Pages site from the published results.")
ap.add_argument("--repo",default=".");ap.add_argument("--out",default="docs")
A=ap.parse_args()
R=os.path.join(A.repo,"results")+"/"; O=os.path.join(A.out,"data")+"/"
os.makedirs(O,exist_ok=True)
H=10000
def clean(v):
    if isinstance(v,(np.floating,float)):
        return None if (pd.isna(v) or np.isinf(v)) else float(v)
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(np.bool_,)): return bool(v)
    return v
def recs(df): return [{k:clean(v) for k,v in r.items()} for r in df.to_dict("records")]
def km(times,events):
    t=np.array(times,float); e=np.array(events,bool)
    n=len(t); s=1.0; pts=[[0,1.0]]
    for u in np.unique(t[e]):
        at=(t>=u).sum(); d=((t==u)&e).sum()
        s*=1-d/at; pts.append([float(u),float(s)])
    pts.append([H,pts[-1][1]]); return pts
# ---------- Exp 1
cond=pd.read_csv(R+"experiment_1/gecko/conditions.csv")
exp1={"horizon":H,"conditions":recs(cond[["name","label","family","parameter_name","parameter","reference_step","spatial_scope"]]),"morphologies":{}}
for m in ["gecko","butterfly","planaria","spider"]:
    d=pd.read_csv(R+f"experiment_1/{m}/per_run_summary.csv")
    nv=pd.read_csv(R+f"experiment_1/{m}/core_morphology_metrics_n_valid.csv")
    out={}
    for c in cond.name:
        x=d[d.condition==c].sort_values("replicate")
        ev=x.event_observed.astype(bool).values
        st=np.where(ev,x.survival_time.values,H)
        valid=x[x.final_alpha_iou.notna()]
        g=nv[nv.condition==c].sort_values("step")
        ch=g[g.n_valid.diff().fillna(1)!=0][["step","n_valid"]]
        out[c]={"n":int(len(x)),"left":int(ev.sum()),"surv_times":[float(v) for v in st],"events":[bool(v) for v in ev],
          "km":km(st,ev),"median_exit":(float(np.median(st[ev])) if ev.sum()*2>len(x) else None),
          "n_valid_final":int(g.n_valid.iloc[-1]),"n_valid_curve":[[int(a),int(b)] for a,b in ch.values],
          "final":{"iou":[clean(v) for v in x.final_alpha_iou],"area":[clean(v) for v in x.final_area_ratio],"mse":[clean(v) for v in x.final_target_mse]},
          "median":{"iou":clean(valid.final_alpha_iou.median()) if len(valid) else None,"area":clean(valid.final_area_ratio.median()) if len(valid) else None,"mse":clean(valid.final_target_mse.median()) if len(valid) else None}}
    exp1["morphologies"][m]=out
json.dump(exp1,open(O+"exp1.json","w"),separators=(",",":"))
# ---------- Exp 2
exp2={}
for m in ["gecko","butterfly"]:
    rs=pd.read_csv(R+f"experiment_2/{m}/recovery_summary.csv")
    pc=pd.read_csv(R+f"experiment_2/{m}/paired_model_comparison.csv")
    pc=pc[["branch","endpoint","n_matched_evaluation_seeds","growing_minus_persistent_fraction","paired_bootstrap_ci95_low","paired_bootstrap_ci95_high"]]
    exp2[m]={"recovery":recs(rs[["system","branch","endpoint","n_recorded","n_eligible","n_numerical_failures","successes","fraction","ci95_low","ci95_high","median_recovery_delay_after_exit"]]),"paired":recs(pc)}
json.dump(exp2,open(O+"exp2.json","w"),separators=(",",":"))
# ---------- Exp 3
exp3={}
for man in ["transplant","insertion"]:
    for m in ["gecko","planaria"]:
        d=pd.read_csv(R+f"experiment_3/{man}/{m}/analysis/per_run_summary.csv")
        cols=["system","replicate","condition","hidden_reference","numerical_failure_step","first_sustained_target_step","fraction_final_200_in_target","final_alpha_iou","final_composite_alpha_iou","final_composite_area_ratio","final_composite_target_retention","final_composite_ectopic_growth","final_composite_target_mse"]
        exp3[f"{man}/{m}"]=recs(d[cols])
json.dump(exp3,open(O+"exp3.json","w"),separators=(",",":"))
for f in os.listdir(O): print(f,os.path.getsize(O+f)//1024,"KB")
print(sorted(set(r["endpoint"] for r in exp2["gecko"]["recovery"])))
print(sorted(set(r["branch"] for r in exp2["gecko"]["recovery"])))
