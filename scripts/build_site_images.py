import os, glob, json
from PIL import Image
import argparse
ap=argparse.ArgumentParser(description="Convert the published figures to WebP for the GitHub Pages site.")
ap.add_argument("--repo",default=".");ap.add_argument("--out",default="docs")
A=ap.parse_args()
R=os.path.join(A.repo,"results")+"/"; O=os.path.join(A.out,"img")+"/"
os.makedirs(O,exist_ok=True)
def conv(src,dst,maxw=1700,q=80):
    im=Image.open(src).convert("RGB")
    if im.size[0]>maxw: im=im.resize((maxw,int(im.size[1]*maxw/im.size[0])),Image.LANCZOS)
    im.save(O+dst,"WEBP",quality=q,method=6); return dst
man={}
conds=["baseline","hidden_freeze","hidden_freeze_morphology","hidden_freeze_first_6","restore_beta_0p1","periodic_reset_150","restore_development_step_16_beta_0p1","restore_development_step_16_period_150"]
e1={}
for m in ["gecko","butterfly","planaria","spider"]:
    b=R+f"experiment_1/{m}/"
    e1[m]={"metrics":conv(b+"core_morphology_metrics.png",f"e1_{m}_metrics.webp"),
           "hidden":conv(b+"hidden_channel_dynamics.png",f"e1_{m}_hidden.webp"),
           "visible":conv(b+"visible_channel_dynamics.png",f"e1_{m}_visible.webp"),
           "snapshots":conv(b+"morphology_snapshots.png",f"e1_{m}_snapshots.webp"),
           "final":{c:conv(b+f"final_t10000__{c}.png",f"e1_{m}_final_{c}.webp",maxw=1400) for c in conds}}
man["exp1"]=e1
e2={}
for m in ["gecko","butterfly"]:
    b=R+f"experiment_2/{m}/"
    reps=[]
    e2[m]={"recovery":conv(b+"morphological_stability_recovery.png",f"e2_{m}_recovery.webp"),
           "hidden":conv(b+"hidden_divergence_from_control.png",f"e2_{m}_hidden.webp"),
           "deviation":conv(b+"morphological_deviation_from_control.png",f"e2_{m}_deviation.webp"),
           "masks":conv(b+"primitive_erase_masks.png",f"e2_{m}_masks.webp",maxw=1400),"pca":{}}
    import pandas as pd
    fr=pd.read_csv(b+"figure_replicas.csv")
    for s,sd in [("persistent","persistent"),("growing_restore","growing_restore")]:
        n={("gecko","persistent"):"003",("gecko","growing_restore"):"017",("butterfly","persistent"):"026",("butterfly","growing_restore"):"023"}[(m,s)]; rid=b+sd+"/replicate_"+n
        e2[m]["pca"][s]={"replicate":n,"pca3d":conv(rid+"/hidden_pca_3d.png",f"e2_{m}_{s}_pca3d.webp",maxw=1800),
                         "snapshots":conv(rid+"/perturbation_snapshots.png",f"e2_{m}_{s}_snap.webp")}
man["exp2"]=e2
e3={}
for mp in ["transplant","insertion"]:
    for m in ["gecko","planaria"]:
        b=R+f"experiment_3/{mp}/{m}/"
        e3[f"{mp}/{m}"]={"preview":conv(b+f"{mp}_preview.png",f"e3_{mp}_{m}_preview.webp",maxw=1400),
                         "metrics":conv(b+"analysis/morphology_metrics.png",f"e3_{mp}_{m}_metrics.webp")}
        for s in ["persistent","growing_restore"]:
            f=sorted(glob.glob(b+f"analysis/{s}/snapshots_replica_*.png"))[0]
            rep=os.path.basename(f).split("_")[-1].split(".")[0]
            e3[f"{mp}/{m}"][s]={"img":conv(f,f"e3_{mp}_{m}_{s}_snap.webp"),"replicate":rep}
man["exp3"]=e3
os.makedirs(os.path.join(A.out,"data"),exist_ok=True); json.dump(man,open(os.path.join(A.out,"data","images.json"),"w"),separators=(",",":"))
tot=sum(os.path.getsize(O+f) for f in os.listdir(O)); print(len(os.listdir(O)),"images",round(tot/1e6,1),"MB")
