#!/usr/bin/env python3
"""JECG revision experiments (inference/evaluation only; no retraining except optional arm-B fallback is NOT done).

Attach on Kaggle: ECG leads and patients, ECG_TEST output (10 weights),
ECG_JOINT_VS_SEPARATE output (clf_finetuned_<cfg>.weights.h5 + predictions),
Chapman-Shaoxing (optional, label audit only). GPU T4 x2.
Outputs revision_outputs/revision_results.json + predictions npz + CSVs.
"""
from __future__ import annotations
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent/"src",
           Path(__file__).resolve().parent.parent/"experiments", Path("/kaggle/working")):
    if (_p/"ecg_pipeline.py").exists() and str(_p) not in sys.path: sys.path.insert(0,str(_p))
import ecg_pipeline as P
import strengthening as S
import tensorflow as tf
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

CONFIGS=["5-lead","3-lead","4-lead"]; BOOT_N=1000; BOOT_SEED=123

def out_dir():
    return Path("/kaggle/working/revision_outputs") if Path("/kaggle/working").exists() else Path("revision_outputs")
def labels(ctx,df): return {t:ctx.data.mlbs[t].transform(df[c]).astype(np.float32) for t,c in zip(P.TASKS,P.COLS)}
def classify(clf,x12,batch=32):
    parts={t:[] for t in P.TASKS}
    for i in range(0,len(x12),batch):
        o=clf(tf.constant(x12[i:i+batch]),training=False)
        for t in P.TASKS: parts[t].append(o[t].numpy())
    return {t:np.concatenate(v) for t,v in parts.items()}
def assembled(ctx,cfg_name,df,rec):
    cfg=P.RECON_CFGS[cfg_name]; idx=P.LIMB_IDX+cfg["obs_chest_idx"]
    ds=ctx.data.make_dataset(df,apply_filter=True,input_idx=idx,target_idx=cfg["rec_chest_idx"],
        norm_mu=ctx.data.mu_rec,norm_std=ctx.data.std_rec,for_reconstruction=True)
    xs,ps=[],[]
    for xb,_ in ds: xs.append(xb.numpy()); ps.append(rec(xb,training=False).numpy())
    x=np.concatenate(xs); p=np.concatenate(ps); del xs,ps
    x12=P.assemble_12lead_np(x,p,cfg,ctx.data); return x12,x,p
def load_clf(ctx,path):
    tf.keras.mixed_precision.set_global_policy("float32")
    m=P.build_resnet1d_classifier(12,ctx.data.task_classes); m.load_weights(str(path)); return m
def find_b_weights(cfg):
    hits=list(Path("/kaggle/input").rglob(f"clf_finetuned_{cfg}.weights.h5")) if Path("/kaggle/input").exists() else []
    return hits[0] if hits else None
def aucs(y,p): 
    d={t:float(P.safe_macro_auc(y[t],p[t])) for t in P.TASKS}; d["average"]=float(np.mean([d[t] for t in P.TASKS])); return d

def patient_counts(patient_ids,n_boot=BOOT_N,seed=BOOT_SEED):
    """Cluster bootstrap: resample patients with replacement; every record
    of a sampled patient enters with that patient's multiplicity."""
    uniq,inv=np.unique(np.asarray(patient_ids).astype(str),return_inverse=True)
    rng=np.random.default_rng(seed); counts=np.zeros((n_boot,len(patient_ids)))
    for b in range(n_boot):
        sampled=rng.integers(0,len(uniq),size=len(uniq))
        mult=np.bincount(sampled,minlength=len(uniq)).astype(float)
        counts[b]=mult[inv]
    return counts,{"n_records":int(len(patient_ids)),"n_patients":int(len(uniq)),
                   "records_per_patient_max":int(np.bincount(inv).max())}
def boot_macro(y,p,counts):
    task_boots={}
    for t in P.TASKS:
        cb=[S._auc_from_counts(counts,y[t][:,j],p[t][:,j]) for j in range(y[t].shape[1]) if 0<y[t][:,j].sum()<len(y[t])]
        task_boots[t]=np.mean(np.stack(cb,1),1)
    task_boots["average"]=np.mean(np.stack([task_boots[t] for t in P.TASKS],1),1)
    return task_boots
def ci(a): return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]
def patient_bootstrap(y,preds,patient_ids):
    counts,info=patient_counts(patient_ids)
    boots={arm:boot_macro(y,p,counts) for arm,p in preds.items()}
    out={"info":info,"method":"patient-cluster paired bootstrap, 1000 resamples, seed 123; same patient resamples all arms",
         "arms":{},"paired_differences":{}}
    for arm in preds:
        out["arms"][arm]={t:{"point":aucs(y,preds[arm])[t],"ci95":ci(boots[arm][t]),"boot_sd":float(boots[arm][t].std())} for t in (*P.TASKS,"average")}
    pairs=[("C_joint","A_separate_unchanged"),("B_separate_finetuned","A_separate_unchanged"),("C_joint","B_separate_finetuned")]
    raw_p={}
    for hi,lo in pairs:
        if hi not in boots or lo not in boots: continue
        key=f"{hi}_minus_{lo}"; out["paired_differences"][key]={}
        for t in (*P.TASKS,"average"):
            d=boots[hi][t]-boots[lo][t]
            # two-sided bootstrap p (descriptive; Holm across 3 config x average primary tests applied in summary)
            pval=float(2*min(np.mean(d<=0),np.mean(d>=0))); pval=max(pval,1/BOOT_N)
            out["paired_differences"][key][t]={"point":float(aucs(y,preds[hi])[t]-aucs(y,preds[lo])[t]),
                "ci95":ci(d),"boot_sd":float(d.std()),"frac_gt_0":float(np.mean(d>0)),"bootstrap_p_two_sided":pval}
            if t=="average": raw_p[key]=pval
    out["holm_note"]="Apply Holm across primary average-AUC comparisons (3 configs x 3 pairs=9) before significance claims; raw bootstrap p stored per config."
    return out

def threshold_metrics(y_val,p_val,y_te,p_te,names):
    rows=[]; 
    for j,name in enumerate(names):
        yv,pv,yt,pt=y_val[:,j],p_val[:,j],y_te[:,j],p_te[:,j]
        row={"class":str(name),"support_test_pos":int(yt.sum()),"support_test_neg":int((1-yt).sum()),
             "prevalence_test":float(yt.mean())}
        if yt.sum() in (0,len(yt)) or yv.sum() in (0,len(yv)):
            row.update({"auc":None,"pr_auc":None,"note":"degenerate class in val/test"}); rows.append(row); continue
        fpr,tpr,thr=roc_curve(yv,pv); thr=float(thr[int(np.argmax(tpr-fpr))])
        pred=(pt>=thr).astype(int)
        tp=int(((pred==1)&(yt==1)).sum()); fp=int(((pred==1)&(yt==0)).sum())
        fn=int(((pred==0)&(yt==1)).sum()); tn=int(((pred==0)&(yt==0)).sum())
        sens=tp/max(tp+fn,1); spec=tn/max(tn+fp,1); prec=tp/max(tp+fp,1)
        row.update({"auc":float(roc_auc_score(yt,pt)),"pr_auc":float(average_precision_score(yt,pt)),
            "threshold_youden_validation":thr,"sensitivity":float(sens),"specificity":float(spec),
            "precision":float(prec),"f1":float(2*prec*sens/max(prec+sens,1e-12)),
            "tp":tp,"fp":fp,"fn":fn,"tn":tn})
        rows.append(row)
    valid=[r for r in rows if r.get("f1") is not None]
    tp=sum(r["tp"] for r in valid); fp=sum(r["fp"] for r in valid); fn=sum(r["fn"] for r in valid)
    prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
    summary={"macro_f1":float(np.mean([r["f1"] for r in valid])) if valid else None,
             "micro_f1":float(2*prec*rec/max(prec+rec,1e-12)),
             "macro_pr_auc":float(np.mean([r["pr_auc"] for r in valid])) if valid else None,
             "macro_sensitivity":float(np.mean([r["sensitivity"] for r in valid])) if valid else None,
             "macro_specificity":float(np.mean([r["specificity"] for r in valid])) if valid else None}
    return rows,summary

def ece_brier(y,p):
    e=S.calibration_ece(y,p); return {"ece":e["ece"],"brier":float(np.mean((p-y)**2)),"bins":e["bins"]}
def temperature_scale(y_val,p_val,y_te,p_te):
    def logits(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
    out={}
    for t in P.TASKS:
        zv,zt=logits(p_val[t]),logits(p_te[t]); yv,yt=y_val[t],y_te[t]
        def nll(logT):
            q=1/(1+np.exp(-zv/np.exp(logT))); q=np.clip(q,1e-7,1-1e-7)
            return float(-np.mean(yv*np.log(q)+(1-yv)*np.log(1-q)))
        res=minimize_scalar(nll,bounds=(-2,2),method="bounded"); T=float(np.exp(res.x))
        q_te=1/(1+np.exp(-zt/T))
        out[t]={"temperature_validation":T,"before":ece_brier(yt,p_te[t]),"after":ece_brier(yt,q_te)}
    return out

def recon_arrays(ctx,cfg_name,df,model):
    cfg=P.RECON_CFGS[cfg_name]; idx=P.LIMB_IDX+cfg["obs_chest_idx"]
    ds=ctx.data.make_dataset(df,apply_filter=True,input_idx=idx,target_idx=cfg["rec_chest_idx"],
        norm_mu=ctx.data.mu_rec,norm_std=ctx.data.std_rec,for_reconstruction=True)
    xs,ys,ps=[],[],[]
    for xb,yb in ds: xs.append(xb.numpy()); ys.append(yb.numpy()); ps.append(model(xb,training=False).numpy())
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(ps)
def recon_scores(y,p):
    per=[]
    for j in range(y.shape[2]):
        yt,pt=y[:,:,j].ravel(),p[:,:,j].ravel()
        ss=1-np.sum((yt-pt)**2)/max(np.sum((yt-yt.mean())**2),1e-12)
        per.append({"R2":float(ss),"RMSE_norm":float(np.sqrt(np.mean((yt-pt)**2))),
            "pearson_r":float(np.corrcoef(yt,pt)[0,1]),
            "PRD_percent":float(100*np.sqrt(np.sum((yt-pt)**2)/max(np.sum(yt**2),1e-12)))})
    return {"mean_R2":float(np.mean([r["R2"] for r in per])),"per_lead":per}
def linear_baseline(ctx,cfg_name):
    """Per-timestep ridge linear map input leads -> missing chest leads.
    Fit folds 7-8 (subsample timesteps), evaluate fold 10. Same norm space."""
    rec=ctx.standalone_rec(cfg_name)  # only for shapes; weights unused
    x_tr,y_tr,_=recon_arrays(ctx,cfg_name,ctx.data.rec_train_df,rec)
    x_te,y_te,_=recon_arrays(ctx,cfg_name,ctx.data.test_df,rec)
    rng=np.random.default_rng(42)
    X=x_tr.reshape(-1,x_tr.shape[2]); Y=y_tr.reshape(-1,y_tr.shape[2])
    sel=rng.choice(len(X),size=min(2_000_000,len(X)),replace=False); X,Y=X[sel],Y[sel]
    Xb=np.concatenate([X,np.ones((len(X),1),np.float32)],1)
    lam=1.0; W=np.linalg.solve(Xb.T@Xb+lam*np.eye(Xb.shape[1]),Xb.T@Y)
    Xte=np.concatenate([x_te.reshape(-1,x_te.shape[2]),np.ones((x_te.shape[0]*x_te.shape[1],1),np.float32)],1)
    pred=(Xte@W).reshape(y_te.shape)
    return {"method":"ridge linear per-timestep lead mapping, lambda=1, fit folds7-8 subsample 2M timesteps",
            **recon_scores(y_te,pred)}

def morphology(ctx,cfg_name="5-lead"):
    """Beat morphology on joint reconstructions, mV approx (filtered space).
    R peaks detected on TRUE lead; failures counted, not silently dropped."""
    cfg=P.RECON_CFGS[cfg_name]
    _,y,p=recon_arrays(ctx,cfg_name,ctx.data.test_df,ctx.joint_rec(cfg_name))
    mu=ctx.data.mu_rec[0,0]; std=ctx.data.std_rec[0,0]
    out={}
    for j,lead in enumerate(cfg["rec_chest"]):
        li=P.LEAD_IDX[lead]; yt=y[:,:,j]*std[li]+mu[li]; pt=p[:,:,j]*std[li]+mu[li]
        errs={"rpeak_amp_mV":[],"st_proxy_mV":[],"t_amp_mV":[],"qrs_width_proxy_ms":[]}
        n_beats=0; n_fail_records=0; n_qrs_fail=0
        for i in range(len(yt)):
            sig=yt[i]; prom=max(0.2*np.std(sig),0.05)
            peaks,_=find_peaks(sig,distance=250,prominence=prom)
            peaks=peaks[(peaks>100)&(peaks<4500)]
            if len(peaks)==0: n_fail_records+=1; continue
            for r in peaks:
                n_beats+=1
                errs["rpeak_amp_mV"].append(abs(pt[i,r]-yt[i,r]))
                errs["st_proxy_mV"].append(abs(pt[i,r+40]-yt[i,r+40]))  # R+80ms
                t0,t1=r+100,r+200  # 200-400 ms
                errs["t_amp_mV"].append(abs(pt[i,t0:t1].max()-yt[i,t0:t1].max()))
                def width(s):
                    thr=s[r]*0.5; a=r
                    while a>0 and s[a]>thr: a-=1
                    b=r
                    while b<len(s)-1 and s[b]>thr: b+=1
                    return (b-a)*2.0 if b>a else None  # ms at 500Hz
                wt,wp=width(yt[i]),width(pt[i])
                if wt is None or wp is None or wt>300 or wp>300: n_qrs_fail+=1
                else: errs["qrs_width_proxy_ms"].append(abs(wp-wt))
        out[lead]={**recon_scores(y[:,:,j:j+1],p[:,:,j:j+1])["per_lead"][0],
            "n_beats":n_beats,"records_no_rpeak_detected":n_fail_records,"qrs_width_failures":n_qrs_fail,
            **{k:{"mae":float(np.mean(v)) if v else None,"median_abs_err":float(np.median(v)) if v else None,"n":len(v)} for k,v in errs.items()}}
    out["_note"]="ST/T/QRS are fixed-offset proxies on high-pass filtered signals, no delineation; not clinical measurements."
    return out

def five_electrode(ctx):
    """True 5-electrode inference: I,II,V1,V3,V6 measured; III/aVR/aVL/aVF
    derived by Einthoven/Goldberger in raw filtered mV, then renormalised.
    Evaluates joint 5-lead model + standalone/unchanged arm."""
    cfg_name="5-lead"; cfg=P.RECON_CFGS[cfg_name]
    x_in,y_true,_=recon_arrays(ctx,cfg_name,ctx.data.test_df,ctx.joint_rec(cfg_name))
    mu=ctx.data.mu_rec[0,0]; std=ctx.data.std_rec[0,0]
    input_leads=["I","II","III","aVR","aVL","aVF"]+cfg["obs_chest"]
    raw=x_in.copy()
    for j,lead in enumerate(input_leads): raw[:,:,j]=x_in[:,:,j]*std[P.LEAD_IDX[lead]]+mu[P.LEAD_IDX[lead]]
    I,II=raw[:,:,0],raw[:,:,1]
    derived={"III":II-I,"aVR":-(I+II)/2,"aVL":I-II/2,"aVF":II-I/2}
    x5=x_in.copy()
    for lead,vals in derived.items():
        j=input_leads.index(lead); li=P.LEAD_IDX[lead]; x5[:,:,j]=(vals-mu[li])/std[li]
    res={"measured":["I","II","V1","V3","V6"],"derived_limb":["III","aVR","aVL","aVF"],
         "note":"inference only, models trained on recorded limb leads; derivation applied at test time"}
    for name,rec,clf in [("joint",ctx.joint_rec(cfg_name),ctx.joint_clf(cfg_name)),
                         ("standalone_unchanged",ctx.standalone_rec(cfg_name),load_clf(ctx,ctx.weights["clf_resnet_12lead.weights.h5"]))]:
        pred=ctx.reconstruct(rec,x5); x12=P.assemble_12lead_np(x5,pred,cfg,ctx.data)
        res[name]={"recon":recon_scores(y_true,pred),"auc":aucs(ctx.data.Y_te,classify(clf,x12))}
    return res

def chapman_audit(ctx):
    d=P.find_chapman_dir(); out={"attached":bool(d),"path":str(d) if d else None}
    if not d: out["conclusion"]="Chapman not attached; audit from publication only."; return out
    files=list(d.rglob("*")); out["n_files"]=len([f for f in files if f.is_file()])
    out["extensions"]={}
    for f in files:
        if f.is_file(): out["extensions"][f.suffix.lower()]=out["extensions"].get(f.suffix.lower(),0)+1
    meta=[str(f.relative_to(d)) for f in files if f.suffix.lower() in (".csv",".xlsx",".xls")]
    out["metadata_files"]=meta[:20]
    out["conclusion"]=("Inspect Rhythm/Beat or SNOMED Dx fields in metadata/headers. "
      "Do NOT force-map to PTB-XL CD/HYP/MI/NORM/STTC + form/rhythm unless a clinician-reviewed "
      "code-level mapping with exclusions and support counts is documented.")
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--configs",nargs="+",default=CONFIGS); ap.add_argument("--debug",action="store_true")
    args=ap.parse_args(); out=out_dir(); out.mkdir(parents=True,exist_ok=True); t0=time.time()
    ctx=S.Context(out,debug=args.debug); data=ctx.data
    y_te=data.Y_te; y_va=labels(ctx,data.val_df)
    patient_ids=data.test_df["patient_id"].to_numpy() if "patient_id" in data.test_df else data.test_df.index.to_numpy()
    results={"protocol":"JECG revision inference experiments; submitted manuscript unchanged; fold10 test, fold9 thresholds/calibration",
             "configs":{},"chapman_label_audit":chapman_audit(ctx)}
    for cfg_name in args.configs:
        print(f"\n=== {cfg_name} ==="); cfg=P.RECON_CFGS[cfg_name]
        # Test/val assembled standalone + joint
        x12_te_sa,_,_=assembled(ctx,cfg_name,data.test_df,ctx.standalone_rec(cfg_name))
        x12_va_sa,_,_=assembled(ctx,cfg_name,data.val_df,ctx.standalone_rec(cfg_name))
        x12_te_j,_,_=assembled(ctx,cfg_name,data.test_df,ctx.joint_rec(cfg_name))
        x12_va_j,_,_=assembled(ctx,cfg_name,data.val_df,ctx.joint_rec(cfg_name))
        clf12=load_clf(ctx,ctx.weights["clf_resnet_12lead.weights.h5"])
        preds={"A_separate_unchanged":classify(clf12,x12_te_sa),"C_joint":classify(ctx.joint_clf(cfg_name),x12_te_j)}
        preds_va={"A_separate_unchanged":classify(clf12,x12_va_sa),"C_joint":classify(ctx.joint_clf(cfg_name),x12_va_j)}
        bw=find_b_weights(cfg_name)
        if bw:
            clf_b=load_clf(ctx,bw); preds["B_separate_finetuned"]=classify(clf_b,x12_te_sa); preds_va["B_separate_finetuned"]=classify(clf_b,x12_va_sa)
        else:
            print(f"WARNING arm B weights not found for {cfg_name}; attach ECG_JOINT_VS_SEPARATE output. A/C only.")
        entry={"auc":{a:aucs(y_te,p) for a,p in preds.items()},
               "patient_bootstrap":patient_bootstrap(y_te,preds,patient_ids),
               "per_class_validation_thresholds":{},"calibration_temperature":{}}
        for arm in preds:
            entry["per_class_validation_thresholds"][arm]={}
            for t in P.TASKS:
                rows,summary=threshold_metrics(y_va[t],preds_va[arm][t],y_te[t],preds[arm][t],data.statements[t])
                entry["per_class_validation_thresholds"][arm][t]={"summary":summary,"rows":rows}
            entry["calibration_temperature"][arm]=temperature_scale(y_va,preds_va[arm],y_te,preds[arm])
        entry["linear_regression_baseline"]=linear_baseline(ctx,cfg_name)
        _,y_rec,p_joint=recon_arrays(ctx,cfg_name,data.test_df,ctx.joint_rec(cfg_name))
        _,_,p_sa=recon_arrays(ctx,cfg_name,data.test_df,ctx.standalone_rec(cfg_name))
        entry["recon_joint"]=recon_scores(y_rec,p_joint); entry["recon_standalone"]=recon_scores(y_rec,p_sa)
        results["configs"][cfg_name]=entry
        np.savez_compressed(out/f"revision_predictions_{cfg_name}.npz",
            ecg_ids=np.array([str(i) for i in data.test_df.index]),patient_ids=np.array([str(i) for i in patient_ids]),
            **{f"y_{t}":y_te[t] for t in P.TASKS},
            **{f"{a}_{t}":preds[a][t] for a in preds for t in P.TASKS})
        del x12_te_sa,x12_va_sa,x12_te_j,x12_va_j; gc.collect()
    results["morphology_joint_5lead"]=morphology(ctx,"5-lead")
    results["five_electrode_derived_limb"]=five_electrode(ctx)
    results["runtime_s"]=time.time()-t0
    (out/"revision_results.json").write_text(json.dumps(results,indent=2,default=str))
    print("Saved",out/"revision_results.json","runtime",results["runtime_s"])
if __name__=="__main__": main()
