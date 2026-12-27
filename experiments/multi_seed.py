#!/usr/bin/env python3
"""Independent multi-seed protocol: ONE seed per Kaggle notebook/run.

Seeds: 42, 123, 202, 3407, 2026 (pass --seed; each notebook fixes one).
Per seed, EVERYTHING is trained from scratch under that seed:
  1. ResNet1D 12-lead classifier (folds 1-8, augmentation, <=30 ep).
  2. For each config (3/4/5-lead):
     - standalone causal TCN (PTB pretrain + folds 7-8 finetune),
     - arm A: standalone reconstructions -> unchanged classifier,
     - arm B: classifier copy fine-tuned on frozen standalone
       reconstructions (folds 7-8, fold-9 early stop, TCN frozen),
     - arm C: joint end-to-end (warm-started from THIS seed's
       standalone TCN + classifier, folds 7-8, lambda 0.3/0.7).
No weights are shared across seeds. Within a seed, arms A/B/C share
that seed's standalone TCN and classifier warm start (the controlled
comparison). Preprocessing/normalisation stats are fixed (seed-42
500-record sample) so seed variation is training variation only:
initialisation, data order, dropout, augmentation draws. B and C are
reseeded identically before training so their stochastic streams are
comparable; each stage is reseeded deterministically from the seed.

Checkpointing / resume:
  - Weights + per-config JSON + predictions NPZ are written after
    every config, and zipped to multi_seed_seed<SEED>_checkpoint.zip.
  - Rerunning the same notebook skips finished stages (cached weights
    in the output dir). To resume in a NEW session, attach the
    previous version's output (or the checkpoint zip extracted as a
    dataset): seed-matching weights/JSON found under /kaggle/input
    are staged into the output dir automatically. Other seeds'
    weights are never staged.
  - Signal cache: reused from /kaggle/input if a previous output
    with ptbxl_raw_f16.npy is attached; else built once per session.

Outputs (multi_seed_seed<SEED>_outputs/):
  seed<SEED>_<cfg>.json       recon R2/RMSE/NRMSE (standalone+joint),
                              AUC A/B/C + recorded 12-lead, histories
  seed<SEED>_summary.json     all configs + protocol + runtimes
  predictions_<cfg>.npz       y_true, A/B/C probs, ecg_ids, patient_ids
  *.weights.h5                clf, tcn_rec, clf_finetuned, joint tcn/clf
Paired/patient bootstrap is done afterwards from the NPZ files
(revision_experiments.py), not repeated per seed.

Attach: ECG leads and patients dataset only (PTB-XL + PTB Diagnostic).
GPU T4 x2. Estimate 7-8 GPU-h per seed (main rerun was 6h19 for
classifier+3xTCN+3xjoint+eval; arm B x3 adds ~1-1.5 h).
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

for _p in (Path(__file__).resolve().parent,
           Path(__file__).resolve().parent.parent / "src",
           Path("/kaggle/working")):
    if (_p / "ecg_pipeline.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ecg_pipeline as P  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402

CONFIGS = ["3-lead", "4-lead", "5-lead"]
SEEDS = [42, 123, 202, 3407, 2026]


def reseed(seed: int) -> None:
    tf.random.set_seed(seed)
    np.random.seed(seed % (2 ** 32))


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def stage_resume(out: Path, seed: int) -> None:
    """Copy this seed's checkpoint files from attached inputs, if any.
    Only files whose names carry this seed or are plain weight files
    inside a seed<SEED> folder are staged; never other seeds."""
    base = Path("/kaggle/input")
    if not base.exists():
        return
    staged = []
    for f in base.rglob("*"):
        if not f.is_file():
            continue
        in_seed_dir = any(f"seed{seed}" in part for part in f.parts)
        named_seed = f.name.startswith(f"seed{seed}_")
        if f.suffixes[-2:] == [".weights", ".h5"] and in_seed_dir:
            dest = out / f.name
        elif named_seed and f.suffix in (".json", ".npz"):
            dest = out / f.name
        elif f.name.startswith("predictions_") and in_seed_dir:
            dest = out / f.name
        else:
            continue
        if not dest.exists():
            shutil.copy2(f, dest)
            staged.append(f.name)
    if staged:
        print(f"Resume: staged {len(staged)} checkpoint files: {staged}")


def find_cache_dir() -> Path | None:
    base = Path("/kaggle/input")
    if base.exists():
        for f in base.rglob("ptbxl_raw_f16.npy"):
            if (f.parent / "ptbxl_filt_f16.npy").exists():
                print(f"Reusing signal cache from input: {f.parent}")
                return f.parent
    return None


def aucs_of(y: dict, pred: dict) -> dict:
    out = {t: float(P.safe_macro_auc(y[t], pred[t])) for t in P.TASKS}
    out["average"] = float(np.mean([out[t] for t in P.TASKS]))
    return out


def classify(clf, x12: np.ndarray, batch: int = 32) -> dict:
    parts = {t: [] for t in P.TASKS}
    for i in range(0, len(x12), batch):
        o = clf(tf.constant(x12[i:i + batch]), training=False)
        for t in P.TASKS:
            parts[t].append(o[t].numpy())
    return {t: np.concatenate(v) for t, v in parts.items()}


def assembled(data, cfg_name: str, df, rec_model) -> np.ndarray:
    cfg = P.RECON_CFGS[cfg_name]
    input_idx = P.LIMB_IDX + cfg["obs_chest_idx"]
    ds = data.make_dataset(df, apply_filter=True, input_idx=input_idx,
                           target_idx=cfg["rec_chest_idx"],
                           norm_mu=data.mu_rec, norm_std=data.std_rec,
                           for_reconstruction=True)
    x_ins, preds = [], []
    for xb, _ in ds:
        x_ins.append(xb.numpy())
        preds.append(rec_model(xb, training=False).numpy())
    x12 = P.assemble_12lead_np(np.concatenate(x_ins),
                               np.concatenate(preds), cfg, data)
    del x_ins, preds
    gc.collect()
    return x12


def labels(data, df) -> dict:
    return {t: data.mlbs[t].transform(df[c]).astype(np.float32)
            for t, c in zip(P.TASKS, P.COLS)}


def finetune_arm_b(data, out: Path, cfg_name: str, rec_sa, seed: int):
    """Arm B: fresh classifier copy (this seed's 12-lead weights),
    fine-tuned on frozen standalone reconstructions. TCN not in graph."""
    wpath = out / f"clf_finetuned_{cfg_name}.weights.h5"
    tf.keras.mixed_precision.set_global_policy("float32")
    reseed(seed)
    clf = P.build_resnet1d_classifier(12, data.task_classes)
    if wpath.exists():
        clf.load_weights(str(wpath))
        print(f"  Arm B {cfg_name}: loaded cached weights.")
        return clf, {}
    clf.load_weights(str(out / "clf_resnet_12lead.weights.h5"))
    clf.compile(optimizer=Adam(5e-5),
                loss={t: P.focal_bce(smoothing=0.05) for t in P.TASKS})
    x_tr = assembled(data, cfg_name, data.rec_train_df, rec_sa)
    x_va = assembled(data, cfg_name, data.val_df, rec_sa)
    y_tr, y_va = labels(data, data.rec_train_df), labels(data, data.val_df)
    ds_tr = (tf.data.Dataset.from_tensor_slices(
        (x_tr, {t: y_tr[t] for t in P.TASKS}))
        .shuffle(len(x_tr), seed=seed, reshuffle_each_iteration=True)
        .batch(8, drop_remainder=True).prefetch(tf.data.AUTOTUNE))
    ds_va = (tf.data.Dataset.from_tensor_slices(
        (x_va, {t: y_va[t] for t in P.TASKS}))
        .batch(8).prefetch(tf.data.AUTOTUNE))
    hist = clf.fit(ds_tr, validation_data=ds_va, epochs=30,
                   callbacks=[P.SkipNanEarlyStopping(patience=7),
                              P.EpochTimer(f"B {cfg_name}", 30)],
                   verbose=1)
    history = {k: [float(v) for v in vals]
               for k, vals in hist.history.items()}
    del x_tr, x_va
    gc.collect()
    P.save_and_backup(clf, wpath, out)
    return clf, history


def checkpoint_zip(out: Path, seed: int) -> None:
    try:
        shutil.make_archive(
            str(out.parent / f"multi_seed_seed{seed}_checkpoint"),
            "zip", str(out))
        print(f"  Checkpoint zip updated: "
              f"multi_seed_seed{seed}_checkpoint.zip")
    except Exception as exc:
        print(f"  (checkpoint zip skipped: {exc})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=SEEDS)
    ap.add_argument("--configs", nargs="+", default=CONFIGS,
                    choices=CONFIGS)
    ap.add_argument("--debug", action="store_true",
                    help="tiny smoke run, few epochs")
    args = ap.parse_args()
    seed = args.seed
    t_start = time.time()

    P.setup(seed=seed)
    out = (Path(f"/kaggle/working/multi_seed_seed{seed}_outputs")
           if Path("/kaggle/working").exists()
           else Path(f"multi_seed_seed{seed}_outputs"))
    out.mkdir(parents=True, exist_ok=True)
    stage_resume(out, seed)

    ptbxl_root = P.find_ptbxl_root(None)
    print("PTB-XL:", ptbxl_root)
    data = P.ECGData(ptbxl_root, debug=args.debug,
                     cache_dir=find_cache_dir())
    ep_clf = 2 if args.debug else 30
    ep_rec = 2 if args.debug else 20
    ep_joint = 2 if args.debug else 30

    summary = load_json(out / f"seed{seed}_summary.json")
    summary.update({
        "seed": seed,
        "protocol": {
            "independent_per_seed": "classifier + TCNs + arms B/C all "
                "trained from scratch under this seed; no weights "
                "shared across seeds",
            "within_seed_sharing": "arms A/B/C share this seed's "
                "standalone TCN; B/C warm-start from this seed's "
                "12-lead classifier",
            "seed_variation": "initialisation, data order, dropout, "
                "augmentation; preprocessing/norm stats fixed",
            "splits": "clf folds1-8, rec/joint/B folds7-8, val fold9, "
                      "test fold10 (2198)",
            "arm_B": "Adam 5e-5, <=30ep, patience7, focal BCE, "
                     "no augmentation, TCN frozen",
            "arm_C": "joint lambda 0.3 MSE + 0.7 focal, Adam 5e-5, "
                     "<=30ep, patience7, no augmentation",
        },
        "configs": summary.get("configs", {}),
    })

    # --- 1. Classifier (independent init under this seed) ---
    print(f"\n=== Seed {seed}: ResNet1D 12-lead classifier ===")
    reseed(seed)
    clf12, hist = P.train_classifier(data, out, epochs=ep_clf)
    if hist:
        summary["classifier_history"] = hist
    pred12 = P.predict_classifier(clf12, data)
    summary["clf_12lead_recorded_auc"] = aucs_of(data.Y_te, pred12)
    print("Recorded 12-lead AUC:", summary["clf_12lead_recorded_auc"])
    save_json(out / f"seed{seed}_summary.json", summary)
    checkpoint_zip(out, seed)
    del clf12
    gc.collect()

    # --- PTB pretraining signals (shared across configs, this seed) ---
    x_ptb_n = None
    ptb_dir = P.find_ptb_dir(None)
    if ptb_dir is not None and not args.debug:
        raw = P.load_ptb_signals(ptb_dir)
        if raw is not None:
            filt = np.stack([P.butter_highpass(raw[i])
                             for i in range(len(raw))])
            x_ptb_n = (filt - data.mu_rec) / data.std_rec
            del raw, filt
            print(f"PTB Diagnostic: {len(x_ptb_n)} records")

    patient_ids = (data.test_df["patient_id"].astype(str).to_numpy()
                   if "patient_id" in data.test_df
                   else np.array([""] * len(data.test_df)))

    # --- 2. Per config: TCN -> A -> B -> C, checkpoint each ---
    for idx, cfg_name in enumerate(args.configs):
        cfg = P.RECON_CFGS[cfg_name]
        cfg_json = out / f"seed{seed}_{cfg_name}.json"
        if cfg_name in summary["configs"] and cfg_json.exists() and \
                (out / f"predictions_{cfg_name}.npz").exists():
            print(f"\n[{cfg_name}] already complete, skipping")
            continue
        t_cfg = time.time()
        print(f"\n=== Seed {seed} {cfg_name}: TCN / A / B / C ===")

        reseed(seed * 100 + idx)
        rec_sa, hist_rec = P.train_reconstructor(
            data, out, cfg_name, cfg, x_ptb_n, epochs=ep_rec)
        m_sa = P.recon_metrics(rec_sa, data, cfg)
        print(f"  Standalone R2={m_sa['mean']['R2']:.3f} "
              f"RMSE={m_sa['mean']['RMSE']:.3f}")

        # Arm A: unchanged classifier on standalone reconstructions
        x12_te = assembled(data, cfg_name, data.test_df, rec_sa)
        tf.keras.mixed_precision.set_global_policy("float32")
        clf_a = P.build_resnet1d_classifier(12, data.task_classes)
        clf_a.load_weights(str(out / "clf_resnet_12lead.weights.h5"))
        pred_a = classify(clf_a, x12_te)
        auc_a = aucs_of(data.Y_te, pred_a)
        print(f"  A unchanged AUC avg={auc_a['average']:.3f}")
        del clf_a
        gc.collect()

        # Arm B: fine-tuned classifier, frozen TCN (reseeded = arm C)
        clf_b, hist_b = finetune_arm_b(data, out, cfg_name, rec_sa,
                                       seed * 100 + 50 + idx)
        pred_b = classify(clf_b, x12_te)
        auc_b = aucs_of(data.Y_te, pred_b)
        print(f"  B fine-tuned AUC avg={auc_b['average']:.3f}")
        del clf_b, x12_te, rec_sa
        gc.collect()

        # Arm C: joint, warm-started from this seed's weights
        reseed(seed * 100 + 50 + idx)
        models, hist_joint = P.train_joint(data, out, cfg_name, cfg,
                                           epochs=ep_joint)
        m_j = P.recon_metrics(models["rec"], data, cfg)
        clf_eval = P.joint_classification(models["rec"], models["clf"],
                                          data, cfg, m_j["_x_in"],
                                          m_j["_pred"])
        pred_c = clf_eval["pred"]
        auc_c = aucs_of(data.Y_te, pred_c)
        print(f"  C joint R2={m_j['mean']['R2']:.3f} "
              f"AUC avg={auc_c['average']:.3f}")
        del models
        gc.collect()

        np.savez_compressed(
            out / f"predictions_{cfg_name}.npz",
            ecg_ids=np.array([str(i) for i in data.test_df.index]),
            patient_ids=patient_ids,
            **{f"y_{t}": data.Y_te[t] for t in P.TASKS},
            **{f"{arm}_{t}": p[t] for arm, p in
               (("A", pred_a), ("B", pred_b), ("C", pred_c))
               for t in P.TASKS})
        result = {
            "seed": seed, "config": cfg_name,
            "n_test": int(len(data.test_df)),
            "recon_standalone": {k: m_sa[k]
                                 for k in ("per_lead", "mean")},
            "recon_joint": {k: m_j[k] for k in ("per_lead", "mean")},
            "A_separate_unchanged_auc": auc_a,
            "B_separate_finetuned_auc": auc_b,
            "C_joint_auc": auc_c,
            "deltas_average_auc": {
                "C_minus_B": auc_c["average"] - auc_b["average"],
                "C_minus_A": auc_c["average"] - auc_a["average"],
                "B_minus_A": auc_b["average"] - auc_a["average"]},
            "histories": {"tcn": hist_rec, "B": hist_b,
                          "joint": hist_joint},
            "runtime_s": time.time() - t_cfg,
        }
        save_json(cfg_json, result)
        summary["configs"][cfg_name] = {
            k: result[k] for k in
            ("recon_standalone", "recon_joint",
             "A_separate_unchanged_auc", "B_separate_finetuned_auc",
             "C_joint_auc", "deltas_average_auc", "runtime_s")}
        summary["total_runtime_s"] = time.time() - t_start
        save_json(out / f"seed{seed}_summary.json", summary)
        checkpoint_zip(out, seed)
        print(f"[{cfg_name}] done in {(time.time()-t_cfg)/3600:.2f} h; "
              f"C-B avg AUC {result['deltas_average_auc']['C_minus_B']:+.4f}")

    print(f"\nSEED {seed} DONE in {(time.time()-t_start)/3600:.2f} h. "
          f"Download multi_seed_seed{seed}_checkpoint.zip from Output.")


if __name__ == "__main__":
    main()
