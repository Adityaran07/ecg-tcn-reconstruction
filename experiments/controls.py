#!/usr/bin/env python3
"""Reviewer controls for the ECG reconstruction paper: ONE seed per run.

Why these controls exist
------------------------
Arm B (classifier fine-tuned on frozen reconstructions, folds 7-8) beat
arm A (unchanged classifier) mainly at seed 42. Two confounds were not
excluded: (i) B simply received extra training on folds 7-8, and
(ii) reconstruction itself may be unnecessary. This script adds, per
seed and per configuration, using that seed's own standalone TCN and
12-lead classifier checkpoints (no cross-seed weight sharing):

  D  recorded-ECG fine-tune control. A fresh copy of the seed's 12-lead
     classifier fine-tuned on RECORDED 12-lead ECGs from folds 7-8 with
     the exact arm-B protocol (Adam 5e-5, batch 8, <=30 epochs,
     patience 7 on fold 9, focal BCE gamma=2/alpha=0.25/smoothing
     0.05, no augmentation). Evaluated on recorded test ECGs and on
     each configuration's standalone reconstructions. B-D on identical
     reconstructed inputs isolates reconstruction-specific adaptation
     from generic extra training.
  E  direct reduced-lead classifier. Same ResNet1D trunk, input =
     six limb leads + kept chest leads only (9/10/9 channels), taken
     from the same assembled arrays arm B sees. Default
     --direct-mode matched: warm-started from the seed's 12-lead
     classifier with the stem kernel sliced to the kept input channels
     (all other weights copied), then fine-tuned on folds 7-8 with the
     exact arm-B protocol -- a matched-budget direct baseline.
     --direct-mode scratch instead trains from random init on folds
     1-8 with the original classifier protocol (Adam 1e-3, patience
     5, augmentation); stronger but ~3-6 h/seed, run one seed/config
     at a time. The mode is recorded in every output JSON; do not mix
     modes in one table.
  Z  zero-filled missing leads. Unchanged 12-lead classifier on
     recorded limb+kept chest leads with reconstructed chest leads
     replaced by exactly 0 in classifier normalisation space
     (the training mean). Inference only.

Arms A and B are recomputed from staged checkpoints so all five arms
share identical test records and predictions can be paired-bootstrapped
later (predictions NPZ includes patient IDs). Primary endpoint is
diagnostic macro AUC; the three-task average is secondary because
form/rhythm contain classes with <=3 positive test records.

Attach on Kaggle: `ECG leads and patients` dataset + that seed's
multi-seed notebook output (seed 42: ECG_TEST + ECG_JOINT_VS_SEPARATE
outputs, which hold the seed-42 checkpoints). GPU T4 x2.
Estimate (matched mode): 4 fine-tunes on folds 7-8 (D + E x3) plus
inference, roughly 1-2.5 GPU-h per seed; five seeds fit the free
30 h/week quota running two notebooks in parallel.

Checkpoint/resume: weights, per-config JSON and predictions NPZ are
written after every stage and zipped to
controls_seed<SEED>_checkpoint.zip. Rerunning skips finished stages;
attach the previous version's output to resume in a new session.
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
# checkpoints needed from the seed's earlier runs
BASE_WEIGHTS = ["clf_resnet_12lead.weights.h5"] + \
    [f"tcn_rec_{c}.weights.h5" for c in CONFIGS] + \
    [f"clf_finetuned_{c}.weights.h5" for c in CONFIGS]


def reseed(seed: int) -> None:
    tf.random.set_seed(seed)
    np.random.seed(seed % (2 ** 32))


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def stage_inputs(out: Path, seed: int) -> None:
    """Stage this seed's base checkpoints + any previous controls
    checkpoint from attached Kaggle inputs. Seed-matching paths win;
    for seed 42 (checkpoints live in ECG_TEST / ECG_JOINT_VS_SEPARATE
    outputs, whose paths carry no seed tag) untagged matches are
    accepted. Ambiguous untagged matches for other seeds are refused
    rather than silently mixing seeds."""
    base = Path("/kaggle/input")
    if not base.exists():
        return
    wanted = set(BASE_WEIGHTS)
    found: dict[str, list[Path]] = {}
    for f in base.rglob("*.weights.h5"):
        if f.name in wanted or f.name.startswith(
                ("clf_recorded_ft", "clf_direct_")):
            found.setdefault(f.name, []).append(f)
    for name, paths in sorted(found.items()):
        dest = out / name
        if dest.exists():
            continue
        tagged = [p for p in paths
                  if any(f"seed{seed}" in part for part in p.parts)]
        if tagged:
            src = tagged[0]
        elif seed == 42:
            src = paths[0]
        elif name.startswith(("clf_recorded_ft", "clf_direct_")):
            continue  # another seed's controls; never stage
        else:
            print(f"WARNING: {name} found only in untagged paths "
                  f"{[str(p) for p in paths]}; not staging for seed "
                  f"{seed}. Attach that seed's multi-seed output.")
            continue
        shutil.copy2(src, dest)
        print(f"Staged {name} <- {src}")
    for f in base.rglob(f"controls_seed{seed}_*.json"):
        if not (out / f.name).exists():
            shutil.copy2(f, out / f.name)
            print(f"Staged {f.name}")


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


def classify(clf, x: np.ndarray, batch: int = 32) -> dict:
    parts = {t: [] for t in P.TASKS}
    for i in range(0, len(x), batch):
        o = clf(tf.constant(x[i:i + batch]), training=False)
        for t in P.TASKS:
            parts[t].append(o[t].numpy())
    return {t: np.concatenate(v) for t, v in parts.items()}


def labels(data, df) -> dict:
    return {t: data.mlbs[t].transform(df[c]).astype(np.float32)
            for t, c in zip(P.TASKS, P.COLS)}


def assembled(data, cfg_name: str, df, rec_model) -> np.ndarray:
    """Standalone-TCN assembled 12-lead array in classifier space
    (identical construction to multi_seed.py arm A/B inputs)."""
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


def recorded(data, df) -> np.ndarray:
    """Recorded 12-lead array in classifier space (raw, mu_clf/std_clf,
    exactly as the original classifier training saw it)."""
    ds = data.make_dataset(df, norm_mu=data.mu_clf,
                           norm_std=data.std_clf)
    return np.concatenate([xb.numpy() for xb, _ in ds])


def fit_b_protocol(clf, x_tr, y_tr, x_va, y_va, seed: int,
                   label: str, epochs: int = 30) -> dict:
    """Exact arm-B fine-tuning protocol."""
    reseed(seed)
    clf.compile(optimizer=Adam(5e-5),
                loss={t: P.focal_bce(smoothing=0.05) for t in P.TASKS})
    ds_tr = (tf.data.Dataset.from_tensor_slices(
        (x_tr, {t: y_tr[t] for t in P.TASKS}))
        .shuffle(len(x_tr), seed=seed, reshuffle_each_iteration=True)
        .batch(8, drop_remainder=True).prefetch(tf.data.AUTOTUNE))
    ds_va = (tf.data.Dataset.from_tensor_slices(
        (x_va, {t: y_va[t] for t in P.TASKS}))
        .batch(8).prefetch(tf.data.AUTOTUNE))
    hist = clf.fit(ds_tr, validation_data=ds_va, epochs=epochs,
                   callbacks=[P.SkipNanEarlyStopping(patience=7),
                              P.EpochTimer(label, epochs)],
                   verbose=1)
    return {k: [float(v) for v in vals]
            for k, vals in hist.history.items()}


def load_clf(data, wpath: Path, n_leads: int = 12):
    tf.keras.mixed_precision.set_global_policy("float32")
    clf = P.build_resnet1d_classifier(n_leads, data.task_classes)
    clf.load_weights(str(wpath))
    return clf


def direct_warm_start(data, cfg_name: str, base_wpath: Path):
    """Direct reduced-lead classifier warm-started from the 12-lead
    classifier: stem Conv1D kernel sliced to kept input channels
    (limb + kept chest, in assembled-array order), every other weight
    copied unchanged."""
    cfg = P.RECON_CFGS[cfg_name]
    keep_idx = P.LIMB_IDX + cfg["obs_chest_idx"]
    tf.keras.mixed_precision.set_global_policy("float32")
    src = P.build_resnet1d_classifier(12, data.task_classes)
    src.load_weights(str(base_wpath))
    dst = P.build_resnet1d_classifier(len(keep_idx), data.task_classes)
    src_w, dst_w = src.get_weights(), dst.get_weights()
    assert len(src_w) == len(dst_w), "trunk layer count mismatch"
    new_w, sliced = [], 0
    for sw, dw in zip(src_w, dst_w):
        if sw.shape == dw.shape:
            new_w.append(sw)
        elif sw.ndim == 3 and sw.shape[0] == dw.shape[0] \
                and sw.shape[2] == dw.shape[2] \
                and sw.shape[1] == 12 and dw.shape[1] == len(keep_idx):
            new_w.append(sw[:, keep_idx, :].copy())
            sliced += 1
        else:
            raise RuntimeError(f"unexpected weight shape {sw.shape} "
                               f"vs {dw.shape}")
    assert sliced == 1, f"expected 1 sliced stem kernel, got {sliced}"
    dst.set_weights(new_w)
    del src
    gc.collect()
    return dst


def checkpoint_zip(out: Path, seed: int) -> None:
    try:
        shutil.make_archive(
            str(out.parent / f"controls_seed{seed}_checkpoint"),
            "zip", str(out))
        print(f"  Checkpoint zip updated: "
              f"controls_seed{seed}_checkpoint.zip")
    except Exception as exc:
        print(f"  (checkpoint zip skipped: {exc})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=SEEDS)
    ap.add_argument("--configs", nargs="+", default=CONFIGS,
                    choices=CONFIGS)
    ap.add_argument("--direct-mode", choices=["matched", "scratch"],
                    default="matched")
    ap.add_argument("--debug", action="store_true",
                    help="tiny smoke run, few epochs")
    args = ap.parse_args()
    seed, mode = args.seed, args.direct_mode
    t_start = time.time()

    P.setup(seed=seed)
    out = (Path(f"/kaggle/working/controls_seed{seed}_outputs")
           if Path("/kaggle/working").exists()
           else Path(f"controls_seed{seed}_outputs"))
    out.mkdir(parents=True, exist_ok=True)
    stage_inputs(out, seed)
    missing = [w for w in BASE_WEIGHTS if not (out / w).exists()]
    if missing:
        raise SystemExit(
            f"Missing base checkpoints {missing}. Attach seed {seed}'s "
            "multi-seed output (seed 42: ECG_TEST + "
            "ECG_JOINT_VS_SEPARATE outputs) and rerun.")

    data = P.ECGData(P.find_ptbxl_root(None), debug=args.debug,
                     cache_dir=find_cache_dir())
    ep = 2 if args.debug else 30
    summary_path = out / f"controls_seed{seed}_summary.json"
    summary = load_json(summary_path)
    summary.update({
        "seed": seed,
        "direct_mode": mode,
        "protocol": {
            "D_recorded_ft": "fresh copy of seed classifier fine-tuned "
                "on recorded folds7-8, exact arm-B protocol (Adam "
                "5e-5, batch8, <=30ep, patience7 fold9 recorded, "
                "focal BCE, no augmentation)",
            "E_direct": ("matched: stem-sliced warm start, folds7-8, "
                         "exact arm-B protocol" if mode == "matched"
                         else "scratch: folds1-8, Adam 1e-3, "
                              "patience5, augmentation, <=30ep"),
            "Z_zero_filled": "unchanged classifier, missing chest "
                "leads = 0 in classifier normalisation space",
            "primary_endpoint": "diagnostic macro AUC; average "
                "secondary (form/rhythm rare classes)",
            "splits": "train folds7-8 (D/E-matched), val fold9, "
                      "test fold10 (2198); fold10 evaluation only",
        },
        "configs": summary.get("configs", {}),
    })
    patient_ids = (data.test_df["patient_id"].astype(str).to_numpy()
                   if "patient_id" in data.test_df
                   else np.array([""] * len(data.test_df)))
    y_tr, y_va = labels(data, data.rec_train_df), labels(data, data.val_df)

    # --- D: recorded-ECG fine-tune (once per seed) ---
    d_wpath = out / "clf_recorded_ft.weights.h5"
    if d_wpath.exists() and "D_recorded_test_auc" in summary:
        print("D recorded-FT already complete, loading weights")
        clf_d = load_clf(data, d_wpath)
    else:
        print(f"\n=== Seed {seed} D: recorded-ECG fine-tune ===")
        clf_d = load_clf(data, out / "clf_resnet_12lead.weights.h5")
        hist_d = fit_b_protocol(
            clf_d, recorded(data, data.rec_train_df), y_tr,
            recorded(data, data.val_df), y_va,
            seed=seed * 100 + 50, label="D recorded-ft", epochs=ep)
        clf_d.save_weights(str(d_wpath))
        summary["D_history"] = hist_d
        summary["D_recorded_test_auc"] = aucs_of(
            data.Y_te, classify(clf_d, recorded(data, data.test_df)))
        print("D recorded test AUC:", summary["D_recorded_test_auc"])
        save_json(summary_path, summary)
        checkpoint_zip(out, seed)

    # --- Per config: A / B recompute, D on reconstructions, E, Z ---
    for idx, cfg_name in enumerate(args.configs):
        cfg = P.RECON_CFGS[cfg_name]
        keep_idx = P.LIMB_IDX + cfg["obs_chest_idx"]
        cfg_json = out / f"controls_seed{seed}_{cfg_name}.json"
        if cfg_name in summary["configs"] and cfg_json.exists() and \
                (out / f"controls_predictions_{cfg_name}.npz").exists():
            print(f"\n[{cfg_name}] already complete, skipping")
            continue
        t_cfg = time.time()
        print(f"\n=== Seed {seed} {cfg_name}: A/B/D/E/Z ===")
        tf.keras.mixed_precision.set_global_policy("float32")
        rec = P.build_tcn_reconstructor(cfg["n_in"], cfg["n_out"])
        rec.load_weights(str(out / f"tcn_rec_{cfg_name}.weights.h5"))
        x12_te = assembled(data, cfg_name, data.test_df, rec)

        clf_a = load_clf(data, out / "clf_resnet_12lead.weights.h5")
        pred_a = classify(clf_a, x12_te)
        # Z: same classifier, missing chest leads zero-filled
        x_z = x12_te.copy()
        x_z[:, :, cfg["rec_chest_idx"]] = 0.0
        pred_z = classify(clf_a, x_z)
        del clf_a, x_z
        gc.collect()

        clf_b = load_clf(data, out / f"clf_finetuned_{cfg_name}.weights.h5")
        pred_b = classify(clf_b, x12_te)
        del clf_b
        gc.collect()

        pred_d = classify(clf_d, x12_te)

        # E: direct reduced-lead classifier
        e_wpath = out / f"clf_direct_{cfg_name}_{mode}.weights.h5"
        hist_e = {}
        if e_wpath.exists():
            print(f"  E {cfg_name}: loaded cached weights")
            clf_e = load_clf(data, e_wpath, n_leads=len(keep_idx))
        elif mode == "matched":
            clf_e = direct_warm_start(
                data, cfg_name, out / "clf_resnet_12lead.weights.h5")
            x_tr = assembled(data, cfg_name, data.rec_train_df, rec)
            x_va = assembled(data, cfg_name, data.val_df, rec)
            hist_e = fit_b_protocol(
                clf_e, x_tr[:, :, keep_idx], y_tr,
                x_va[:, :, keep_idx], y_va,
                seed=seed * 100 + 50 + idx,
                label=f"E direct {cfg_name}", epochs=ep)
            del x_tr, x_va
            gc.collect()
            clf_e.save_weights(str(e_wpath))
        else:  # scratch: original classifier protocol, reduced input
            reseed(seed * 100 + idx)
            tf.keras.mixed_precision.set_global_policy("float32")
            clf_e = P.build_resnet1d_classifier(len(keep_idx),
                                                data.task_classes)
            clf_e.compile(
                optimizer=Adam(0.001),
                loss={t: P.focal_bce(smoothing=0.05) for t in P.TASKS})
            ds_tr = data.make_dataset(
                data.clf_train_df, apply_filter=True,
                input_idx=keep_idx, norm_mu=data.mu_rec,
                norm_std=data.std_rec, shuffle=True)
            ds_va = data.make_dataset(
                data.val_df, apply_filter=True, input_idx=keep_idx,
                norm_mu=data.mu_rec, norm_std=data.std_rec)
            hist = clf_e.fit(
                ds_tr, validation_data=ds_va, epochs=ep,
                callbacks=[P.SkipNanEarlyStopping(patience=5),
                           P.EpochTimer(f"E scratch {cfg_name}", ep)],
                verbose=1)
            hist_e = {k: [float(v) for v in vals]
                      for k, vals in hist.history.items()}
            clf_e.save_weights(str(e_wpath))
        pred_e = classify(clf_e, x12_te[:, :, keep_idx])
        del clf_e, rec, x12_te
        gc.collect()

        preds = {"A": pred_a, "B": pred_b, "D": pred_d,
                 "E": pred_e, "Z": pred_z}
        aucs = {arm: aucs_of(data.Y_te, p) for arm, p in preds.items()}
        deltas = {}
        for hi, lo in [("B", "A"), ("D", "A"), ("B", "D"),
                       ("B", "E"), ("B", "Z"), ("E", "Z")]:
            deltas[f"{hi}_minus_{lo}"] = {
                t: aucs[hi][t] - aucs[lo][t]
                for t in (*P.TASKS, "average")}
        np.savez_compressed(
            out / f"controls_predictions_{cfg_name}.npz",
            ecg_ids=np.array([str(i) for i in data.test_df.index]),
            patient_ids=patient_ids,
            **{f"y_{t}": data.Y_te[t] for t in P.TASKS},
            **{f"{arm}_{t}": p[t] for arm, p in preds.items()
               for t in P.TASKS})
        result = {
            "seed": seed, "config": cfg_name, "direct_mode": mode,
            "n_test": int(len(data.test_df)),
            "auc": aucs, "deltas": deltas,
            "E_history": hist_e,
            "runtime_s": time.time() - t_cfg,
        }
        save_json(cfg_json, result)
        summary["configs"][cfg_name] = {
            k: result[k] for k in ("auc", "deltas", "runtime_s")}
        summary["total_runtime_s"] = time.time() - t_start
        save_json(summary_path, summary)
        checkpoint_zip(out, seed)
        print(f"[{cfg_name}] diag AUC " + " ".join(
            f"{arm}={aucs[arm]['diagnostic']:.3f}" for arm in preds)
            + f" | B-D diag {deltas['B_minus_D']['diagnostic']:+.4f}"
            + f" avg {deltas['B_minus_D']['average']:+.4f}")

    print(f"\nSEED {seed} CONTROLS DONE in "
          f"{(time.time()-t_start)/3600:.2f} h. Download "
          f"controls_seed{seed}_checkpoint.zip from Output.")


if __name__ == "__main__":
    main()
