#!/usr/bin/env python3
"""Joint vs separate training: the missing classification comparison.

Question: does JOINT end-to-end training (classification gradient into
the TCN reconstructor) beat SEPARATE training on classification?

Arms (per lead config; 5-lead primary, 3/4-lead included, cheap):
  A  separate, unchanged classifier:
     standalone TCN (tcn_rec_<cfg> weights) reconstructs missing chest
     leads -> assembled 12-lead -> UNCHANGED 12-lead ResNet1D
     (clf_resnet_12lead weights, never exposed to reconstructions).
  B  separate, classifier fine-tuned on reconstructions:
     copy of the 12-lead classifier fine-tuned on standalone-TCN
     reconstructions of folds 7-8 (same data budget as joint training),
     early stopping on fold-9 reconstructions, TCN FROZEN (reconstructions
     precomputed once; no gradient reaches the TCN).
  C  joint (reference + recomputed predictions for paired tests):
     joint_tcn_<cfg> + joint_clf_<cfg> weights; AUCs cross-checked
     against the rerun results.json values embedded below.

Fairness choices for arm B (documented in output JSON):
  * Same warm start as joint classifier (clf_resnet_12lead).
  * Same training records as joint (folds 7-8, n=4349), same validation
    fold (9) for early stopping, test fold 10 untouched (n=2198).
  * Same optimiser/lr as joint training: Adam lr 5e-5, batch 8,
    max 30 epochs, early-stopping patience 7 (joint used patience 7 on
    combined val loss; B uses patience 7 on focal classification val
    loss -- the only unavoidable difference, since B has no recon loss).
  * Same focal BCE (gamma 2.0, alpha 0.25, label smoothing 0.05),
    summed over the three tasks via per-task losses.
  * No augmentation, matching joint training (make_joint_dataset has
    none). The original 12-lead classifier training used augmentation,
    but joint fine-tuning did not, so B does not either.
  * Seed 42 (P.setup), float32 classifier policy as in joint reload.
  The ONLY intended difference B vs C: in C the classification loss
  also updates the TCN (plus 0.3*MSE recon term); in B it cannot.

Statistics: paired record-level bootstrap (1000 resamples, seed 123,
same resamples for all arms) of macro-AUC differences C-A, C-B, B-A
per task and for the 3-task average, using strengthening.py's
vectorised Mann-Whitney bootstrap. Caveat (same as strengthening):
rare form/rhythm classes (<=3 positives) make some resamples lack a
class; those classes then contribute AUC from degenerate counts --
treat form/rhythm intervals cautiously, diagnostic/average are the
primary readout. Record-level, not patient-cluster.

Outputs (joint_vs_separate_outputs/):
  joint_vs_separate.json   all AUCs, deltas, bootstrap CIs, protocol
  predictions_<cfg>.npz    y_true + A/B/C probabilities per task,
                           test ecg_ids (for DeLong / re-analysis)
  clf_finetuned_<cfg>.weights.h5   arm-B classifier weights
  table_joint_vs_separate.tex      manuscript-ready table
Checkpointed: finished configs (json entry + npz present) are skipped
on rerun. Requires ECG leads and patients dataset + ECG_TEST output
(10 weights) attached, GPU T4 x2. Chapman not needed.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

for _p in (Path(__file__).resolve().parent,
           Path(__file__).resolve().parent.parent / "src",
           Path(__file__).resolve().parent.parent / "experiments",
           Path("/kaggle/working")):
    if (_p / "ecg_pipeline.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ecg_pipeline as P  # noqa: E402
import strengthening as S  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402

CONFIGS = ["5-lead", "3-lead", "4-lead"]  # 5-lead primary, run first
BOOT_N = 1000
BOOT_SEED = 123
FINETUNE = dict(lr=5e-5, epochs=30, patience=7, batch=8, seed=42,
                augmentation="none (matches joint training)",
                loss="focal BCE gamma=2.0 alpha=0.25 smoothing=0.05, "
                     "per-task, summed by Keras loss aggregation")

# Rerun reference (results/rerun-2026-12-24/results.json, 24 Dec 2026).
RERUN_JOINT_AUC = {
    "3-lead": {"diagnostic": 0.9125031800073635,
               "form": 0.8419020196273892,
               "rhythm": 0.9319244268969825},
    "4-lead": {"diagnostic": 0.913466397131495,
               "form": 0.7937213757950176,
               "rhythm": 0.9364377638683945},
    "5-lead": {"diagnostic": 0.9175167009223346,
               "form": 0.8436306638932591,
               "rhythm": 0.9386059886462562},
}
RERUN_CLF12_AUC = {"diagnostic": 0.9048533005330516,
                   "form": 0.8283588872497996,
                   "rhythm": 0.9222908657791126}


def default_out() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/joint_vs_separate_outputs")
    return Path("joint_vs_separate_outputs")


def aucs_of(y: dict, pred: dict) -> dict:
    out = {t: float(P.safe_macro_auc(y[t], pred[t])) for t in P.TASKS}
    out["average"] = float(np.mean([out[t] for t in P.TASKS]))
    return out


def classify(clf, x12: np.ndarray, batch: int = 32) -> dict:
    parts = {t: [] for t in P.TASKS}
    for i in range(0, len(x12), batch):
        out = clf(tf.constant(x12[i:i + batch]), training=False)
        for t in P.TASKS:
            parts[t].append(out[t].numpy())
    return {t: np.concatenate(v) for t, v in parts.items()}


def assembled(ctx: S.Context, cfg_name: str, df, rec_model) -> np.ndarray:
    """Standalone-TCN reconstructions of df assembled to 12-lead in
    classifier normalisation space. Returns float32 (n, 5000, 12)."""
    cfg = P.RECON_CFGS[cfg_name]
    input_idx = P.LIMB_IDX + cfg["obs_chest_idx"]
    ds = ctx.data.make_dataset(df, apply_filter=True, input_idx=input_idx,
                               target_idx=cfg["rec_chest_idx"],
                               norm_mu=ctx.data.mu_rec,
                               norm_std=ctx.data.std_rec,
                               for_reconstruction=True)
    x_ins, preds = [], []
    for xb, _yb in ds:
        x_ins.append(xb.numpy())
        preds.append(rec_model(xb, training=False).numpy())
    x_in = np.concatenate(x_ins)
    pred = np.concatenate(preds)
    del x_ins, preds
    x12 = P.assemble_12lead_np(x_in, pred, cfg, ctx.data)
    del x_in, pred
    gc.collect()
    return x12


def labels(ctx: S.Context, df) -> dict:
    return {t: ctx.data.mlbs[t].transform(df[c]).astype(np.float32)
            for t, c in zip(P.TASKS, P.COLS)}


def load_clf12(ctx: S.Context):
    tf.keras.mixed_precision.set_global_policy("float32")
    clf = P.build_resnet1d_classifier(12, ctx.data.task_classes)
    clf.load_weights(str(ctx.weights["clf_resnet_12lead.weights.h5"]))
    return clf


def finetune_on_reconstructions(ctx: S.Context, cfg_name: str,
                                x_tr, y_tr, x_va, y_va):
    """Arm B: fresh copy of 12-lead classifier, fine-tuned on frozen
    standalone reconstructions. TCN is not part of this graph at all."""
    tf.keras.mixed_precision.set_global_policy("float32")
    tf.random.set_seed(FINETUNE["seed"])
    np.random.seed(FINETUNE["seed"])
    clf = load_clf12(ctx)  # same warm start as joint classifier
    clf.compile(optimizer=Adam(FINETUNE["lr"]),
                loss={t: P.focal_bce(smoothing=0.05) for t in P.TASKS})
    ds_tr = (tf.data.Dataset.from_tensor_slices(
        (x_tr, {t: y_tr[t] for t in P.TASKS}))
        .shuffle(len(x_tr), seed=FINETUNE["seed"],
                 reshuffle_each_iteration=True)
        .batch(FINETUNE["batch"], drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE))
    ds_va = (tf.data.Dataset.from_tensor_slices(
        (x_va, {t: y_va[t] for t in P.TASKS}))
        .batch(FINETUNE["batch"]).prefetch(tf.data.AUTOTUNE))
    hist = clf.fit(ds_tr, validation_data=ds_va,
                   epochs=FINETUNE["epochs"],
                   callbacks=[P.SkipNanEarlyStopping(
                       patience=FINETUNE["patience"]),
                       P.EpochTimer(f"B finetune {cfg_name}",
                                    FINETUNE["epochs"])],
                   verbose=1)
    history = {k: [float(v) for v in vals]
               for k, vals in hist.history.items()}
    return clf, history


def paired_bootstrap(y: dict, preds: dict) -> dict:
    """preds: arm -> {task: prob}. Same resamples for every arm."""
    n = len(next(iter(y.values())))
    boot_idx = S.bootstrap_indices(n, BOOT_N, BOOT_SEED)
    counts = np.zeros((BOOT_N, n), dtype=np.float64)
    for b in range(BOOT_N):
        counts[b] = np.bincount(boot_idx[b], minlength=n)
    # Per arm/task bootstrap macro-AUC arrays.
    boots = {}
    for arm, pred in preds.items():
        boots[arm] = {}
        task_boots = []
        for task in P.TASKS:
            class_boots = [S._auc_from_counts(counts, y[task][:, j],
                                              pred[task][:, j])
                           for j in range(y[task].shape[1])
                           if 0 < y[task][:, j].sum() < n]
            boots[arm][task] = np.mean(np.stack(class_boots, axis=1),
                                       axis=1)
            task_boots.append(boots[arm][task])
        boots[arm]["average"] = np.mean(np.stack(task_boots, axis=1),
                                        axis=1)
    out = {}
    for hi, lo in (("C_joint", "A_separate_unchanged"),
                   ("C_joint", "B_separate_finetuned"),
                   ("B_separate_finetuned", "A_separate_unchanged")):
        key = f"{hi}_minus_{lo}"
        out[key] = {}
        for task in (*P.TASKS, "average"):
            diff = boots[hi][task] - boots[lo][task]
            out[key][task] = {
                "ci95": [float(np.percentile(diff, 2.5)),
                         float(np.percentile(diff, 97.5))],
                "boot_sd": float(diff.std()),
                "frac_boot_diff_gt_0": float(np.mean(diff > 0)),
            }
    return out


def run_config(ctx: S.Context, cfg_name: str, out: Path) -> dict:
    t0 = time.time()
    data = ctx.data
    print(f"\n=== {cfg_name}: A (unchanged clf) / B (fine-tuned clf) / "
          f"C (joint) ===")
    rec_sa = ctx.standalone_rec(cfg_name)

    # --- Test reconstructions once, shared by A and B -----------------
    x12_te = assembled(ctx, cfg_name, data.test_df, rec_sa)
    assert len(x12_te) == len(data.test_df), (len(x12_te),
                                              len(data.test_df))
    y_te = data.Y_te

    clf12 = load_clf12(ctx)
    pred_a = classify(clf12, x12_te)
    auc_a = aucs_of(y_te, pred_a)
    print(f"A separate-unchanged AUC: {auc_a}")

    # --- B: fine-tune copy on folds 7-8 reconstructions ---------------
    x12_tr = assembled(ctx, cfg_name, data.rec_train_df, rec_sa)
    x12_va = assembled(ctx, cfg_name, data.val_df, rec_sa)
    clf_b, hist_b = finetune_on_reconstructions(
        ctx, cfg_name, x12_tr, labels(ctx, data.rec_train_df),
        x12_va, labels(ctx, data.val_df))
    del x12_tr, x12_va
    gc.collect()
    wpath_b = out / f"clf_finetuned_{cfg_name}.weights.h5"
    clf_b.save_weights(str(wpath_b))
    pred_b = classify(clf_b, x12_te)
    auc_b = aucs_of(y_te, pred_b)
    print(f"B separate-finetuned AUC: {auc_b} "
          f"(epochs run: {len(hist_b.get('loss', []))})")
    del x12_te, clf_b, clf12
    gc.collect()

    # --- C: joint predictions recomputed for paired tests -------------
    joint = ctx.joint_predictions(cfg_name)
    pred_c = joint["clf_pred"]
    auc_c = aucs_of(y_te, pred_c)
    ref = dict(RERUN_JOINT_AUC[cfg_name])
    ref["average"] = float(np.mean([ref[t] for t in P.TASKS]))
    print(f"C joint AUC (recomputed): {auc_c}\n"
          f"C joint AUC (rerun json): {ref}")

    preds = {"A_separate_unchanged": pred_a,
             "B_separate_finetuned": pred_b,
             "C_joint": pred_c}
    deltas = {}
    for hi, lo in (("C_joint", "A_separate_unchanged"),
                   ("C_joint", "B_separate_finetuned"),
                   ("B_separate_finetuned", "A_separate_unchanged")):
        auc_hi = {"A_separate_unchanged": auc_a,
                  "B_separate_finetuned": auc_b, "C_joint": auc_c}[hi]
        auc_lo = {"A_separate_unchanged": auc_a,
                  "B_separate_finetuned": auc_b, "C_joint": auc_c}[lo]
        deltas[f"{hi}_minus_{lo}"] = {
            t: auc_hi[t] - auc_lo[t] for t in (*P.TASKS, "average")}
    boot = paired_bootstrap(y_te, preds)

    np.savez_compressed(
        out / f"predictions_{cfg_name}.npz",
        ecg_ids=np.array([str(i) for i in data.test_df.index]),
        **{f"y_{t}": y_te[t] for t in P.TASKS},
        **{f"{arm}_{t}": preds[arm][t]
           for arm in preds for t in P.TASKS})
    result = {
        "config": cfg_name,
        "n_test": int(len(data.test_df)),
        "n_train_folds78": int(len(data.rec_train_df)),
        "n_val_fold9": int(len(data.val_df)),
        "A_separate_unchanged": auc_a,
        "B_separate_finetuned": auc_b,
        "C_joint_recomputed": auc_c,
        "C_joint_rerun_reference": ref,
        "clf12_recorded_reference": {
            **RERUN_CLF12_AUC,
            "average": float(np.mean(list(RERUN_CLF12_AUC.values())))},
        "deltas": deltas,
        "paired_bootstrap": boot,
        "B_history": hist_b,
        "B_weights_file": wpath_b.name,
        "runtime_s": time.time() - t0,
    }
    print(f"[{cfg_name}] deltas avg AUC: "
          f"C-A={deltas['C_joint_minus_A_separate_unchanged']['average']:+.4f} "
          f"C-B={deltas['C_joint_minus_B_separate_finetuned']['average']:+.4f} "
          f"B-A={deltas['B_separate_finetuned_minus_A_separate_unchanged']['average']:+.4f}")
    return result


def latex_table(results: dict) -> str:
    rows = []
    names = {"A_separate_unchanged": "Separate, unchanged classifier",
             "B_separate_finetuned": "Separate, classifier fine-tuned",
             "C_joint_recomputed": "Joint (end-to-end)"}
    for cfg_name in CONFIGS:
        if cfg_name not in results:
            continue
        r = results[cfg_name]
        for arm, label in names.items():
            a = r[arm]
            rows.append(
                f"{cfg_name} & {label} & {a['diagnostic']:.3f} & "
                f"{a['form']:.3f} & {a['rhythm']:.3f} & "
                f"{a['average']:.3f}\\\\")
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()
    return ("\\begin{table}[t]\n"
            "\\caption{Joint versus separate training: macro AUC on "
            "PTB-XL fold 10 (2,198 records). Separate arms use "
            "stand-alone TCN reconstructions; the fine-tuned arm adapts "
            "only the classifier on folds 7--8 reconstructions with the "
            "TCN frozen.}\n"
            "\\label{tab:joint-vs-separate}\n\\centering\\small\n"
            "\\begin{tabular}{llcccc}\n\\toprule\n"
            "Config. & Training & Diag. & Form & Rhythm & Avg.\\\\\n"
            "\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=CONFIGS,
                    choices=list(P.RECON_CFGS))
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    out = default_out()
    out.mkdir(parents=True, exist_ok=True)
    ctx = S.Context(out, debug=args.debug)
    payload = S.load_json(out / "joint_vs_separate.json")
    payload.setdefault("protocol", {
        "question": "Does joint training beat separate training on "
                    "classification, incl. a classifier fine-tuned on "
                    "frozen reconstructions?",
        "finetune_B": FINETUNE,
        "bootstrap": f"paired record-level, {BOOT_N} resamples, "
                     f"seed {BOOT_SEED}; rare-class caveat for "
                     "form/rhythm",
        "single_seed": True,
    })
    results = payload.setdefault("results", {})
    for cfg_name in args.configs:
        if (cfg_name in results
                and (out / f"predictions_{cfg_name}.npz").exists()):
            print(f"[{cfg_name}] already done, skipping")
            continue
        results[cfg_name] = run_config(ctx, cfg_name, out)
        S.save_json(out / "joint_vs_separate.json", payload)
        (out / "table_joint_vs_separate.tex").write_text(
            latex_table(results))
        S.zip_dir(out, out.parent / "joint_vs_separate_outputs.zip")
    print("\nDONE. Download joint_vs_separate_outputs.zip from Output.")


if __name__ == "__main__":
    main()
