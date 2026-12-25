#!/usr/bin/env python3
"""Second-seed (123) 4-lead replication: is the joint form-AUC dip real?

Seed-42 finding (joint_vs_separate.json, PTB-XL fold 10, n=2198):
  B separate fine-tuned  form AUC 0.839, avg 0.895
  C joint end-to-end     form AUC 0.794, avg 0.881
  C-B form = -0.045, avg = -0.014. The dip is specific to joint
  training (B does not dip), so it is either a joint-training effect
  or a seed-42 run artefact. This script reruns BOTH arms at seed 123
  under the identical protocol; everything else is held fixed.

Arms (4-lead only, seed 123):
  C joint: warm-started from the SAME standalone TCN
     (tcn_rec_4-lead) + 12-lead classifier (clf_resnet_12lead)
     weights as seed 42, folds 7-8 train, fold 9 early stopping
     (combined val loss), lambda 0.3/0.7, Adam lr 5e-5, batch 8,
     max 30 epochs, patience 7, focal BCE gamma=2.0 alpha=0.25
     label smoothing 0.05, no augmentation. Seed 123 drives dropout
     and train-data shuffle order.
  B separate fine-tuned: fresh copy of the same 12-lead classifier
     fine-tuned on frozen standalone-TCN reconstructions, folds 7-8
     train, fold 9 early stopping (focal val loss), TCN frozen
     (reconstructions precomputed; TCN not in the graph), same
     lr/batch/epochs/patience/focal/no-augmentation, seed 123 for
     dropout and shuffle.

This is a PARTIAL seed replicate: warm-start weights are shared with
seed 42, so seed variation enters via dropout + data order only (a
full replicate would retrain TCN + classifier from scratch). Fold 10
is used only for final evaluation; no setting was chosen on it --
all settings are copied from the seed-42 protocol.

Statistics: paired record-level bootstrap (1000 resamples, seed 123,
same resampled records for both arms) of joint-minus-B macro-AUC
differences per task + average. This captures test-set sampling
noise only, not seed-to-seed variation; the seed comparison itself
(seed 42 vs 123 point estimates) addresses the latter, with n=2
seeds. Rare form/rhythm classes: treat those intervals cautiously.

Outputs (second_seed_4lead_outputs/):
  second_seed_4lead.json    protocol, seed-123 AUCs, seed-42
                            reference, deltas, bootstrap CIs,
                            histories, interpretation flags
  predictions_4lead_seed123.npz  y_true + B/C probabilities, ecg_ids
  joint_tcn_4-lead_seed123.weights.h5 / joint_clf_... / clf_B_...
  table_second_seed_4lead.tex
Checkpointed per arm (saved predictions + meta are reused on rerun).
Requires ECG leads and patients dataset + ECG_TEST output (weights)
attached, GPU T4 x2. Chapman not needed.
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
import joint_vs_separate as J  # noqa: E402
import tensorflow as tf  # noqa: E402

CFG = "4-lead"
SEED = 123
BOOT_N = 1000
BOOT_SEED = 123

# Seed-42 reference (results/joint-vs-separate-2026-12-24/
# joint_vs_separate.json, 4-lead, fold 10 n=2198).
SEED42 = {
    "B_separate_finetuned": {"diagnostic": 0.9167300420820323,
                             "form": 0.8389345562542775,
                             "rhythm": 0.9290999129843965,
                             "average": 0.8949215037735687},
    "C_joint": {"diagnostic": 0.913466397131495,
                "form": 0.7937213757950176,
                "rhythm": 0.9364377638683945,
                "average": 0.8812085122649691},
    "B_epochs_run": 14,
}


def default_out() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/second_seed_4lead_outputs")
    return Path("second_seed_4lead_outputs")


def paired_bootstrap_c_minus_b(y: dict, pred_c: dict,
                               pred_b: dict) -> dict:
    """Same resampled records for both arms (paired)."""
    n = len(next(iter(y.values())))
    boot_idx = S.bootstrap_indices(n, BOOT_N, BOOT_SEED)
    counts = np.zeros((BOOT_N, n), dtype=np.float64)
    for b in range(BOOT_N):
        counts[b] = np.bincount(boot_idx[b], minlength=n)
    boots = {}
    for arm, pred in (("C_joint", pred_c), ("B_separate_finetuned", pred_b)):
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
    for task in (*P.TASKS, "average"):
        diff = boots["C_joint"][task] - boots["B_separate_finetuned"][task]
        out[task] = {
            "ci95": [float(np.percentile(diff, 2.5)),
                     float(np.percentile(diff, 97.5))],
            "boot_sd": float(diff.std()),
            "frac_boot_diff_gt_0": float(np.mean(diff > 0)),
        }
    return out


def save_preds(path: Path, y: dict, preds: dict, ecg_ids) -> None:
    np.savez_compressed(
        path, ecg_ids=np.array([str(i) for i in ecg_ids]),
        **{f"y_{t}": y[t] for t in P.TASKS},
        **{f"{arm}_{t}": preds[arm][t] for arm in preds
           for t in P.TASKS})


def load_preds(path: Path, arms) -> dict:
    z = np.load(path)
    return {arm: {t: z[f"{arm}_{t}"] for t in P.TASKS} for arm in arms}


def run_joint_seed123(ctx: S.Context, out: Path, epochs: int):
    """Arm C at seed 123 via strengthening.train_joint_variant
    (lambda 0.3/0.7, warm start, folds 7-8, fold-9 early stop)."""
    sub = out / "joint_seed123"
    result = S.train_joint_variant(ctx, CFG, 0.3, 0.7, sub,
                                   epochs=epochs, seed=SEED)
    # Reload best weights and recompute test predictions for the
    # paired bootstrap (train_joint_variant returns AUCs only).
    cfg = P.RECON_CFGS[CFG]
    rec = P.build_tcn_reconstructor(cfg["n_in"], cfg["n_out"])
    rec.load_weights(str(sub / f"joint_tcn_{CFG}.weights.h5"))
    tf.keras.mixed_precision.set_global_policy("float32")
    clf = P.build_resnet1d_classifier(12, ctx.data.task_classes)
    clf.load_weights(str(sub / f"joint_clf_{CFG}.weights.h5"))
    metrics = P.recon_metrics(rec, ctx.data, cfg)
    clf_eval = P.joint_classification(rec, clf, ctx.data, cfg,
                                      metrics["_x_in"],
                                      metrics["_pred"])
    pred = clf_eval["pred"]
    auc = J.aucs_of(ctx.data.Y_te, pred)
    meta = {"epochs_run": result["epochs_run"],
            "best_val_loss": result["best_val_loss"],
            "recon_mean": result["recon_mean"],
            "history": result["history"],
            "weights": [f"joint_seed123/joint_tcn_{CFG}.weights.h5",
                        f"joint_seed123/joint_clf_{CFG}.weights.h5"]}
    del rec, clf
    gc.collect()
    return pred, auc, meta


def run_b_seed123(ctx: S.Context, out: Path):
    """Arm B at seed 123: joint_vs_separate fine-tune with seed
    overridden to 123 (dropout + shuffle), TCN frozen."""
    J.FINETUNE = dict(J.FINETUNE, seed=SEED)
    rec_sa = ctx.standalone_rec(CFG)
    x12_te = J.assembled(ctx, CFG, ctx.data.test_df, rec_sa)
    x12_tr = J.assembled(ctx, CFG, ctx.data.rec_train_df, rec_sa)
    x12_va = J.assembled(ctx, CFG, ctx.data.val_df, rec_sa)
    clf_b, hist_b = J.finetune_on_reconstructions(
        ctx, CFG, x12_tr, J.labels(ctx, ctx.data.rec_train_df),
        x12_va, J.labels(ctx, ctx.data.val_df))
    del x12_tr, x12_va
    gc.collect()
    wpath = out / f"clf_B_{CFG}_seed{SEED}.weights.h5"
    clf_b.save_weights(str(wpath))
    pred = J.classify(clf_b, x12_te)
    auc = J.aucs_of(ctx.data.Y_te, pred)
    meta = {"epochs_run": len(hist_b.get("loss", [])),
            "history": hist_b, "weights": [wpath.name]}
    del x12_te, clf_b
    gc.collect()
    return pred, auc, meta


def latex_table(auc_b: dict, auc_c: dict) -> str:
    rows = []
    for seed, b, c in ((42, SEED42["B_separate_finetuned"],
                        SEED42["C_joint"]),
                       (SEED, auc_b, auc_c)):
        for label, a in (("Separate, classifier fine-tuned (B)", b),
                         ("Joint (end-to-end) (C)", c)):
            rows.append(f"{seed} & {label} & {a['diagnostic']:.3f} & "
                        f"{a['form']:.3f} & {a['rhythm']:.3f} & "
                        f"{a['average']:.3f}\\\\")
        rows.append("\\midrule")
    rows.pop()
    return ("\\begin{table}[t]\n"
            "\\caption{Second-seed replication, 4-lead config.: macro "
            "AUC on PTB-XL fold 10 (2,198 records). Both arms "
            "warm-started from the same stand-alone weights; seed "
            "variation enters via dropout and data order.}\n"
            "\\label{tab:second-seed-4lead}\n\\centering\\small\n"
            "\\begin{tabular}{llcccc}\n\\toprule\n"
            "Seed & Training & Diag. & Form & Rhythm & Avg.\\\\\n"
            "\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true",
                    help="2-epoch smoke run (not for the paper)")
    args = ap.parse_args()
    epochs = 2 if args.debug else 30
    out = default_out()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = S.Context(out, debug=args.debug)
    y_te = ctx.data.Y_te
    pred_path = out / f"predictions_{CFG}_seed{SEED}.npz"
    payload = S.load_json(out / "second_seed_4lead.json")
    payload["protocol"] = {
        "question": "Does the seed-42 4-lead joint form-AUC dip "
                    "(C 0.794 vs B 0.839) replicate at seed 123?",
        "config": CFG, "seed": SEED,
        "partial_replicate": "warm-start weights shared with seed 42; "
                             "seed drives dropout + data order only",
        "joint_C": {"lambda_r": 0.3, "lambda_c": 0.7, "lr": 5e-5,
                    "batch": 8, "epochs_max": 30, "patience": 7,
                    "train_folds": "7-8", "val_fold": 9,
                    "loss": "0.3*MSE + 0.7*focal BCE gamma=2.0 "
                            "alpha=0.25 smoothing=0.05",
                    "augmentation": "none"},
        "finetune_B": {"lr": 5e-5, "batch": 8, "epochs_max": 30,
                       "patience": 7, "train_folds": "7-8",
                       "val_fold": 9, "tcn": "frozen",
                       "loss": "focal BCE gamma=2.0 alpha=0.25 "
                               "smoothing=0.05",
                       "augmentation": "none"},
        "fold10_role": "final evaluation only; no setting chosen on it",
        "bootstrap": f"paired record-level, {BOOT_N} resamples, "
                     f"seed {BOOT_SEED}, same records both arms; "
                     "test-set sampling noise only, not seed noise",
        "seed42_reference": SEED42,
    }
    arms = payload.setdefault("arms", {})
    preds = {}
    if pred_path.exists():
        preds = load_preds(pred_path,
                           ["B_separate_finetuned", "C_joint"])
        # Keep only arms whose meta was saved (finished arms).
        preds = {a: p for a, p in preds.items() if a in arms}
    if "C_joint" not in preds:
        pred_c, auc_c, meta_c = run_joint_seed123(ctx, out, epochs)
        preds["C_joint"] = pred_c
        arms["C_joint"] = {"auc": auc_c, **meta_c}
        save_preds(pred_path, y_te, preds, ctx.data.test_df.index)
        S.save_json(out / "second_seed_4lead.json", payload)
        print(f"C joint seed{SEED} AUC: {auc_c}")
    if "B_separate_finetuned" not in preds:
        pred_b, auc_b, meta_b = run_b_seed123(ctx, out)
        preds["B_separate_finetuned"] = pred_b
        arms["B_separate_finetuned"] = {"auc": auc_b, **meta_b}
        save_preds(pred_path, y_te, preds, ctx.data.test_df.index)
        S.save_json(out / "second_seed_4lead.json", payload)
        print(f"B separate-finetuned seed{SEED} AUC: {auc_b}")

    auc_b = arms["B_separate_finetuned"]["auc"]
    auc_c = arms["C_joint"]["auc"]
    deltas = {t: auc_c[t] - auc_b[t] for t in (*P.TASKS, "average")}
    boot = paired_bootstrap_c_minus_b(
        y_te, preds["C_joint"], preds["B_separate_finetuned"])
    payload["deltas_C_minus_B_seed123"] = deltas
    payload["paired_bootstrap_C_minus_B"] = boot
    payload["seed_comparison"] = {
        arm: {t: {"seed42": SEED42[arm][t],
                  "seed123": arms[arm]["auc"][t],
                  "change": arms[arm]["auc"][t] - SEED42[arm][t]}
              for t in (*P.TASKS, "average")}
        for arm in ("B_separate_finetuned", "C_joint")}
    payload["interpretation_flags"] = {
        "form_dip_replicates": bool(deltas["form"] < -0.02),
        "form_dip_absent": bool(deltas["form"] > -0.01),
        "note": "dip replicates if C-B form < -0.02 at seed 123 "
                "(seed42: -0.045); absent if > -0.01; between = "
                "inconclusive, report both seeds as-is. Two seeds "
                "cannot estimate seed variance precisely.",
    }
    payload["n_test"] = int(len(ctx.data.test_df))
    payload["runtime_s"] = time.time() - t0
    S.save_json(out / "second_seed_4lead.json", payload)
    (out / "table_second_seed_4lead.tex").write_text(
        latex_table(auc_b, auc_c))
    S.zip_dir(out, out.parent / "second_seed_4lead_outputs.zip")
    print(f"\nSeed {SEED} 4-lead: B avg {auc_b['average']:.3f} "
          f"(form {auc_b['form']:.3f}) | C avg {auc_c['average']:.3f} "
          f"(form {auc_c['form']:.3f}) | C-B form {deltas['form']:+.3f} "
          f"avg {deltas['average']:+.3f}")
    print("DONE. Download second_seed_4lead_outputs.zip from Output.")


if __name__ == "__main__":
    main()
