#!/usr/bin/env python3
"""Strengthening experiments for the ECG TCN+ResNet1D paper.

Stage A (eval-only, cheap): record-level bootstrap 95% CIs for joint
R2/AUC, per-class sensitivity/specificity/F1 (joint 5-lead),
calibration ECE + reliability, subgroup R2/AUC (age/sex/superclass),
R-peak amplitude shrinkage + approximate ST-level error, robustness
stress inference (noise / wander / lead displacement / downsampling).

Stage B (training ablations, 5-lead only, checkpointed, skip-if-done):
  a) TCN with NO PTB pretraining
  b) joint lambda 0.5/0.5 and 0.1/0.9 (warm-started, cf. main 0.3/0.7)
  c) non-causal TCN (same padding; PTB pretrain + finetune as main)
  d) U-Net reconstructor baseline (b8__6 architecture, ~484K params),
     trained under the SAME protocol as the TCN (PTB pretrain 20 ep +
     PTB-XL folds 7-8 finetune 20 ep, patience 8) so the comparison is
     like-for-like. NOTE: b8__6 itself used 40 ep without PTB in its
     headline run, so this rerun is a protocol-matched baseline, not a
     bit-exact b8 reproduction.

Stage C (optional, off by default): second-seed joint 5-lead
(lambda 0.3/0.7, seed 123). Warm-started from the same standalone
weights, so seed variation enters via dropout/data order only -- a
partial seed replicate, labelled as such. A full second seed would
also retrain classifier+TCN (~2 h more).

Caveats (also in notebook markdown):
  * All ablations are SINGLE-SEED. Deltas of ~0.002-0.005 R2 are
    within seed noise until multi-seed runs exist.
  * ST-level error is an APPROXIMATION: fixed R+80 ms offset on
    high-pass-filtered signals, no J-point detection, no isoelectric
    reference correction beyond the filter. It is a fidelity proxy,
    not a clinical ST measurement.
  * Bootstrap is record-level (spec), not patient-level; PTB-XL test
    fold may contain multiple records per patient, so CIs are
    slightly optimistic vs a patient-cluster bootstrap.
  * Robustness perturbations are simulations in normalised
    reconstructor space, not real wearable recordings.

Requires: datasets attached (ECG leads and patients; Chapman optional
for Stage A/B) AND the previous ECG_TEST version output attached as
input so the 10 trained .weights.h5 are under /kaggle/input.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

# ecg_pipeline lives in ../src in the repo, or beside this file when
# embedded in the single-file Kaggle notebook (/kaggle/working).
for _p in (Path(__file__).resolve().parent,
           Path(__file__).resolve().parent.parent / "src",
           Path("/kaggle/working")):
    if (_p / "ecg_pipeline.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ecg_pipeline as P  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.keras import Input, Model, layers  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402

CFG5 = "5-lead"
BOOT_N = 1000
BOOT_SEED = 123


# ----------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------
def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()
                if not k.startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_jsonable(payload), indent=1))
    tmp.replace(path)
    print(f"Saved {path} ({path.stat().st_size/1024:.0f} KB)")


def load_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {}


def zip_dir(src: Path, zip_path: Path) -> None:
    if not src.exists():
        return
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src.rglob("*")):
            if f.is_file() and f != zip_path:
                zf.write(f, f.relative_to(src.parent))
    print(f"Zipped {src} -> {zip_path} "
          f"({zip_path.stat().st_size/1e6:.1f} MB)")


def list_input_tree(max_depth: int = 3) -> list[str]:
    base = Path("/kaggle/input")
    lines = []
    if not base.exists():
        return ["(no /kaggle/input)"]
    for root, dirs, files in os.walk(base):
        depth = len(Path(root).relative_to(base).parts)
        if depth > max_depth:
            dirs[:] = []
            continue
        lines.append(f"{root}/  dirs={dirs[:8]} files={files[:8]}")
        if len(lines) > 60:
            lines.append("... (truncated)")
            break
    return lines


# ----------------------------------------------------------------------
# Weights discovery: previous ECG_TEST output attached as input.
# Loose .weights.h5 anywhere under /kaggle/input, or inside a .zip
# (ecg_weights.zip / ecg_outputs.zip) in the attached output.
# ----------------------------------------------------------------------
def find_existing_weights(out: Path) -> dict[str, Path]:
    stage = out / "weights_in"
    stage.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    base = Path("/kaggle/input")
    search_roots = [base] if base.exists() else []
    if (out / "weights_in").exists():
        search_roots.append(out / "weights_in")
    for name in P.WEIGHT_FILES:
        if (stage / name).exists():
            found[name] = stage / name
            continue
        hit = None
        for root in search_roots:
            hits = sorted(root.rglob(name))
            if hits:
                hit = hits[0]
                break
        if hit is not None:
            shutil.copy(str(hit), str(stage / name))
            found[name] = stage / name
            print(f"  weights: {name} <- {hit}")
    missing = [n for n in P.WEIGHT_FILES if n not in found]
    if missing and base.exists():
        # Try inside attached zips (skip huge cache zips by size cap
        # only for listing; namelist is cheap even for large zips).
        for zpath in sorted(base.rglob("*.zip")):
            if not missing:
                break
            try:
                with zipfile.ZipFile(zpath) as zf:
                    members = {Path(m).name: m for m in zf.namelist()
                               if m.endswith(".weights.h5")}
                    for name in list(missing):
                        if name in members:
                            data = zf.read(members[name])
                            (stage / name).write_bytes(data)
                            found[name] = stage / name
                            missing.remove(name)
                            print(f"  weights: {name} <- {zpath.name}"
                                  f"!{members[name]}")
            except Exception as exc:
                print(f"  (could not read {zpath}: {exc})")
    if missing:
        print("\nERROR: trained weights not found. Missing:")
        for m in missing:
            print(f"  - {m}")
        print("\nAttach the previous ECG_TEST notebook version output "
              "as an input (Add Input -> Notebook Output / Your Work), "
              "or attach a dataset containing ecg_weights.zip.\n"
              "/kaggle/input currently contains:")
        for line in list_input_tree():
            print(" ", line)
        raise FileNotFoundError(
            f"Missing {len(missing)}/10 trained weight files: {missing}")
    print(f"All 10 trained weights staged in {stage}")
    return found


def find_signal_cache() -> Path | None:
    """Reuse ecg_cache from the attached previous output if present,
    avoiding the 10-25 min CPU cache rebuild (GPU quota still burns
    during rebuild in a Save & Run All session)."""
    base = Path("/kaggle/input")
    if base.exists():
        for hit in sorted(base.rglob("ptbxl_raw_f16.npy")):
            if (hit.parent / "cache_meta.json").exists():
                print(f"Reusing signal cache from attached input: "
                      f"{hit.parent}")
                return hit.parent
    working = Path("/kaggle/working/ecg_cache")
    if (working / "ptbxl_raw_f16.npy").exists():
        return working
    return None


# ----------------------------------------------------------------------
# Context: data + weights + lazily loaded models + cached predictions
# ----------------------------------------------------------------------
class Context:
    def __init__(self, out: Path, debug: bool = False):
        self.out = out
        self.debug = debug
        out.mkdir(parents=True, exist_ok=True)
        P.setup(seed=42, mixed_precision=True)
        self.weights = find_existing_weights(out)
        ptbxl_root = P.find_ptbxl_root()
        print("PTB-XL:", ptbxl_root)
        chapman = P.find_chapman_dir()
        print("Chapman:", chapman or "not attached (not needed A/B)")
        cache_dir = find_signal_cache()
        self.data = P.ECGData(ptbxl_root, debug=debug,
                              cache_dir=cache_dir, use_cache=True)
        self._models: dict[str, object] = {}
        self._pred_cache: dict[str, dict] = {}

    # -- model loaders -------------------------------------------------
    def joint_rec(self, cfg_name: str):
        key = f"joint_rec_{cfg_name}"
        if key not in self._models:
            cfg = P.RECON_CFGS[cfg_name]
            m = P.build_tcn_reconstructor(cfg["n_in"], cfg["n_out"])
            m.load_weights(str(self.weights[f"joint_tcn_{cfg_name}"
                                            ".weights.h5"]))
            self._models[key] = m
        return self._models[key]

    def joint_clf(self, cfg_name: str):
        key = f"joint_clf_{cfg_name}"
        if key not in self._models:
            tf.keras.mixed_precision.set_global_policy("float32")
            m = P.build_resnet1d_classifier(12, self.data.task_classes)
            m.load_weights(str(self.weights[f"joint_clf_{cfg_name}"
                                            ".weights.h5"]))
            self._models[key] = m
        return self._models[key]

    def standalone_rec(self, cfg_name: str):
        key = f"standalone_rec_{cfg_name}"
        if key not in self._models:
            cfg = P.RECON_CFGS[cfg_name]
            m = P.build_tcn_reconstructor(cfg["n_in"], cfg["n_out"])
            m.load_weights(str(self.weights[f"tcn_rec_{cfg_name}"
                                            ".weights.h5"]))
            self._models[key] = m
        return self._models[key]

    # -- predictions (computed once per config) ------------------------
    def joint_predictions(self, cfg_name: str) -> dict:
        """Returns x_in, y_true, pred (normalised rec space) and
        classifier probabilities per task, for the full test fold."""
        if cfg_name in self._pred_cache:
            return self._pred_cache[cfg_name]
        cfg = P.RECON_CFGS[cfg_name]
        metrics = P.recon_metrics(self.joint_rec(cfg_name),
                                  self.data, cfg)
        clf = P.joint_classification(self.joint_rec(cfg_name),
                                     self.joint_clf(cfg_name),
                                     self.data, cfg,
                                     metrics["_x_in"], metrics["_pred"])
        out = {"x_in": metrics["_x_in"], "y_true": metrics["_true"],
               "pred": metrics["_pred"], "clf_pred": clf["pred"],
               "recon_mean": metrics["mean"],
               "recon_per_lead": metrics["per_lead"],
               "clf_aucs": clf["aucs"]}
        self._pred_cache[cfg_name] = out
        print(f"[{cfg_name}] joint R2={metrics['mean']['R2']:.3f} "
              f"AUC diag/form/rhythm="
              f"{clf['aucs']['diagnostic']:.3f}/"
              f"{clf['aucs']['form']:.3f}/{clf['aucs']['rhythm']:.3f}")
        return out

    def classify_assembled(self, cfg_name: str, x_in: np.ndarray,
                           pred_chest: np.ndarray,
                           batch: int = 32) -> dict:
        cfg = P.RECON_CFGS[cfg_name]
        clf = self.joint_clf(cfg_name)
        x12 = P.assemble_12lead_np(x_in, pred_chest, cfg, self.data)
        parts = {t: [] for t in P.TASKS}
        for i in range(0, len(x12), batch):
            out = clf(tf.constant(x12[i:i + batch]), training=False)
            for t in P.TASKS:
                parts[t].append(out[t].numpy())
        return {t: np.concatenate(v) for t, v in parts.items()}

    def reconstruct(self, model, x_in: np.ndarray,
                    batch: int = 32) -> np.ndarray:
        parts = []
        for i in range(0, len(x_in), batch):
            parts.append(model(tf.constant(x_in[i:i + batch]),
                               training=False).numpy())
        return np.concatenate(parts)


def default_out() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/strengthening_outputs")
    return Path("strengthening_outputs")


# ----------------------------------------------------------------------
# Stage A statistics (pure numpy where possible; unit-testable)
# ----------------------------------------------------------------------
def per_record_recon_stats(y_true: np.ndarray,
                           pred: np.ndarray) -> dict:
    """Per-record, per-lead sufficient statistics for pooled R2
    bootstrap: SSE, sum(y), sum(y^2). Shapes (n, n_out)."""
    err = y_true - pred
    return {"sse": np.sum(err ** 2, axis=1),
            "sy": np.sum(y_true, axis=1),
            "sy2": np.sum(y_true ** 2, axis=1),
            "t": y_true.shape[1]}


def pooled_r2_from_stats(sse, sy, sy2, t: int, n_records) -> np.ndarray:
    """Pooled per-lead R2 from summed sufficient statistics.
    sse/sy/sy2: (..., n_out); n_records: (...) or scalar."""
    sst = sy2 - sy ** 2 / (np.asarray(n_records)[..., None] * t)
    return 1.0 - sse / np.maximum(sst, 1e-12)


def bootstrap_indices(n: int, n_boot: int = BOOT_N,
                      seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_r2(stats: dict, boot_idx: np.ndarray) -> dict:
    """Record-level bootstrap of mean per-lead pooled R2."""
    n = boot_idx.shape[1]
    counts = np.zeros((boot_idx.shape[0], n), dtype=np.float64)
    for b in range(boot_idx.shape[0]):
        counts[b] = np.bincount(boot_idx[b], minlength=n)
    r2 = pooled_r2_from_stats(counts @ stats["sse"],
                              counts @ stats["sy"],
                              counts @ stats["sy2"],
                              stats["t"], n)
    mean_r2 = r2.mean(axis=1)
    point = float(pooled_r2_from_stats(
        stats["sse"].sum(0), stats["sy"].sum(0), stats["sy2"].sum(0),
        stats["t"], n).mean())
    return {"point": point,
            "ci95": [float(np.percentile(mean_r2, 2.5)),
                     float(np.percentile(mean_r2, 97.5))],
            "boot_sd": float(mean_r2.std()),
            "per_lead_ci95": [[float(np.percentile(r2[:, j], 2.5)),
                               float(np.percentile(r2[:, j], 97.5))]
                              for j in range(r2.shape[1])]}


def _auc_from_counts(counts: np.ndarray, y: np.ndarray,
                     score: np.ndarray) -> np.ndarray:
    """Bootstrap AUCs for one class via Mann-Whitney with tie handling.
    counts: (n_boot, n) resample multiplicities. Records are sorted by
    score once; cumulative negative counts give the U statistic for
    every bootstrap in vectorised form."""
    order = np.argsort(score, kind="mergesort")
    y_s = y[order].astype(np.float64)
    s_s = score[order]
    c = counts[:, order]
    pos_c = c * y_s[None, :]
    neg_c = c * (1.0 - y_s[None, :])
    # Tie groups: negatives sharing a score with positives count 1/2.
    # cum_neg_before_group = cumsum shifted to group start.
    cum_neg = np.cumsum(neg_c, axis=1)
    group_start = np.ones(len(s_s), dtype=bool)
    group_start[1:] = s_s[1:] != s_s[:-1]
    # For each position, neg strictly before its tie group:
    idx = np.arange(len(s_s))
    start_idx = np.maximum.accumulate(
        np.where(group_start, idx, 0))
    cum_before = np.where(start_idx[None, :] > 0,
                          cum_neg[:, np.maximum(start_idx - 1, 0)],
                          0.0)
    # Negatives inside the same tie group:
    group_end = np.append(np.where(group_start)[0][1:] - 1,
                          len(s_s) - 1)
    end_of = np.repeat(group_end, np.diff(
        np.append(np.where(group_start)[0], len(s_s))))
    neg_in_group = cum_neg[:, end_of] - cum_before
    u = np.sum(pos_c * (cum_before + 0.5 * neg_in_group), axis=1)
    p_tot = pos_c.sum(axis=1)
    n_tot = neg_c.sum(axis=1)
    return u / np.maximum(p_tot * n_tot, 1e-12)


def bootstrap_auc(y_by_task: dict, pred_by_task: dict,
                  boot_idx: np.ndarray) -> dict:
    """Record-level bootstrap macro-AUC per task + overall average."""
    n = boot_idx.shape[1]
    counts = np.zeros((boot_idx.shape[0], n), dtype=np.float64)
    for b in range(boot_idx.shape[0]):
        counts[b] = np.bincount(boot_idx[b], minlength=n)
    result = {}
    task_boots = []
    for task in P.TASKS:
        y, p = y_by_task[task], pred_by_task[task]
        class_boots = []
        for j in range(y.shape[1]):
            if 0 < y[:, j].sum() < n:
                class_boots.append(
                    _auc_from_counts(counts, y[:, j], p[:, j]))
        boots = np.mean(np.stack(class_boots, axis=1), axis=1)
        task_boots.append(boots)
        result[task] = {
            "point": float(P.safe_macro_auc(y, p)),
            "ci95": [float(np.percentile(boots, 2.5)),
                     float(np.percentile(boots, 97.5))],
            "boot_sd": float(boots.std())}
    avg = np.mean(np.stack(task_boots, axis=1), axis=1)
    result["average"] = {
        "point": float(np.mean([result[t]["point"] for t in P.TASKS])),
        "ci95": [float(np.percentile(avg, 2.5)),
                 float(np.percentile(avg, 97.5))],
        "boot_sd": float(avg.std())}
    return result


def per_class_metrics(y: np.ndarray, p: np.ndarray,
                      class_names: list) -> list[dict]:
    """Sensitivity/specificity/F1 at Youden-J threshold and at 0.5."""
    rows = []
    for j, name in enumerate(class_names):
        yj, pj = y[:, j], p[:, j]
        n_pos = int(yj.sum())
        row = {"class": name, "n_pos": n_pos,
               "prevalence": float(yj.mean())}
        if n_pos == 0 or n_pos == len(yj):
            row.update({"auc": None})
            rows.append(row)
            continue
        from sklearn.metrics import roc_auc_score, roc_curve
        row["auc"] = float(roc_auc_score(yj, pj))
        fpr, tpr, thr = roc_curve(yj, pj)
        k = int(np.argmax(tpr - fpr))
        for label, threshold in (("youden", float(thr[k])),
                                 ("thr05", 0.5)):
            pred_bin = (pj >= threshold).astype(int)
            tp = int(((pred_bin == 1) & (yj == 1)).sum())
            fp = int(((pred_bin == 1) & (yj == 0)).sum())
            fn = int(((pred_bin == 0) & (yj == 1)).sum())
            tn = int(((pred_bin == 0) & (yj == 0)).sum())
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            prec = tp / max(tp + fp, 1)
            f1 = 2 * prec * sens / max(prec + sens, 1e-12)
            row[label] = {"threshold": threshold,
                          "sensitivity": float(sens),
                          "specificity": float(spec),
                          "precision": float(prec), "f1": float(f1)}
        rows.append(row)
    return rows


def calibration_ece(y: np.ndarray, p: np.ndarray,
                    n_bins: int = 10) -> dict:
    """ECE + reliability bins for pooled (micro) probabilities."""
    yf, pf = y.ravel().astype(np.float64), p.ravel().astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (pf >= lo) & (pf < hi if b < n_bins - 1 else pf <= hi)
        cnt = int(m.sum())
        if cnt:
            conf, acc = float(pf[m].mean()), float(yf[m].mean())
            ece += cnt / len(yf) * abs(acc - conf)
        else:
            conf, acc = float((lo + hi) / 2), None
        bins.append({"bin_lo": float(lo), "bin_hi": float(hi),
                     "count": cnt, "mean_pred": conf,
                     "frac_pos": acc})
    return {"ece": float(ece), "n_bins": n_bins, "bins": bins,
            "mean_pred": float(pf.mean()),
            "prevalence": float(yf.mean())}


def subgroup_masks(data) -> dict[str, dict[str, np.ndarray]]:
    """Age bands / sex / diagnostic superclass masks over test fold.
    PTB-XL: age in years (values >89 sometimes coded 300 -> top band),
    sex 0=male, 1=female (PTB-XL documentation)."""
    df = data.test_df
    age = pd_to_numeric(df.get("age"))
    sex = pd_to_numeric(df.get("sex"))
    groups: dict[str, dict[str, np.ndarray]] = {"age": {}, "sex": {},
                                                "superclass": {}}
    if age is not None:
        groups["age"] = {
            "<40": age < 40,
            "40-59": (age >= 40) & (age < 60),
            "60-74": (age >= 60) & (age < 75),
            "75+": age >= 75}
    if sex is not None:
        groups["sex"] = {"male(0)": sex == 0, "female(1)": sex == 1}
    y_diag = data.Y_te["diagnostic"]
    for j, name in enumerate(data.statements["diagnostic"]):
        groups["superclass"][name] = y_diag[:, j] > 0
    return groups


def pd_to_numeric(series):
    if series is None:
        return None
    import pandas as pd
    return pd.to_numeric(series, errors="coerce").to_numpy(
        dtype=np.float64)


def subgroup_metrics(ctx: Context, cfg_name: str = CFG5) -> dict:
    preds = ctx.joint_predictions(cfg_name)
    stats = per_record_recon_stats(preds["y_true"], preds["pred"])
    out = {}
    for group_name, masks in subgroup_masks(ctx.data).items():
        out[group_name] = {}
        for label, mask in masks.items():
            mask = np.asarray(mask, dtype=bool)
            n = int(mask.sum())
            entry: dict = {"n": n}
            if n >= 30:
                r2 = pooled_r2_from_stats(
                    stats["sse"][mask].sum(0), stats["sy"][mask].sum(0),
                    stats["sy2"][mask].sum(0), stats["t"], n)
                entry["joint_R2_mean"] = float(r2.mean())
                entry["joint_R2_per_lead"] = {
                    lead: float(v) for lead, v in zip(
                        P.RECON_CFGS[cfg_name]["rec_chest"], r2)}
                aucs = {}
                for task in P.TASKS:
                    y = ctx.data.Y_te[task][mask]
                    p = preds["clf_pred"][task][mask]
                    aucs[task] = float(P.safe_macro_auc(y, p))
                entry["joint_AUC"] = aucs
                entry["joint_AUC_average"] = float(
                    np.nanmean(list(aucs.values())))
            out[group_name][label] = entry
            print(f"  subgroup {group_name}/{label}: n={n} "
                  f"R2={entry.get('joint_R2_mean', float('nan')):.3f} "
                  f"AUCavg={entry.get('joint_AUC_average', float('nan')):.3f}")
    return out



def clinical_metrics(ctx: Context, cfg_name: str = CFG5) -> dict:
    """R-peak amplitude shrinkage + approximate ST-level error.

    Method (documented approximation): R peaks detected on observed
    lead II (normalised rec space) with scipy find_peaks
    (distance=200 samples=0.4 s, prominence=0.5 normalised units).
    For each reconstructed chest lead, amplitude = max within
    +-20 samples (40 ms) of each R peak, in mV after de-normalising
    with rec stats. Shrinkage reported as variance ratio
    Var(recon amplitudes)/Var(true amplitudes) across all beats
    (regression-to-the-mean indicator; 1.0 = no shrinkage), mean
    amplitude ratio, and Pearson r. ST proxy: signal value at
    R+40 samples (80 ms) in mV, recon vs true mean absolute error.
    No J-point detection; signals are 0.5 Hz high-pass filtered, so
    absolute ST levels are already distorted vs raw ECG. Fidelity
    proxy only -- NOT a clinical ST measurement.
    """
    from scipy.signal import find_peaks
    cfg = P.RECON_CFGS[cfg_name]
    preds = ctx.joint_predictions(cfg_name)
    x_in, y_true, pred = preds["x_in"], preds["y_true"], preds["pred"]
    lead_ii = x_in[:, :, P.LIMB_IDX.index(P.LEAD_IDX["II"])]
    mu = ctx.data.mu_rec[0, 0]
    std = ctx.data.std_rec[0, 0]
    per_lead = {lead: {"amp_true": [], "amp_pred": [],
                       "st_err": []} for lead in cfg["rec_chest"]}
    n_beats = 0
    for i in range(len(x_in)):
        peaks, _ = find_peaks(lead_ii[i], distance=200,
                              prominence=0.5)
        peaks = peaks[(peaks >= 25) & (peaks < P.SEQ_LEN - 50)]
        if len(peaks) == 0:
            continue
        n_beats += len(peaks)
        for j, li in enumerate(cfg["rec_chest_idx"]):
            lead = cfg["rec_chest"][j]
            true_mv = y_true[i, :, j] * std[li] + mu[li]
            pred_mv = pred[i, :, j] * std[li] + mu[li]
            for pk in peaks:
                lo, hi = pk - 20, pk + 21
                per_lead[lead]["amp_true"].append(
                    float(true_mv[lo:hi].max()))
                per_lead[lead]["amp_pred"].append(
                    float(pred_mv[lo:hi].max()))
                per_lead[lead]["st_err"].append(
                    float(pred_mv[pk + 40] - true_mv[pk + 40]))
    result = {"method": ("R peaks on lead II (find_peaks dist=200, "
                         "prom=0.5); amplitude=max within +-40ms, mV; "
                         "ST proxy=value at R+80ms, mV, high-pass "
                         "filtered signals, no J-point detection"),
              "n_records": int(len(x_in)), "n_beats": int(n_beats),
              "per_lead": {}}
    for lead, d in per_lead.items():
        at = np.asarray(d["amp_true"])
        ap = np.asarray(d["amp_pred"])
        st = np.asarray(d["st_err"])
        if len(at) < 10:
            result["per_lead"][lead] = {"n_beats": int(len(at))}
            continue
        result["per_lead"][lead] = {
            "n_beats": int(len(at)),
            "amp_true_mean_mv": float(at.mean()),
            "amp_pred_mean_mv": float(ap.mean()),
            "amp_mean_ratio_pred_over_true": float(
                ap.mean() / at.mean()) if at.mean() else None,
            "amp_variance_ratio_pred_over_true": float(
                ap.var() / at.var()) if at.var() else None,
            "amp_pearson_r": float(np.corrcoef(at, ap)[0, 1]),
            "amp_mae_mv": float(np.abs(ap - at).mean()),
            "st_proxy_mae_mv": float(np.abs(st).mean()),
            "st_proxy_bias_mv": float(st.mean())}
        print(f"  clinical {lead}: var_ratio="
              f"{result['per_lead'][lead]['amp_variance_ratio_pred_over_true']:.3f} "
              f"amp_MAE={result['per_lead'][lead]['amp_mae_mv']:.3f}mV "
              f"STproxy_MAE={result['per_lead'][lead]['st_proxy_mae_mv']:.3f}mV")
    return result


# -- robustness perturbations (normalised rec space) -------------------
def add_gaussian_noise_snr(x: np.ndarray, snr_db: float,
                           seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    power = np.mean(x.astype(np.float64) ** 2, axis=(1, 2),
                    keepdims=True)
    noise_power = power / (10 ** (snr_db / 10.0))
    noise = rng.standard_normal(x.shape).astype(np.float32)
    return (x + noise * np.sqrt(noise_power).astype(np.float32)
            ).astype(np.float32)


def add_baseline_wander(x: np.ndarray, amplitude: float,
                        freq_hz: float = 0.3,
                        seed: int = 7) -> np.ndarray:
    """Sinusoidal wander, same phase across leads per record.
    Amplitude in normalised units (rec-space std ~1 per lead)."""
    rng = np.random.default_rng(seed)
    t = np.arange(x.shape[1], dtype=np.float32) / 500.0
    phase = rng.uniform(0, 2 * np.pi, size=(x.shape[0], 1, 1))
    wander = amplitude * np.sin(
        2 * np.pi * freq_hz * t[None, :, None] + phase)
    return (x + wander.astype(np.float32)).astype(np.float32)


def displace_chest_leads(x_in: np.ndarray, y_true: np.ndarray,
                         cfg: dict, alpha: float) -> np.ndarray:
    """Simulate chest electrode displacement: each observed chest lead
    is mixed toward its anatomical neighbours,
    lead' = (1-alpha)*lead + alpha*mean(neighbours), using true
    neighbour signals (observed or reconstructed-target leads)."""
    # Full chest map in normalised space: lead name -> (n, T)
    chest = {}
    for j, lead in enumerate(cfg["obs_chest"]):
        chest[lead] = x_in[:, :, 6 + j]
    for j, lead in enumerate(cfg["rec_chest"]):
        chest[lead] = y_true[:, :, j]
    order = ["V1", "V2", "V3", "V4", "V5", "V6"]
    out = x_in.copy()
    for j, lead in enumerate(cfg["obs_chest"]):
        k = order.index(lead)
        neighbours = [chest[order[k - 1]]] if k > 0 else []
        if k < len(order) - 1:
            neighbours.append(chest[order[k + 1]])
        neigh = np.mean(np.stack(neighbours, axis=0), axis=0)
        out[:, :, 6 + j] = (1 - alpha) * chest[lead] + alpha * neigh
    return out.astype(np.float32)


def downsample_upsample(x: np.ndarray, factor: int) -> np.ndarray:
    """Decimate by `factor` then linear-interpolate back to 5000.
    Simulates 250 Hz (factor 2) / 125 Hz (factor 4) acquisition
    without anti-alias filtering (documented simplification)."""
    n, t, c = x.shape
    idx = np.arange(0, t, factor)
    small = x[:, idx, :]
    pos = np.arange(t) / factor
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(idx) - 1)
    frac = (pos - lo).astype(np.float32)[None, :, None]
    return (small[:, lo, :] * (1 - frac)
            + small[:, hi, :] * frac).astype(np.float32)


def robustness_metrics(ctx: Context, cfg_name: str = CFG5) -> dict:
    cfg = P.RECON_CFGS[cfg_name]
    preds = ctx.joint_predictions(cfg_name)
    x_in, y_true = preds["x_in"], preds["y_true"]
    rec = ctx.joint_rec(cfg_name)
    conditions: dict[str, np.ndarray] = {"clean": x_in}
    for snr in (20, 10, 5, 0):
        conditions[f"gaussian_noise_snr{snr}db"] = \
            add_gaussian_noise_snr(x_in, snr)
    for amp in (0.1, 0.25, 0.5):
        conditions[f"baseline_wander_amp{amp}"] = \
            add_baseline_wander(x_in, amp)
    for alpha in (0.3, 0.5):
        conditions[f"chest_displacement_alpha{alpha}"] = \
            displace_chest_leads(x_in, y_true, cfg, alpha)
    for factor, hz in ((2, 250), (4, 125)):
        conditions[f"downsample_{hz}hz"] = \
            downsample_upsample(x_in, factor)
    result = {"config": cfg_name,
              "note": ("Perturbations applied to observed leads in "
                       "normalised rec space; displacement mixes "
                       "observed chest leads toward true neighbours; "
                       "downsample has no anti-alias filter."),
              "conditions": {}}
    for name, x_pert in conditions.items():
        pred = ctx.reconstruct(rec, x_pert)
        stats = per_record_recon_stats(y_true, pred)
        r2 = pooled_r2_from_stats(stats["sse"].sum(0),
                                  stats["sy"].sum(0),
                                  stats["sy2"].sum(0),
                                  stats["t"], len(y_true))
        clf_pred = ctx.classify_assembled(cfg_name, x_pert, pred)
        aucs = {t: float(P.safe_macro_auc(ctx.data.Y_te[t],
                                          clf_pred[t]))
                for t in P.TASKS}
        entry = {"joint_R2_mean": float(r2.mean()),
                 "joint_R2_per_lead": {lead: float(v) for lead, v
                                       in zip(cfg["rec_chest"], r2)},
                 "joint_AUC": aucs,
                 "joint_AUC_average": float(np.mean(
                     list(aucs.values())))}
        result["conditions"][name] = entry
        print(f"  robust {name}: R2={entry['joint_R2_mean']:.3f} "
              f"AUCavg={entry['joint_AUC_average']:.3f}")
        del pred, clf_pred
        gc.collect()
    return result


# -- Stage A figures ----------------------------------------------------
def stage_a_figures(out: Path, results: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    cal = results.get("calibration", {}).get(CFG5, {})
    if cal:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        for ax, task in zip(axes, P.TASKS):
            bins = cal[task]["bins"]
            xs = [b["mean_pred"] for b in bins if b["count"]]
            ys = [b["frac_pos"] for b in bins if b["count"]]
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.plot(xs, ys, "o-")
            ax.set_title(f"{task} ECE={cal[task]['ece']:.3f}")
            ax.set_xlabel("mean predicted prob.")
        axes[0].set_ylabel("fraction positive")
        fig.suptitle("Joint 5-lead reliability (pooled classes)")
        fig.tight_layout()
        p = fig_dir / "reliability_joint5.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(str(p))
    rob = results.get("robustness", {}).get("conditions", {})
    if rob:
        names = list(rob)
        fig, ax1 = plt.subplots(figsize=(11, 4.5))
        ax1.plot(names, [rob[n]["joint_R2_mean"] for n in names],
                 "o-", label="R2")
        ax1.set_ylabel("joint R2")
        ax1.tick_params(axis="x", rotation=35)
        for label in ax1.get_xticklabels():
            label.set_ha("right")
        ax2 = ax1.twinx()
        ax2.plot(names, [rob[n]["joint_AUC_average"] for n in names],
                 "s--", color="tab:orange", label="AUC avg")
        ax2.set_ylabel("joint AUC average")
        ax1.set_title("Robustness stress test (joint 5-lead)")
        fig.tight_layout()
        p = fig_dir / "robustness_joint5.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(str(p))
    sub = results.get("subgroups", {})
    if sub.get("age"):
        labels = list(sub["age"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(labels, [sub["age"][l].get("joint_R2_mean", np.nan)
                        for l in labels])
        ax.set_ylabel("joint R2 (5-lead)")
        ax.set_title("Reconstruction R2 by age band")
        fig.tight_layout()
        p = fig_dir / "subgroup_age_r2.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(str(p))
    return made



def run_stage_a(out: Path | None = None, debug: bool = False,
                ctx: Context | None = None) -> dict:
    """Eval-only strengthening. Saves strengthening_eval.json after
    EVERY sub-stage so a session timeout loses nothing."""
    out = out or default_out()
    ctx = ctx or Context(out, debug=debug)
    json_path = out / "strengthening_eval.json"
    results = load_json(json_path)
    results.setdefault("meta", {
        "stage": "A eval-only",
        "bootstrap": f"{BOOT_N} record-level resamples, seed {BOOT_SEED}",
        "caveats": ["record-level (not patient-cluster) bootstrap",
                    "ST metric is a fixed-offset proxy, see clinical.method",
                    "robustness perturbations are simulations"]})
    n_test = len(ctx.data.test_df)
    boot_idx = bootstrap_indices(n_test,
                                 n_boot=50 if debug else BOOT_N)

    def checkpoint(key: str, value) -> None:
        results[key] = value
        save_json(json_path, results)

    # A1 bootstrap CIs, all configs (predictions computed once each)
    if "bootstrap" not in results:
        print("\n=== A1 bootstrap 95% CIs (joint, all configs) ===")
        boot = {}
        for cfg_name in P.RECON_CFGS:
            preds = ctx.joint_predictions(cfg_name)
            stats = per_record_recon_stats(preds["y_true"],
                                           preds["pred"])
            boot[cfg_name] = {
                "R2": bootstrap_r2(stats, boot_idx),
                "AUC": bootstrap_auc(ctx.data.Y_te,
                                     preds["clf_pred"], boot_idx)}
            print(f"  {cfg_name}: R2 {boot[cfg_name]['R2']['point']:.3f} "
                  f"CI{boot[cfg_name]['R2']['ci95']}  AUCavg "
                  f"{boot[cfg_name]['AUC']['average']['point']:.3f} "
                  f"CI{boot[cfg_name]['AUC']['average']['ci95']}")
        checkpoint("bootstrap", boot)

    # A2 per-class metrics, joint 5-lead
    if "per_class_joint5" not in results:
        print("\n=== A2 per-class sens/spec/F1 (joint 5-lead) ===")
        preds = ctx.joint_predictions(CFG5)
        per_class = {}
        for task in P.TASKS:
            per_class[task] = per_class_metrics(
                ctx.data.Y_te[task], preds["clf_pred"][task],
                ctx.data.statements[task])
            for row in per_class[task]:
                if task == "diagnostic" and "youden" in row:
                    print(f"  {row['class']}: AUC={row['auc']:.3f} "
                          f"sens={row['youden']['sensitivity']:.3f} "
                          f"spec={row['youden']['specificity']:.3f} "
                          f"F1={row['youden']['f1']:.3f}")
        checkpoint("per_class_joint5", per_class)

    # A3 calibration
    if "calibration" not in results:
        print("\n=== A3 calibration ECE (joint 5-lead) ===")
        preds = ctx.joint_predictions(CFG5)
        cal = {CFG5: {}}
        for task in P.TASKS:
            cal[CFG5][task] = calibration_ece(
                ctx.data.Y_te[task], preds["clf_pred"][task])
            print(f"  {task}: ECE={cal[CFG5][task]['ece']:.4f}")
        # Per-superclass ECE for the diagnostic head
        cal[CFG5]["diagnostic_per_class"] = {
            name: calibration_ece(
                ctx.data.Y_te["diagnostic"][:, j:j + 1],
                preds["clf_pred"]["diagnostic"][:, j:j + 1])["ece"]
            for j, name in enumerate(ctx.data.statements["diagnostic"])}
        checkpoint("calibration", cal)

    # A4 subgroups
    if "subgroups" not in results:
        print("\n=== A4 subgroups (joint 5-lead) ===")
        checkpoint("subgroups", subgroup_metrics(ctx, CFG5))

    # A5 clinical amplitude / ST proxy
    if "clinical" not in results:
        print("\n=== A5 R-peak shrinkage + ST proxy (joint 5-lead) ===")
        checkpoint("clinical", clinical_metrics(ctx, CFG5))

    # A6 robustness
    if "robustness" not in results:
        print("\n=== A6 robustness stress inference (joint 5-lead) ===")
        checkpoint("robustness", robustness_metrics(ctx, CFG5))

    figs = stage_a_figures(out, results)
    results["figures"] = figs
    save_json(json_path, results)
    zip_dir(out, out.parent / "strengthening_outputs.zip")
    print("\nStage A complete:", json_path)
    return results


# ----------------------------------------------------------------------
# Stage B model variants
# ----------------------------------------------------------------------
def _tcn_block(x, filters, kernel_size, dilation_rate, dropout=0.2,
               causal: bool = True):
    padding = "causal" if causal else "same"
    shortcut = x
    for _ in range(2):
        x = layers.Conv1D(filters, kernel_size, padding=padding,
                          dilation_rate=dilation_rate)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(dropout)(x)
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same")(shortcut)
    return layers.Add()([x, shortcut])


def build_tcn_variant(n_in: int, n_out: int, causal: bool = True,
                      seq_len: int = P.SEQ_LEN):
    """Same TCN as ecg_pipeline.build_tcn_reconstructor except conv
    padding. causal=False is the non-causal ablation (identical param
    count, future context allowed)."""
    inp = Input(shape=(seq_len, n_in), name="ecg_input")
    x = layers.Conv1D(64, 1, padding="same")(inp)
    for dilation in [1, 2, 4, 8, 16]:
        x = _tcn_block(x, 64, 5, dilation, causal=causal)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_out, activation="linear", dtype="float32",
                       name="recon")(x)
    return Model(inp, out, name=f"TCN_{'causal' if causal else 'noncausal'}")


def build_unet_reconstructor(n_in: int, n_out: int,
                             seq_len: int = P.SEQ_LEN):
    """U-Net from notebookb8b2e5fc9a__6 (build_cnn_lstm_reconstructor,
    a pure CNN encoder-decoder despite the name). ~484K params at
    9-in/3-out. Final conv dtype float32 for mixed-precision safety
    (only deviation from b8 code)."""
    inp = Input(shape=(seq_len, n_in))
    e1 = layers.BatchNormalization()(
        layers.Conv1D(32, 7, padding="same", activation="relu")(inp))
    p1 = layers.MaxPooling1D(2)(e1)
    e2 = layers.BatchNormalization()(
        layers.Conv1D(64, 5, padding="same", activation="relu")(p1))
    p2 = layers.MaxPooling1D(2)(e2)
    e3 = layers.BatchNormalization()(
        layers.Conv1D(128, 5, padding="same", activation="relu")(p2))
    p3 = layers.MaxPooling1D(2)(e3)
    b = layers.Dropout(0.3)(layers.BatchNormalization()(
        layers.Conv1D(256, 3, padding="same", activation="relu")(p3)))
    d3 = layers.BatchNormalization()(layers.Conv1D(
        128, 5, padding="same", activation="relu")(
        layers.Concatenate()([layers.UpSampling1D(2)(b), e3])))
    d2 = layers.BatchNormalization()(layers.Conv1D(
        64, 5, padding="same", activation="relu")(
        layers.Concatenate()([layers.UpSampling1D(2)(d3), e2])))
    d1 = layers.BatchNormalization()(layers.Conv1D(
        32, 7, padding="same", activation="relu")(
        layers.Concatenate()([layers.UpSampling1D(2)(d2), e1])))
    out = layers.Conv1D(n_out, 1, activation="linear",
                        dtype="float32", name="recon")(d1)
    return Model(inp, out, name=f"UNet_Rec_{n_in}in_{n_out}out")


def load_ptb_normalised(ctx: Context) -> np.ndarray | None:
    ptb_dir = P.find_ptb_dir()
    if ptb_dir is None:
        print("PTB Diagnostic not attached; pretraining skipped.")
        return None
    raw = P.load_ptb_signals(ptb_dir)
    if raw is None:
        return None
    filt = np.stack([P.butter_highpass(raw[i])
                     for i in range(len(raw))])
    return (filt - ctx.data.mu_rec) / ctx.data.std_rec


def train_reconstructor_variant(ctx: Context, model, cfg: dict,
                                x_ptb_n: np.ndarray | None,
                                epochs: int = 20) -> dict:
    """PTB pretrain (optional) + PTB-XL folds 7-8 finetune, identical
    protocol to ecg_pipeline.train_reconstructor."""
    data = ctx.data
    model.compile(optimizer=Adam(1e-3), loss="mse")
    input_idx = P.LIMB_IDX + cfg["obs_chest_idx"]
    history = {}
    if x_ptb_n is not None:
        print("  PTB pretraining (20 ep)...")
        x_in = x_ptb_n[:, :, input_idx].astype(np.float32)
        x_out = x_ptb_n[:, :, cfg["rec_chest_idx"]].astype(np.float32)
        n = len(x_in)
        perm = np.random.permutation(n)
        n_tr, n_v = int(0.70 * n), int(0.15 * n)
        ds_tr = (tf.data.Dataset.from_tensor_slices(
            (x_in[perm[:n_tr]], x_out[perm[:n_tr]]))
            .shuffle(n_tr, seed=42).batch(P.BATCH)
            .prefetch(tf.data.AUTOTUNE))
        ds_v = (tf.data.Dataset.from_tensor_slices(
            (x_in[perm[n_tr:n_tr + n_v]], x_out[perm[n_tr:n_tr + n_v]]))
            .batch(P.BATCH).prefetch(tf.data.AUTOTUNE))
        hist = model.fit(ds_tr, validation_data=ds_v, epochs=20,
                         callbacks=[EarlyStopping(
                             patience=5, restore_best_weights=True),
                             P.EpochTimer("PTB pretrain", 20)],
                         verbose=1)
        history["ptb_pretrain"] = {k: [float(v) for v in vals]
                                   for k, vals in hist.history.items()}
        del ds_tr, ds_v, x_in, x_out
        gc.collect()
    print("  PTB-XL finetuning folds 7-8...")
    ds_tr = data.make_dataset(data.rec_train_df, apply_filter=True,
                              input_idx=input_idx,
                              target_idx=cfg["rec_chest_idx"],
                              norm_mu=data.mu_rec, norm_std=data.std_rec,
                              shuffle=True, for_reconstruction=True)
    ds_v = data.make_dataset(data.val_df, apply_filter=True,
                             input_idx=input_idx,
                             target_idx=cfg["rec_chest_idx"],
                             norm_mu=data.mu_rec, norm_std=data.std_rec,
                             for_reconstruction=True)
    hist = model.fit(ds_tr, validation_data=ds_v, epochs=epochs,
                     callbacks=[EarlyStopping(
                         patience=8, restore_best_weights=True),
                         P.EpochTimer("finetune", epochs)], verbose=1)
    history["ptbxl_finetune"] = {k: [float(v) for v in vals]
                                 for k, vals in hist.history.items()}
    return history


def train_joint_variant(ctx: Context, cfg_name: str, lambda_r: float,
                        lambda_c: float, out_dir: Path,
                        epochs: int = 30, seed: int = 42) -> dict:
    """Joint training mirroring ecg_pipeline.train_joint but with
    configurable lambda/seed/output. Warm-starts from existing
    standalone TCN + classifier weights. Best-val checkpointing."""
    cfg = P.RECON_CFGS[cfg_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    wpath_r = out_dir / f"joint_tcn_{cfg_name}.weights.h5"
    wpath_c = out_dir / f"joint_clf_{cfg_name}.weights.h5"
    tf.random.set_seed(seed)
    np.random.seed(seed)
    rec_j = P.build_tcn_reconstructor(cfg["n_in"], cfg["n_out"])
    tf.keras.mixed_precision.set_global_policy("float32")
    clf_j = P.build_resnet1d_classifier(12, ctx.data.task_classes)
    rec_j.load_weights(str(ctx.weights[f"tcn_rec_{cfg_name}"
                                       ".weights.h5"]))
    clf_j.load_weights(str(ctx.weights["clf_resnet_12lead.weights.h5"]))
    print(f"  Warm-started standalone TCN + classifier "
          f"(lambda_r={lambda_r}, lambda_c={lambda_c}, seed={seed})")
    joint = P.JointECGModel(rec_j, clf_j, cfg, ctx.data,
                            lambda_r=lambda_r, lambda_c=lambda_c)
    joint.compile(optimizer=Adam(5e-5))
    ds_tr = ctx.data.make_joint_dataset(ctx.data.rec_train_df, cfg,
                                        shuffle=True, seed=seed)
    ds_v = ctx.data.make_joint_dataset(ctx.data.val_df, cfg)
    focal = P.focal_bce(smoothing=0.05)
    best_val, patience_cnt = np.inf, 0
    best_w = (rec_j.get_weights(), clf_j.get_weights())
    history = []
    epoch_times = []
    for epoch in range(epochs):
        t0 = time.time()
        hist = joint.fit(ds_tr, epochs=1, verbose=0)
        val_losses = []
        for (xb, yb), yl in ds_v:
            pred_chest, clf_out = joint((xb, yb), training=False)
            recon_loss = tf.reduce_mean(tf.square(
                tf.cast(pred_chest, tf.float32)
                - tf.cast(yb, tf.float32)))
            clf_loss = tf.add_n([focal(yl[t], clf_out[t])
                                 for t in P.TASKS])
            value = float((lambda_r * recon_loss
                           + lambda_c * clf_loss).numpy())
            if np.isfinite(value):
                val_losses.append(value)
        val_loss = float(np.mean(val_losses)) if val_losses else np.inf
        history.append({"epoch": epoch + 1,
                        "train_loss": float(hist.history["loss"][0]),
                        "val_loss": val_loss})
        epoch_times.append(time.time() - t0)
        print(f"  Epoch {epoch + 1:02d}/{epochs} "
              f"train={history[-1]['train_loss']:.4f} "
              f"val={val_loss:.4f} | {epoch_times[-1]:.0f}s "
              f"(projected remaining "
              f"{np.mean(epoch_times) * max(0, epochs - epoch - 1) / 60:.0f} min)")
        if val_loss < best_val:
            best_val, patience_cnt = val_loss, 0
            best_w = (rec_j.get_weights(), clf_j.get_weights())
            rec_j.save_weights(str(wpath_r))
            clf_j.save_weights(str(wpath_c))
        else:
            patience_cnt += 1
            if patience_cnt >= 7:
                print(f"  Early stop at epoch {epoch + 1}")
                break
    rec_j.set_weights(best_w[0])
    clf_j.set_weights(best_w[1])
    rec_j.save_weights(str(wpath_r))
    clf_j.save_weights(str(wpath_c))
    metrics = P.recon_metrics(rec_j, ctx.data, cfg)
    clf_eval = P.joint_classification(rec_j, clf_j, ctx.data, cfg,
                                      metrics["_x_in"],
                                      metrics["_pred"])
    return {"lambda_r": lambda_r, "lambda_c": lambda_c, "seed": seed,
            "epochs_run": len(history), "best_val_loss": float(best_val),
            "recon_mean": metrics["mean"],
            "recon_per_lead": metrics["per_lead"],
            "clf_aucs": clf_eval["aucs"],
            "clf_auc_average": float(np.mean(
                list(clf_eval["aucs"].values()))),
            "history": history,
            "weights": [str(wpath_r), str(wpath_c)]}



def _ablation_done(results: dict, key: str, weights: list[Path]) -> bool:
    return key in results and all(w.exists() for w in weights)


def run_stage_b(out: Path | None = None, debug: bool = False,
                ctx: Context | None = None,
                epochs_rec: int = 20, epochs_joint: int = 30) -> dict:
    """Training ablations, 5-lead only. Each ablation checkpointed
    (weights + JSON) and skipped if already done, so the stage can
    resume across Kaggle sessions by re-attaching the output."""
    out = out or default_out()
    ctx = ctx or Context(out, debug=debug)
    cfg = P.RECON_CFGS[CFG5]
    json_path = out / "strengthening_ablations.json"
    results = load_json(json_path)
    results.setdefault("meta", {
        "stage": "B training ablations, 5-lead only",
        "caveats": ["single-seed ablations; small deltas are within "
                    "seed noise",
                    "U-Net trained under TCN protocol (PTB pretrain "
                    "+ finetune), not b8__6 40-epoch protocol"],
        "main_run_reference": {
            "standalone_R2_5lead": 0.887, "joint_R2_5lead": 0.888,
            "joint_AUCavg_5lead": 0.900,
            "note": "rerun 2026-12-24 results.json (approx)"}})
    abl_dir = out / "ablations"
    abl_dir.mkdir(parents=True, exist_ok=True)
    if debug:
        epochs_rec, epochs_joint = 2, 2

    def checkpoint() -> None:
        save_json(json_path, results)
        zip_dir(abl_dir, out.parent / "strengthening_ablations.zip")

    x_ptb_n = None
    ptb_loaded = False

    def get_ptb():
        nonlocal x_ptb_n, ptb_loaded
        if not ptb_loaded:
            x_ptb_n = None if debug else load_ptb_normalised(ctx)
            ptb_loaded = True
        return x_ptb_n

    # B(a) TCN no PTB pretraining
    key = "tcn_no_ptb_pretrain_5lead"
    wpath = abl_dir / key / f"tcn_rec_{CFG5}.weights.h5"
    if _ablation_done(results, key, [wpath]):
        print(f"Skip {key} (done)")
    else:
        print(f"\n=== B(a) {key} ===")
        sub = abl_dir / key
        sub.mkdir(parents=True, exist_ok=True)
        model, hist = P.train_reconstructor(
            ctx.data, sub, CFG5, cfg, x_ptb_n=None,
            epochs=epochs_rec, force=True)
        metrics = P.recon_metrics(model, ctx.data, cfg)
        results[key] = {"params": int(model.count_params()),
                        "recon_mean": metrics["mean"],
                        "recon_per_lead": metrics["per_lead"],
                        "history": hist, "weights": [str(wpath)]}
        print(f"  {key}: R2={metrics['mean']['R2']:.3f}")
        checkpoint()
        del model
        gc.collect()

    # B(b) joint lambda variants
    for lambda_r, lambda_c, tag in ((0.5, 0.5, "lambda0505"),
                                    (0.1, 0.9, "lambda0109")):
        key = f"joint_{tag}_5lead"
        sub = abl_dir / key
        weights = [sub / f"joint_tcn_{CFG5}.weights.h5",
                   sub / f"joint_clf_{CFG5}.weights.h5"]
        if _ablation_done(results, key, weights):
            print(f"Skip {key} (done)")
            continue
        print(f"\n=== B(b) {key} ===")
        results[key] = train_joint_variant(
            ctx, CFG5, lambda_r, lambda_c, sub, epochs=epochs_joint)
        print(f"  {key}: R2={results[key]['recon_mean']['R2']:.3f} "
              f"AUCavg={results[key]['clf_auc_average']:.3f}")
        checkpoint()
        gc.collect()

    # B(c) non-causal TCN standalone (same protocol incl. PTB)
    key = "tcn_noncausal_5lead"
    wpath = abl_dir / key / "tcn_noncausal_5-lead.weights.h5"
    if _ablation_done(results, key, [wpath]):
        print(f"Skip {key} (done)")
    else:
        print(f"\n=== B(c) {key} ===")
        wpath.parent.mkdir(parents=True, exist_ok=True)
        model = build_tcn_variant(cfg["n_in"], cfg["n_out"],
                                  causal=False)
        hist = train_reconstructor_variant(ctx, model, cfg, get_ptb(),
                                           epochs=epochs_rec)
        model.save_weights(str(wpath))
        metrics = P.recon_metrics(model, ctx.data, cfg)
        results[key] = {"params": int(model.count_params()),
                        "recon_mean": metrics["mean"],
                        "recon_per_lead": metrics["per_lead"],
                        "history": hist, "weights": [str(wpath)]}
        print(f"  {key}: R2={metrics['mean']['R2']:.3f} "
              f"params={model.count_params():,}")
        checkpoint()
        del model
        gc.collect()

    # B(d) U-Net baseline standalone (same protocol incl. PTB)
    key = "unet_5lead"
    wpath = abl_dir / key / "unet_rec_5-lead.weights.h5"
    if _ablation_done(results, key, [wpath]):
        print(f"Skip {key} (done)")
    else:
        print(f"\n=== B(d) {key} ===")
        wpath.parent.mkdir(parents=True, exist_ok=True)
        model = build_unet_reconstructor(cfg["n_in"], cfg["n_out"])
        print(f"  U-Net params: {model.count_params():,}")
        hist = train_reconstructor_variant(ctx, model, cfg, get_ptb(),
                                           epochs=epochs_rec)
        model.save_weights(str(wpath))
        metrics = P.recon_metrics(model, ctx.data, cfg)
        results[key] = {"params": int(model.count_params()),
                        "recon_mean": metrics["mean"],
                        "recon_per_lead": metrics["per_lead"],
                        "history": hist, "weights": [str(wpath)],
                        "architecture": "b8__6 U-Net (32/64/128/256, "
                                        "skip connections)"}
        print(f"  {key}: R2={metrics['mean']['R2']:.3f} "
              f"params={model.count_params():,}")
        checkpoint()
        del model
        gc.collect()

    print("\nStage B complete:", json_path)
    return results


def run_stage_c(out: Path | None = None, debug: bool = False,
                ctx: Context | None = None,
                epochs_joint: int = 30) -> dict:
    """Optional second-seed joint 5-lead (partial replicate: warm
    start shared with main run; seed affects dropout/order only)."""
    out = out or default_out()
    ctx = ctx or Context(out, debug=debug)
    json_path = out / "strengthening_ablations.json"
    results = load_json(json_path)
    key = "joint_seed123_5lead"
    sub = out / "ablations" / key
    weights = [sub / f"joint_tcn_{CFG5}.weights.h5",
               sub / f"joint_clf_{CFG5}.weights.h5"]
    if _ablation_done(results, key, weights):
        print(f"Skip {key} (done)")
        return results
    print(f"\n=== C {key} (partial seed replicate) ===")
    results[key] = train_joint_variant(
        ctx, CFG5, 0.3, 0.7, sub,
        epochs=2 if debug else epochs_joint, seed=123)
    results[key]["caveat"] = ("warm-started from same standalone "
                              "weights as main run; seed variation "
                              "via dropout/data order only")
    save_json(json_path, results)
    zip_dir(out / "ablations",
            out.parent / "strengthening_ablations.zip")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["a", "b", "c", "ab", "abc"],
                        default="ab")
    parser.add_argument("--out", default=None)
    parser.add_argument("--debug", action="store_true",
                        help="tiny data/epochs smoke mode")
    args = parser.parse_args()
    out = Path(args.out) if args.out else default_out()
    ctx = Context(out, debug=args.debug)
    if "a" in args.stage:
        run_stage_a(out, debug=args.debug, ctx=ctx)
    if "b" in args.stage:
        run_stage_b(out, debug=args.debug, ctx=ctx)
    if "c" in args.stage:
        run_stage_c(out, debug=args.debug, ctx=ctx)
    print("\nAll requested stages done. Outputs in", out)


if __name__ == "__main__":
    main()
