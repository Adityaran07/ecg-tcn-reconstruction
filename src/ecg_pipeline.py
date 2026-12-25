"""Clean, rerunnable recreation of notebookb47e76c7a8__9.ipynb (canonical).

TensorFlow/Keras. Faithful by default to the notebook that produced the
manuscript tables:
  * TCN reconstructor: filters 64, kernel 5, dilations [1,2,4,8,16] single
    stack, 2 causal convs/block, BN/ReLU/dropout 0.2, 1x1 input projection,
    Dense(64) head. Params 212,995 / 212,994 / 212,995.
  * ResNet1D classifier: stem Conv64 k15; stages [(64,2),(128,2),(128,2),
    (256,2),(256,2),(512,1)] residual blocks (2x Conv k15 + 1x1 residual),
    MaxPool2 after each stage, GAP, Dropout 0.5, Dense 256, Dropout 0.3,
    sigmoid heads. NO depthwise separable convolutions.
  * Labels: diagnostic = 5 SUPERCLASSES (CD/HYP/MI/NORM/STTC), form 19,
    rhythm 12 (36 outputs). NOT 44/71 statements. A 44-statement mode is
    available behind a flag and is a different task (see README).
  * Training: clf Adam 1e-3 (no cosine schedule, despite notebook print
    text), 30 ep, early stop patience 5, augmentation, focal gamma2
    alpha0.25 smoothing0.05, folds 1-8. Recon: PTB pretrain 20 ep
    (70/15 split of 549) + PTB-XL folds 7-8 finetune 20 ep patience 8.
    Joint: warm-start, folds 7-8 only, Adam 5e-5, 30 ep, early stop 7,
    lambda 0.3/0.7, rec->clf normalisation conversion on assembly.
  * Norm stats from 500-sample subsets (mu_clf unfiltered clf-train,
    mu_rec filtered rec-train), clip +-10, Butterworth 0.5 Hz on raw mV
    before normalisation in the loader.

Fixes vs the notebook are labelled "FIX:" inline:
  1. drop_remainder=False for evaluation (notebook dropped 6 test records:
     predictions were 2192, not 2198). --faithful-drop-remainder restores
     the original behaviour; numbers may shift slightly either way.
  2. Chapman filtering order consistent with PTB-XL loader (filter raw mV,
     then normalise with rec stats). Notebook normalised then filtered,
     and computed unused X_chap_n/X_chap_f. Chapman R2 may shift slightly.
  3. GradCAM heatmap upsampled to 5000 for plotting (notebook plotted the
     156-step heatmap against a truncated ECG). Pooling method kept
     faithful (gradients pooled over filter dim — nonstandard; see notes).
  4. Results saved to JSON + LaTeX tables generated from it; weights and
     figures zipped. No shap pip install (never used; lead importance is
     gradient saliency). Seed fixed. Dataset paths auto-detected for
     adityarangari / adityarangari03 variants + Chapman + ecg-weights.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import time
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MultiLabelBinarizer

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Input, Model, layers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

ALL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
             "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_IDX = {lead: i for i, lead in enumerate(ALL_LEADS)}
LIMB_IDX = [LEAD_IDX[l] for l in ["I", "II", "III", "aVR", "aVL", "aVF"]]
SEQ_LEN = 5000
BATCH = 8
TASKS = ("diagnostic", "form", "rhythm")
COLS = ("diag", "form", "rhythm")

RECON_CFGS = {
    "3-lead": {"label": "3-lead (V2,V4,V5 kept)",
               "obs_chest": ["V2", "V4", "V5"], "rec_chest": ["V1", "V3", "V6"]},
    "4-lead": {"label": "4-lead (V1,V3-V5 kept)",
               "obs_chest": ["V1", "V3", "V4", "V5"], "rec_chest": ["V2", "V6"]},
    "5-lead": {"label": "5-lead (V1,V3,V6 kept)",
               "obs_chest": ["V1", "V3", "V6"], "rec_chest": ["V2", "V4", "V5"]},
}
for _cfg in RECON_CFGS.values():
    _cfg["obs_chest_idx"] = [LEAD_IDX[l] for l in _cfg["obs_chest"]]
    _cfg["rec_chest_idx"] = [LEAD_IDX[l] for l in _cfg["rec_chest"]]
    _cfg["n_in"] = 6 + len(_cfg["obs_chest"])
    _cfg["n_out"] = len(_cfg["rec_chest"])

# Baseline rows hardcoded in b47 from the b8__2 replication (Aditya's own
# Rajotte replication, NOT Rajotte's published values). See baseline module.
BASELINE_RECON = {"3-lead": (0.853, 0.089, 0.054),
                  "4-lead": (0.858, 0.096, 0.053),
                  "5-lead": (0.857, 0.104, 0.054)}
BASELINE_CLF = {"diagnostic": 0.906, "form": 0.843, "rhythm": 0.872}

# Recorded canonical (__9) outputs for verification.
NOTEBOOK_RESULTS = {
    "recon_standalone": {"3-lead": {"R2": 0.885, "RMSE": 0.077, "NRMSE": 0.052},
                         "4-lead": {"R2": 0.898, "RMSE": 0.080, "NRMSE": 0.050},
                         "5-lead": {"R2": 0.886, "RMSE": 0.091, "NRMSE": 0.052}},
    "recon_joint": {"3-lead": {"R2": 0.889, "RMSE": 0.076, "NRMSE": 0.051},
                    "4-lead": {"R2": 0.900, "RMSE": 0.079, "NRMSE": 0.048},
                    "5-lead": {"R2": 0.888, "RMSE": 0.091, "NRMSE": 0.050}},
    "clf_12lead": {"diagnostic": 0.907, "form": 0.826, "rhythm": 0.916},
    "clf_joint": {"3-lead": {"diagnostic": 0.912, "form": 0.840, "rhythm": 0.926},
                  "4-lead": {"diagnostic": 0.912, "form": 0.833, "rhythm": 0.924},
                  "5-lead": {"diagnostic": 0.912, "form": 0.838, "rhythm": 0.929}},
    "chapman_R2": {"3-lead": 0.820, "4-lead": 0.827, "5-lead": 0.871},
    "wilcoxon_holm_p": {"3-lead": 0.0074, "4-lead": 0.0097, "5-lead": 0.0097},
    "tcn_params": {"3-lead": 212995, "4-lead": 212994, "5-lead": 212995},
    "tcn_latency_ms_p100": {"3-lead": 74.24, "4-lead": 73.45, "5-lead": 73.52},
}


STRATEGY = None  # set by setup(multi_gpu=True); None = faithful single GPU


def setup(seed: int = 42, mixed_precision: bool = True,
          multi_gpu: bool = False) -> list:
    """Free-Kaggle target: GPU T4 x2 (P100 retired 15 Sep 2026),
    ~30 GPU-hours/week quota (resets Sat 00:00 UTC), 12 h max session.
    mixed_float16 uses T4 tensor cores. Default single-GPU faithful;
    --multi-gpu enables MirroredStrategy across 2 T4s (deviation:
    batch 8 is split across replicas)."""
    global STRATEGY
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                print(exc)
        print(f"GPUs ({len(gpus)}): {gpus}")
    else:
        print("No GPU — CPU mode (full training will be very slow; "
              "use --debug for a smoke run).")
    if multi_gpu and len(gpus) > 1:
        STRATEGY = tf.distribute.MirroredStrategy()
        print(f"MirroredStrategy ON: {STRATEGY.num_replicas_in_sync} "
              "replicas (batch split across GPUs — deviation from "
              "notebook single-GPU batch 8).")
    else:
        STRATEGY = None
        if multi_gpu:
            print("Multi-GPU requested but <2 GPUs visible; single GPU.")
    # Notebook: mixed_float16 globally, switched to float32 for classifier.
    tf.keras.mixed_precision.set_global_policy(
        "mixed_float16" if (mixed_precision and gpus) else "float32")
    tf.random.set_seed(seed)
    np.random.seed(seed)
    print("TF:", tf.__version__,
          "| policy:", tf.keras.mixed_precision.global_policy().name)
    print_quota_budget()
    return gpus


def strategy_scope():
    import contextlib
    return STRATEGY.scope() if STRATEGY is not None else \
        contextlib.nullcontext()


QUOTA_BUDGET = [  # (stage, est. GPU-hours on T4, checkpoint after)
    ("Setup + signal cache build", "0.2-0.5", "cache in /kaggle/working"),
    ("Classifier (1 seed)", "0.75-1.5", "ecg_weights.zip download"),
    ("TCN x3 (pretrain+finetune)", "0.75-1.5", "zip after EACH TCN"),
    ("Joint x3", "1.5-3.0", "zip after EACH joint"),
    ("Evaluation+Chapman+explain+benchmark", "0.25-0.5", "ecg_outputs.zip"),
    ("CORE TOTAL (1 seed)", "~3.5-7", "fits easily in 30 h/week"),
    ("Statistics/calibration/subgroups (CPU)", "~0 GPU", "from saved preds"),
    ("Selective ablations", "2-6", "per-ablation zip"),
    ("Extra seeds x2 (only if quota remains)", "7-14", "per-seed zip"),
]


def print_quota_budget() -> None:
    print("\nKaggle free-tier budget (T4 x2, ~30 GPU-h/week, resets "
          "Sat 00:00 UTC, 12 h/session; estimates):")
    for stage, hrs, ckpt in QUOTA_BUDGET:
        print(f"  {stage:<42} {hrs:>8} h   [{ckpt}]")
    print("  Stop/resume checkpoint between EVERY stage: download "
          "ecg_weights.zip, re-attach next session, rerun (finished "
          "stages are skipped).\n")


class EpochTimer(tf.keras.callbacks.Callback):
    """Print per-epoch time + projected remaining time for quota mgmt."""
    def __init__(self, label: str, total_epochs: int):
        super().__init__()
        self.label, self.total = label, total_epochs
        self.times: list[float] = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        dt = time.time() - self._t0
        self.times.append(dt)
        avg = float(np.mean(self.times))
        remaining = avg * max(0, self.total - epoch - 1)
        print(f"  [{self.label}] epoch {epoch + 1}/{self.total}: "
              f"{dt:.0f}s (avg {avg:.0f}s, projected remaining "
              f"{remaining / 60:.0f} min if no early stop)")


def free_mem() -> None:
    gc.collect()
    tf.keras.backend.clear_session()


def butter_highpass(sig, cutoff=0.5, fs=500, order=4):
    sos = butter(order, cutoff, btype="high", fs=fs, output="sos")
    return sosfiltfilt(sos, sig, axis=0).astype(np.float32)


# --------------------------------------------------------------------------
# Path discovery (FIX: auto-detect account variants)
# --------------------------------------------------------------------------
def _search_input(marker: str) -> list[Path]:
    base = Path("/kaggle/input")
    return sorted(base.rglob(marker)) if base.exists() else []


def find_ptbxl_root(explicit: str | None = None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("PTBXL_ROOT"):
        candidates.append(Path(os.environ["PTBXL_ROOT"]))
    for account in ("adityarangari", "adityarangari03"):
        candidates.append(Path(
            f"/kaggle/input/datasets/{account}/ecg-leads-and-patients"
            "/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
            "/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"))
    candidates += [Path("data/ptb-xl"), Path("../data/ptb-xl")]
    for cand in candidates:
        if (cand / "ptbxl_database.csv").exists():
            return cand
    for csv_path in _search_input("ptbxl_database.csv"):
        if (csv_path.parent / "records500").exists():
            return csv_path.parent
    raise FileNotFoundError(
        "PTB-XL not found. Attach adityarangari/ecg-leads-and-patients "
        "(or adityarangari03/...) on Kaggle, or pass --ptbxl-root.")


def find_ptb_dir(explicit: str | None = None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    for account in ("adityarangari", "adityarangari03"):
        candidates.append(Path(
            f"/kaggle/input/datasets/{account}/ecg-leads-and-patients"
            "/ptb-diagnostic-ecg-database-1.0.0"))
    candidates += [Path("/kaggle/input/ptb-diagnostic-ecg-database"),
                   Path("/kaggle/input/ptbdb"), Path("data/ptbdb")]
    for cand in candidates:
        if cand.exists() and any(cand.rglob("*.hea")):
            return cand
    for hea in _search_input("*.hea"):
        if "ptb-diagnostic" in str(hea) or "ptbdb" in str(hea):
            return hea.parent.parent
    return None


def find_chapman_dir(explicit: str | None = None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        Path("/kaggle/input/datasets/erarayamorenzomuten/"
             "chapmanshaoxing-12lead-ecg-database"),
        Path("/kaggle/input/china-12-lead-ecg-challenge-database"),
        Path("data/chapman"),
    ]
    for cand in candidates:
        if cand.exists() and any(cand.rglob("*.hea")):
            return cand
    for hea in _search_input("*.hea"):
        if "chapman" in str(hea).lower() or "china" in str(hea).lower():
            # Walk up to the dataset root (folder containing many .hea).
            return hea.parent
    return None


WEIGHT_FILES = (["clf_resnet_12lead.weights.h5"]
                + [f"tcn_rec_{c}.weights.h5" for c in RECON_CFGS]
                + [f"joint_tcn_{c}.weights.h5" for c in RECON_CFGS]
                + [f"joint_clf_{c}.weights.h5" for c in RECON_CFGS])


def find_weights_dir(explicit: str | None = None) -> Path | None:
    """Locate pretrained weights (Kaggle dataset 'ecg-weights' in __9)."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    for account in ("adityarangari", "adityarangari03"):
        candidates.append(Path(f"/kaggle/input/datasets/{account}/ecg-weights"))
        candidates.append(Path(f"/kaggle/input/datasets/{account}/ecg-model-weights"))
    candidates += [Path("/kaggle/input/ecg-weights"), Path("weights")]
    for cand in candidates:
        if cand.exists() and any(cand.rglob("*.weights.h5")):
            return cand
    for hit in _search_input("clf_resnet_12lead.weights.h5"):
        return hit.parent
    return None


def default_out_dir(explicit: str | None = None) -> Path:
    if explicit:
        out = Path(explicit)
    elif Path("/kaggle/working").exists():
        out = Path("/kaggle/working/ecg_outputs")
    else:
        out = Path("ecg_outputs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def stage_weights(out: Path, weights_dir: Path | None) -> list[str]:
    """Copy pretrained weights into OUT (as __9 cell 4). Returns present."""
    if weights_dir is not None:
        print(f"Pre-trained weights found at {weights_dir}")
        for src in sorted(weights_dir.rglob("*.weights.h5")):
            dst = out / src.name
            if not dst.exists():
                shutil.copy(str(src), str(dst))
                print(f"  Copied {src.name}")
    present = [f.name for f in sorted(out.glob("*.weights.h5"))]
    print(f"Cached weights ({len(present)}): {present or 'none'}")
    return present


# --------------------------------------------------------------------------
# Data: labels, splits, norm stats, tf.data loaders (faithful to __9)
# --------------------------------------------------------------------------
class ECGData:
    def __init__(self, ptbxl_root: Path, diagnostic_mode: str = "superclass",
                 debug: bool = False, debug_n: int = 100,
                 faithful_drop_remainder: bool = False,
                 cache_dir: Path | None = None, use_cache: bool = True):
        self.root = ptbxl_root
        self.records_dir = ptbxl_root / "records500"
        self.diagnostic_mode = diagnostic_mode
        self.faithful_drop_remainder = faithful_drop_remainder
        meta = pd.read_csv(ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
        meta["scp_codes"] = meta["scp_codes"].apply(eval)  # as original
        scp_df = pd.read_csv(ptbxl_root / "scp_statements.csv", index_col=0)
        self.scp_df = scp_df

        def diagnostic_labels(scp_dict):
            labels = set()
            for code in scp_dict:
                if code in scp_df.index:
                    if diagnostic_mode == "superclass":
                        value = scp_df.loc[code, "diagnostic_class"]
                        if isinstance(value, str) and value.strip():
                            labels.add(value.strip())
                    else:  # statements44: DIFFERENT TASK, flag-labelled
                        try:
                            if float(scp_df.loc[code, "diagnostic"]) == 1.0:
                                labels.add(code)
                        except (ValueError, TypeError):
                            pass
            return list(labels)

        def flag_labels(column):
            def getter(scp_dict):
                labels = set()
                for code in scp_dict:
                    if code in scp_df.index:
                        try:
                            if float(scp_df.loc[code, column]) == 1.0:
                                labels.add(code)
                        except (ValueError, TypeError):
                            pass
                return list(labels)
            return getter

        meta["diag"] = meta["scp_codes"].apply(diagnostic_labels)
        meta["form"] = meta["scp_codes"].apply(flag_labels("form"))
        meta["rhythm"] = meta["scp_codes"].apply(flag_labels("rhythm"))
        for col in COLS:
            n = len({lbl for row in meta[col] for lbl in row})
            print(f"  {col}: {n} classes")
        self.meta = meta
        self.clf_train_df = meta[meta.strat_fold <= 8]
        self.rec_train_df = meta[(meta.strat_fold >= 7) & (meta.strat_fold <= 8)]
        self.val_df = meta[meta.strat_fold == 9]
        self.test_df = meta[meta.strat_fold == 10]
        if debug:
            self.clf_train_df = self.clf_train_df.iloc[:debug_n]
            self.rec_train_df = self.rec_train_df.iloc[:debug_n]
            self.val_df = self.val_df.iloc[:max(16, debug_n // 4)]
            self.test_df = self.test_df.iloc[:max(16, debug_n // 4)]
        print(f"Clf train:{len(self.clf_train_df)} Rec train:"
              f"{len(self.rec_train_df)} Val:{len(self.val_df)} "
              f"Test:{len(self.test_df)}")

        self.mlbs, self.Y_te = {}, {}
        for task, col in zip(TASKS, COLS):
            mlb = MultiLabelBinarizer()
            mlb.fit(meta[col])
            self.mlbs[task] = mlb
            self.Y_te[task] = mlb.transform(self.test_df[col]).astype(np.float32)
            print(f"  {task}: {len(mlb.classes_)} classes "
                  f"{list(mlb.classes_) if task == 'diagnostic' else ''}")
        self.task_classes = {t: len(self.mlbs[t].classes_) for t in TASKS}
        self.statements = {t: list(self.mlbs[t].classes_) for t in TASKS}
        print("task_classes:", self.task_classes)
        if diagnostic_mode == "statements44":
            print("WARNING: 44-statement diagnostic mode is a DIFFERENT task "
                  "from the notebook/manuscript numbers (5 superclasses). "
                  "AUCs will not be comparable; retraining required.")

        print("Computing norm stats (500-sample subsets, seed 42)...")
        self.mu_clf, self.std_clf = self._norm_stats(self.clf_train_df, False)
        self.mu_rec, self.std_rec = self._norm_stats(self.rec_train_df, True)
        print("Norm stats done.")
        # Efficiency (free-Kaggle quota): cache preprocessed signals as
        # float16 memmaps so epochs don't re-read WFDB + re-filter every
        # record. Tiny precision deviation vs float32 WFDB reads;
        # --no-cache restores exact notebook loading.
        self._pos = {ecg_id: i for i, ecg_id in enumerate(meta.index)}
        self._cache_raw = self._cache_filt = None
        if use_cache and not debug:
            if cache_dir is None:
                cache_dir = (Path("/kaggle/working/ecg_cache")
                             if Path("/kaggle/working").exists()
                             else Path("ecg_cache"))
            self._build_or_load_cache(Path(cache_dir))

    def _build_or_load_cache(self, cache_dir: Path) -> None:
        import json as _json
        import wfdb
        cache_dir.mkdir(parents=True, exist_ok=True)
        n = len(self.meta)
        shape = (n, SEQ_LEN, 12)
        meta_path = cache_dir / "cache_meta.json"
        raw_path = cache_dir / "ptbxl_raw_f16.npy"
        filt_path = cache_dir / "ptbxl_filt_f16.npy"
        if meta_path.exists() and raw_path.exists() and filt_path.exists():
            info = _json.loads(meta_path.read_text())
            if info.get("n") == n and info.get("seq_len") == SEQ_LEN:
                self._cache_raw = np.load(raw_path, mmap_mode="r")
                self._cache_filt = np.load(filt_path, mmap_mode="r")
                print(f"Signal cache loaded from {cache_dir} "
                      f"({n} records, float16 memmap).")
                return
        print(f"Building signal cache in {cache_dir} ({n} records; "
              "one-time WFDB read + Butterworth filter, ~10-25 min CPU "
              "estimate, saves far more across epochs)...")
        t0 = time.time()
        raw = np.lib.format.open_memmap(raw_path, mode="w+",
                                        dtype=np.float16, shape=shape)
        filt = np.lib.format.open_memmap(filt_path, mode="w+",
                                         dtype=np.float16, shape=shape)
        for i, (_, row) in enumerate(self.meta.iterrows()):
            try:
                sig = wfdb.rdrecord(self._record_path(row.filename_hr)) \
                    .p_signal.astype(np.float32)[:SEQ_LEN]
                if sig.shape[0] < SEQ_LEN:
                    sig = np.pad(sig, ((0, SEQ_LEN - sig.shape[0]), (0, 0)))
            except Exception:
                sig = np.zeros((SEQ_LEN, 12), np.float32)
            raw[i] = sig.astype(np.float16)
            filt[i] = butter_highpass(sig).astype(np.float16)
            if (i + 1) % 2000 == 0:
                elapsed = time.time() - t0
                print(f"  cache {i + 1}/{n} ({elapsed:.0f}s, projected "
                      f"{elapsed / (i + 1) * n / 60:.0f} min total)")
        raw.flush(); filt.flush()
        meta_path.write_text(_json.dumps({"n": n, "seq_len": SEQ_LEN}))
        self._cache_raw = np.load(raw_path, mmap_mode="r")
        self._cache_filt = np.load(filt_path, mmap_mode="r")
        print(f"Signal cache built in {(time.time() - t0) / 60:.1f} min. "
              "Tip: Save Version / download cache to reuse next session "
              "instead of rebuilding.")

    def _record_path(self, filename_hr: str) -> str:
        parts = Path(filename_hr).parts
        rel = Path(*parts[1:]) if parts[0] == "records500" else Path(filename_hr)
        return str(self.records_dir / rel)

    def _norm_stats(self, df, apply_filter: bool, n: int = 500):
        import wfdb

        sub = df.sample(min(n, len(df)), random_state=42)
        chunks = []
        for _, row in sub.iterrows():
            try:
                sig = wfdb.rdrecord(self._record_path(row.filename_hr)) \
                    .p_signal.astype(np.float32)[:SEQ_LEN]
                if sig.shape[0] < SEQ_LEN:
                    sig = np.pad(sig, ((0, SEQ_LEN - sig.shape[0]), (0, 0)))
                if apply_filter:
                    sig = butter_highpass(sig)
                chunks.append(sig)
            except Exception:
                pass
        data = np.stack(chunks)
        return (data.mean(axis=(0, 1), keepdims=True).astype(np.float32),
                data.std(axis=(0, 1), keepdims=True).astype(np.float32) + 1e-8)

    def make_dataset(self, df, apply_filter: bool = False, input_idx=None,
                     target_idx=None, norm_mu=None, norm_std=None,
                     batch: int = BATCH, shuffle: bool = False,
                     for_reconstruction: bool = False):
        import wfdb

        use_cache = self._cache_raw is not None
        if use_cache:
            keys = np.array([self._pos[i] for i in df.index], dtype=np.int64)
        else:
            keys = [self._record_path(row.filename_hr)
                    for _, row in df.iterrows()]
        mu = norm_mu[0, 0] if norm_mu is not None else np.zeros(12, np.float32)
        std = norm_std[0, 0] if norm_std is not None else np.ones(12, np.float32)
        n_in = len(input_idx) if input_idx is not None else 12
        n_tgt = len(target_idx) if target_idx is not None else 12
        records_dir = self.records_dir

        def read_signal(key):
            if use_cache:
                cache = self._cache_filt if apply_filter else self._cache_raw
                sig = np.asarray(cache[int(key)], dtype=np.float32)
            else:
                rec = wfdb.rdrecord(key.decode())
                sig = rec.p_signal.astype(np.float32)[:SEQ_LEN]
                if sig.shape[0] < SEQ_LEN:
                    sig = np.pad(sig, ((0, SEQ_LEN - sig.shape[0]), (0, 0)))
                if apply_filter:
                    sig = butter_highpass(sig)  # filter raw, then normalise
            return np.clip((sig - mu) / std, -10.0, 10.0)

        if for_reconstruction:
            def load_rec(fname):
                def _read(f):
                    sig = read_signal(f)
                    inp = sig[:, input_idx] if input_idx is not None else sig
                    tgt = sig[:, target_idx] if target_idx is not None else sig
                    return inp.astype(np.float32), tgt.astype(np.float32)
                inp, tgt = tf.numpy_function(_read, [fname],
                                             [tf.float32, tf.float32])
                inp.set_shape([SEQ_LEN, n_in])
                tgt.set_shape([SEQ_LEN, n_tgt])
                return inp, tgt
            ds = tf.data.Dataset.from_tensor_slices(keys)
            map_fn = load_rec
        else:
            yd = self.mlbs["diagnostic"].transform(df["diag"]).astype(np.float32)
            yf = self.mlbs["form"].transform(df["form"]).astype(np.float32)
            yr = self.mlbs["rhythm"].transform(df["rhythm"]).astype(np.float32)

            def load_clf(fname, yd_, yf_, yr_):
                def _read(f):
                    sig = read_signal(f)
                    return (sig[:, input_idx] if input_idx is not None
                            else sig).astype(np.float32)
                inp = tf.numpy_function(_read, [fname], tf.float32)
                inp.set_shape([SEQ_LEN, n_in])
                return inp, {"diagnostic": yd_, "form": yf_, "rhythm": yr_}
            ds = tf.data.Dataset.from_tensor_slices((keys, yd, yf, yr))
            map_fn = load_clf

        if shuffle:
            ds = ds.shuffle(len(keys), reshuffle_each_iteration=True, seed=42)
        ds = ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
        if shuffle and not for_reconstruction:
            ds = ds.map(augment_ecg, num_parallel_calls=tf.data.AUTOTUNE)
        # FIX: notebook used drop_remainder=True everywhere, truncating the
        # test set to 2192. Keep it for training; drop it for evaluation.
        drop = True if shuffle else self.faithful_drop_remainder
        return ds.batch(batch, drop_remainder=drop).prefetch(tf.data.AUTOTUNE)

    def make_joint_dataset(self, df, cfg, batch: int = BATCH,
                           shuffle: bool = False, seed: int = 42):
        import wfdb

        input_idx = LIMB_IDX + cfg["obs_chest_idx"]
        ri = cfg["rec_chest_idx"]
        mu_r, std_r = self.mu_rec[0, 0], self.std_rec[0, 0]
        yd = self.mlbs["diagnostic"].transform(df["diag"]).astype(np.float32)
        yf = self.mlbs["form"].transform(df["form"]).astype(np.float32)
        yr = self.mlbs["rhythm"].transform(df["rhythm"]).astype(np.float32)
        use_cache = self._cache_raw is not None
        if use_cache:
            keys = np.array([self._pos[i] for i in df.index], dtype=np.int64)
        else:
            keys = [self._record_path(row.filename_hr)
                    for _, row in df.iterrows()]

        def load_joint(fname, yd_, yf_, yr_):
            def _read(f):
                if use_cache:
                    sig = np.asarray(self._cache_filt[int(f)],
                                     dtype=np.float32)
                else:
                    rec = wfdb.rdrecord(f.decode())
                    sig = rec.p_signal.astype(np.float32)[:SEQ_LEN]
                    if sig.shape[0] < SEQ_LEN:
                        sig = np.pad(sig, ((0, SEQ_LEN - sig.shape[0]),
                                           (0, 0)))
                    sig = butter_highpass(sig)
                sig = np.clip((sig - mu_r) / std_r, -10.0, 10.0)
                return (sig[:, input_idx].astype(np.float32),
                        sig[:, ri].astype(np.float32))
            inp, tgt = tf.numpy_function(_read, [fname],
                                         [tf.float32, tf.float32])
            inp.set_shape([SEQ_LEN, cfg["n_in"]])
            tgt.set_shape([SEQ_LEN, cfg["n_out"]])
            return (inp, tgt), {"diagnostic": yd_, "form": yf_, "rhythm": yr_}

        ds = tf.data.Dataset.from_tensor_slices((keys, yd, yf, yr))
        if shuffle:
            ds = ds.shuffle(len(keys), reshuffle_each_iteration=True, seed=seed)
        drop = True if shuffle else self.faithful_drop_remainder
        return (ds.map(load_joint, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(batch, drop_remainder=drop)
                .prefetch(tf.data.AUTOTUNE))


def augment_ecg(x, y):
    """Notebook augmentation: amplitude 0.8-1.2, Gaussian noise 0.01,
    sinusoidal wander 0.1-0.5 Hz amp <=0.05, clip +-10. Train only."""
    scale = tf.random.uniform([], 0.8, 1.2)
    x = x * scale
    x = x + tf.cast(tf.random.normal(tf.shape(x), stddev=0.01), x.dtype)
    seq_len, n_leads = tf.shape(x)[0], tf.shape(x)[1]
    t = tf.cast(tf.range(seq_len), tf.float32) / 500.0
    freq = tf.random.uniform([], 0.1, 0.5)
    phase = tf.random.uniform([], 0.0, 6.28318)
    amp = tf.random.uniform([], 0.0, 0.05)
    wander = amp * tf.math.sin(2.0 * 3.14159 * freq * t + phase)
    wander = tf.tile(tf.cast(wander[:, tf.newaxis], x.dtype), [1, n_leads])
    x = tf.clip_by_value(x + wander, -10.0, 10.0)
    return x, y


# --------------------------------------------------------------------------
# Models (faithful architectures)
# --------------------------------------------------------------------------
def focal_bce(gamma: float = 2.0, alpha: float = 0.25, smoothing: float = 0.05):
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-6, 1 - 1e-6)
        if smoothing > 0:
            y_true = y_true * (1 - smoothing) + smoothing / 2.0
        bce = -(y_true * tf.math.log(y_pred)
                + (1 - y_true) * tf.math.log(1 - y_pred))
        bce = tf.where(tf.math.is_finite(bce), bce, tf.zeros_like(bce))
        p_t = tf.clip_by_value(y_true * y_pred + (1 - y_true) * (1 - y_pred),
                               1e-6, 1.0)
        loss = tf.reduce_mean(alpha * tf.pow(1.0 - p_t, gamma) * bce)
        return tf.where(tf.math.is_finite(loss), loss, tf.zeros_like(loss))
    return loss_fn


def tcn_residual_block(x, filters, kernel_size, dilation_rate, dropout=0.2):
    shortcut = x
    x = layers.Conv1D(filters, kernel_size, padding="causal",
                      dilation_rate=dilation_rate)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters, kernel_size, padding="causal",
                      dilation_rate=dilation_rate)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout)(x)
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same")(shortcut)
    return layers.Add()([x, shortcut])


def build_tcn_reconstructor(n_input_leads, n_output_leads, seq_len=SEQ_LEN):
    """TCN: 1x1 projection to 64, blocks dilation 1,2,4,8,16 (single
    stack), Dense(64) head. Receptive field 248 timesteps (notebook
    docstring correct; manuscript 311/600/1000+ wrong)."""
    inp = Input(shape=(seq_len, n_input_leads), name="ecg_input")
    x = layers.Conv1D(64, 1, padding="same")(inp)
    for dilation in [1, 2, 4, 8, 16]:
        x = tcn_residual_block(x, filters=64, kernel_size=5,
                               dilation_rate=dilation, dropout=0.2)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_output_leads, activation="linear",
                       dtype="float32", name="recon")(x)
    return Model(inp, out, name=f"TCN_Rec_{n_input_leads}in_{n_output_leads}out")


def resnet1d_block(x, filters, kernel_size=15, dropout=0.2):
    residual = layers.Conv1D(filters, 1, padding="same")(x)
    residual = layers.BatchNormalization()(residual)
    x = layers.Conv1D(filters, kernel_size, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters, kernel_size, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, residual])
    return layers.Activation("relu")(x)


def build_resnet1d_classifier(n_leads=12, task_classes=None):
    """ResNet1D (notebook name build_efficient_classifier; no depthwise).
    Stem Conv64 k15, stages [(64,2),(128,2),(128,2),(256,2),(256,2),
    (512,1)], MaxPool2 after each stage, GAP, Dropout0.5, Dense256,
    Dropout0.3, sigmoid heads."""
    inp = Input(shape=(SEQ_LEN, n_leads), name="ecg_input")
    x = layers.Conv1D(64, 15, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for filters, n_blocks in [(64, 2), (128, 2), (128, 2),
                              (256, 2), (256, 2), (512, 1)]:
        for _ in range(n_blocks):
            x = resnet1d_block(x, filters)
        x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = {}
    for task, n_cls in task_classes.items():
        out = layers.Dense(n_cls, name=f"{task}_logits")(x)
        outputs[task] = layers.Activation("sigmoid", dtype="float32",
                                          name=task)(out)
    return Model(inp, outputs, name=f"ResNet1D_{n_leads}lead")


# Notebook name kept as alias.
build_efficient_classifier = build_resnet1d_classifier


def assemble_12lead_tf(x_input, pred_chest, cfg, mu_r, std_r, mu_c, std_c):
    """Assemble 12-lead in classifier normalisation space (rec->clf
    conversion), as notebook JointECGModel."""
    leads_out = [None] * 12
    for j, li in enumerate(LIMB_IDX):
        raw = x_input[:, :, j] * std_r[0, 0, li] + mu_r[0, 0, li]
        leads_out[li] = (raw - mu_c[0, 0, li]) / std_c[0, 0, li]
    for j, li in enumerate(cfg["obs_chest_idx"]):
        raw = x_input[:, :, 6 + j] * std_r[0, 0, li] + mu_r[0, 0, li]
        leads_out[li] = (raw - mu_c[0, 0, li]) / std_c[0, 0, li]
    for j, li in enumerate(cfg["rec_chest_idx"]):
        raw = pred_chest[:, :, j] * std_r[0, 0, li] + mu_r[0, 0, li]
        leads_out[li] = (raw - mu_c[0, 0, li]) / std_c[0, 0, li]
    return tf.stack(leads_out, axis=-1)


def assemble_12lead_np(x_input, pred_chest, cfg, data: ECGData):
    n = x_input.shape[0]
    full = np.zeros((n, SEQ_LEN, 12), dtype=np.float32)
    for j, li in enumerate(LIMB_IDX):
        full[:, :, li] = (x_input[:, :, j] * data.std_rec[0, 0, li]
                          + data.mu_rec[0, 0, li] - data.mu_clf[0, 0, li]) \
            / data.std_clf[0, 0, li]
    for j, li in enumerate(cfg["obs_chest_idx"]):
        full[:, :, li] = (x_input[:, :, 6 + j] * data.std_rec[0, 0, li]
                          + data.mu_rec[0, 0, li] - data.mu_clf[0, 0, li]) \
            / data.std_clf[0, 0, li]
    for j, li in enumerate(cfg["rec_chest_idx"]):
        full[:, :, li] = (pred_chest[:, :, j] * data.std_rec[0, 0, li]
                          + data.mu_rec[0, 0, li] - data.mu_clf[0, 0, li]) \
            / data.std_clf[0, 0, li]
    return full


class JointECGModel(keras.Model):
    """Loss = 0.3 * MSE(recon) + 0.7 * sum-task focal BCE (notebook)."""

    def __init__(self, reconstructor, classifier, cfg, data: ECGData,
                 lambda_r=0.3, lambda_c=0.7):
        super().__init__()
        self.reconstructor = reconstructor
        self.classifier = classifier
        self.cfg = cfg
        self.mu_r, self.std_r = data.mu_rec, data.std_rec
        self.mu_c, self.std_c = data.mu_clf, data.std_clf
        self.lambda_r, self.lambda_c = lambda_r, lambda_c
        self.focal = focal_bce(smoothing=0.05)

    def call(self, inputs, training=False):
        x_input, _y_target = inputs
        pred_chest = self.reconstructor(x_input, training=training)
        x12 = assemble_12lead_tf(x_input, pred_chest, self.cfg,
                                 self.mu_r, self.std_r,
                                 self.mu_c, self.std_c)
        return pred_chest, self.classifier(x12, training=training)

    def train_step(self, data):
        (x_input, y_target), y_labels = data
        with tf.GradientTape() as tape:
            pred_chest, clf_out = self((x_input, y_target), training=True)
            loss_recon = tf.reduce_mean(tf.square(pred_chest - y_target))
            loss_clf = tf.add_n([self.focal(y_labels[t], clf_out[t])
                                 for t in TASKS])
            total = self.lambda_r * loss_recon + self.lambda_c * loss_clf
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {"loss": total, "loss_recon": loss_recon, "loss_clf": loss_clf}


def safe_macro_auc(y_true, y_pred) -> float:
    n = min(y_true.shape[0], y_pred.shape[0])
    y_true, y_pred = y_true[:n], y_pred[:n]
    scores = []
    for i in range(min(y_true.shape[1], y_pred.shape[1])):
        col_sum = y_true[:, i].sum()
        if col_sum == 0 or col_sum == n:
            continue
        try:
            scores.append(roc_auc_score(y_true[:, i], y_pred[:, i]))
        except Exception:
            pass
    return float(np.mean(scores)) if scores else float("nan")


def per_class_aucs(pred_dict, y_dict) -> np.ndarray:
    scores = []
    for task in TASKS:
        y_t, p_t = y_dict[task], pred_dict[task]
        n = min(y_t.shape[0], p_t.shape[0])
        y_t, p_t = y_t[:n], p_t[:n]
        for cls_idx in range(y_t.shape[1]):
            col = y_t[:, cls_idx]
            if 0 < col.sum() < n:
                try:
                    scores.append(roc_auc_score(col, p_t[:, cls_idx]))
                except Exception:
                    pass
    return np.array(scores)


def holm_adjust(pvals: list[float]) -> list[float]:
    try:
        from statsmodels.stats.multitest import multipletests
        return [float(p) for p in multipletests(pvals, method="holm")[1]]
    except ImportError:
        order = np.argsort(pvals)
        adjusted = np.empty(len(pvals))
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (len(pvals) - rank) * pvals[idx])
            adjusted[idx] = min(1.0, running)
        return adjusted.tolist()


# --------------------------------------------------------------------------
# Training (faithful hyperparameters; skip if weights exist)
# --------------------------------------------------------------------------
class SkipNanEarlyStopping(tf.keras.callbacks.Callback):
    def __init__(self, patience=5):
        super().__init__()
        self.patience, self.best, self.wait = patience, np.inf, 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        val_loss = (logs or {}).get("val_loss", np.nan)
        if np.isnan(val_loss):
            print(f"  Epoch {epoch + 1}: val_loss=nan — skipping")
            return
        if val_loss < self.best:
            self.best, self.wait = val_loss, 0
            self.best_weights = self.model.get_weights()
            print(f"  Epoch {epoch + 1}: val_loss improved to {val_loss:.4f}")
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True
                if self.best_weights is not None:
                    self.model.set_weights(self.best_weights)
                print(f"  Early stop. Best val_loss={self.best:.4f}")


def save_and_backup(model, wpath: Path, out: Path) -> None:
    model.save_weights(str(wpath))
    print(f"  Saved -> {wpath.name}")
    zip_base = out.parent / "ecg_weights" if out.parent.name != "" \
        else Path("ecg_weights")
    try:
        shutil.make_archive(str(zip_base), "zip", str(out))
    except Exception as exc:
        print(f"  (zip backup skipped: {exc})")


def train_classifier(data: ECGData, out: Path, epochs: int = 30,
                     force: bool = False):
    """Float32 policy for classifier (mixed_float16 NaN-on-reload issue)."""
    tf.keras.mixed_precision.set_global_policy("float32")
    wpath = out / "clf_resnet_12lead.weights.h5"
    clf = build_resnet1d_classifier(12, data.task_classes)
    clf.compile(optimizer=Adam(0.001),
                loss={t: focal_bce(smoothing=0.05) for t in TASKS})
    history = None
    if wpath.exists() and not force:
        clf.load_weights(str(wpath))
        print("  Loaded cached classifier weights (float32).")
    else:
        ds_tr = data.make_dataset(data.clf_train_df, norm_mu=data.mu_clf,
                                  norm_std=data.std_clf, shuffle=True)
        ds_v = data.make_dataset(data.val_df, norm_mu=data.mu_clf,
                                 norm_std=data.std_clf)
        hist = clf.fit(ds_tr, validation_data=ds_v, epochs=epochs,
                       callbacks=[SkipNanEarlyStopping(patience=5),
                           EpochTimer('classifier', epochs)],
                       verbose=1)
        history = {k: [float(v) for v in vals]
                   for k, vals in hist.history.items()}
        save_and_backup(clf, wpath, out)
    return clf, history


def load_ptb_signals(ptb_dir: Path) -> np.ndarray | None:
    import wfdb

    records = []
    for hea in sorted(ptb_dir.rglob("*.hea")):
        try:
            rec = wfdb.rdrecord(str(hea.with_suffix("")))
            sig = rec.p_signal
            if sig is None or sig.shape[1] < 12:
                continue
            sig = sig[:, :12]
            step = int(rec.fs // 500) if rec.fs and rec.fs > 500 else 1
            sig = sig[::step].astype(np.float32)[:SEQ_LEN]
            if sig.shape[0] < SEQ_LEN:
                sig = np.pad(sig, ((0, SEQ_LEN - sig.shape[0]), (0, 0)))
            records.append(sig)
        except Exception:
            pass
    if not records:
        return None
    return np.stack(records)


def train_reconstructor(data: ECGData, out: Path, name: str, cfg: dict,
                        x_ptb_n: np.ndarray | None, epochs: int = 20,
                        force: bool = False):
    wpath = out / f"tcn_rec_{name}.weights.h5"
    model = build_tcn_reconstructor(cfg["n_in"], cfg["n_out"])
    history = {}
    if wpath.exists() and not force:
        model.load_weights(str(wpath))
        print("  Loaded cached weights.")
        return model, history
    model.compile(optimizer=Adam(1e-3), loss="mse")
    input_idx = LIMB_IDX + cfg["obs_chest_idx"]
    if x_ptb_n is not None:
        print("  Step 1/2: PTB pre-training (20 epochs)...")
        x_in = x_ptb_n[:, :, input_idx].astype(np.float32)
        x_out = x_ptb_n[:, :, cfg["rec_chest_idx"]].astype(np.float32)
        n_ptb = len(x_in)
        perm = np.random.permutation(n_ptb)  # seed fixed in setup()
        n_tr, n_v = int(0.70 * n_ptb), int(0.15 * n_ptb)
        ds_tr = (tf.data.Dataset.from_tensor_slices(
            (x_in[perm[:n_tr]], x_out[perm[:n_tr]]))
            .shuffle(n_tr, seed=42).batch(BATCH).prefetch(tf.data.AUTOTUNE))
        ds_v = (tf.data.Dataset.from_tensor_slices(
            (x_in[perm[n_tr:n_tr + n_v]], x_out[perm[n_tr:n_tr + n_v]]))
            .batch(BATCH).prefetch(tf.data.AUTOTUNE))
        hist = model.fit(ds_tr, validation_data=ds_v, epochs=20,
                         callbacks=[EarlyStopping(
                             patience=5, restore_best_weights=True),
                             EpochTimer(f"{name} PTB pretrain", 20)],
                         verbose=1)
        history["ptb_pretrain"] = {k: [float(v) for v in vals]
                                   for k, vals in hist.history.items()}
        del ds_tr, ds_v, x_in, x_out
        gc.collect()
    else:
        print("  Step 1/2: PTB skipped (not attached).")
    print("  Step 2/2: PTB-XL fine-tuning (folds 7-8)...")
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
                     callbacks=[EarlyStopping(patience=8,
                                              restore_best_weights=True),
                                EpochTimer(f"{name} finetune", epochs)],
                     verbose=1)
    history["ptbxl_finetune"] = {k: [float(v) for v in vals]
                                 for k, vals in hist.history.items()}
    save_and_backup(model, wpath, out)
    return model, history


def train_joint(data: ECGData, out: Path, name: str, cfg: dict,
                epochs: int = 30, force: bool = False):
    wpath_r = out / f"joint_tcn_{name}.weights.h5"
    wpath_c = out / f"joint_clf_{name}.weights.h5"
    rec_j = build_tcn_reconstructor(cfg["n_in"], cfg["n_out"])
    clf_j = build_resnet1d_classifier(12, data.task_classes)
    joint = JointECGModel(rec_j, clf_j, cfg, data)
    joint.compile(optimizer=Adam(5e-5))
    history = []
    if wpath_r.exists() and wpath_c.exists() and not force:
        rec_j.load_weights(str(wpath_r))
        clf_j.load_weights(str(wpath_c))
        print("  Loaded joint weights from cache.")
        return {"rec": rec_j, "clf": clf_j}, history
    standalone_w = out / f"tcn_rec_{name}.weights.h5"
    if standalone_w.exists():
        rec_j.load_weights(str(standalone_w))
        print("  Warm-started TCN.")
    clf_w = out / "clf_resnet_12lead.weights.h5"
    if clf_w.exists():
        try:
            clf_j.load_weights(str(clf_w))
            print("  Warm-started classifier.")
        except Exception as exc:
            print(f"  Classifier warm-start skipped: {exc}")
    ds_tr = data.make_joint_dataset(data.rec_train_df, cfg, shuffle=True)
    ds_v = data.make_joint_dataset(data.val_df, cfg)
    best_val, patience_cnt = np.inf, 0
    best_w_r, best_w_c = rec_j.get_weights(), clf_j.get_weights()
    focal = focal_bce(smoothing=0.05)
    epoch_times = []
    for epoch in range(epochs):
        t_epoch = time.time()
        hist = joint.fit(ds_tr, epochs=1, verbose=0)
        val_losses = []
        for (xb, yb), yl in ds_v:
            pred_chest, clf_out = joint((xb, yb), training=False)
            recon_loss = tf.reduce_mean(tf.square(
                tf.cast(pred_chest, tf.float32) - tf.cast(yb, tf.float32)))
            clf_loss = tf.add_n([focal(yl[t], clf_out[t]) for t in TASKS])
            value = float((0.3 * recon_loss + 0.7 * clf_loss).numpy())
            if np.isfinite(value):
                val_losses.append(value)
        val_loss = float(np.mean(val_losses)) if val_losses else np.inf
        train_loss = float(hist.history["loss"][0])
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "val_loss": val_loss})
        epoch_times.append(time.time() - t_epoch)
        avg_t = float(np.mean(epoch_times))
        print(f"  Epoch {epoch + 1:02d}/{epochs} — train={train_loss:.4f} "
              f"val={val_loss:.4f} | {epoch_times[-1]:.0f}s "
              f"(avg {avg_t:.0f}s, projected remaining "
              f"{avg_t * max(0, epochs - epoch - 1) / 60:.0f} min)")
        if val_loss < best_val:
            best_val, patience_cnt = val_loss, 0
            best_w_r, best_w_c = rec_j.get_weights(), clf_j.get_weights()
            # FIX/resumability: checkpoint best-so-far joint weights + zip
            # on every improvement, so a Kaggle timeout mid-joint-training
            # does not lose progress (notebook only saved at the end).
            rec_j.save_weights(str(wpath_r))
            clf_j.save_weights(str(wpath_c))
            try:
                shutil.make_archive(str(out.parent / "ecg_weights"),
                                    "zip", str(out))
            except Exception:
                pass
        else:
            patience_cnt += 1
            if patience_cnt >= 7:
                print(f"  Early stop at epoch {epoch + 1}")
                break
    rec_j.set_weights(best_w_r)
    clf_j.set_weights(best_w_c)
    save_and_backup(rec_j, wpath_r, out)
    save_and_backup(clf_j, wpath_c, out)
    return {"rec": rec_j, "clf": clf_j}, history


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def predict_classifier(clf, data: ECGData) -> dict:
    ds_te = data.make_dataset(data.test_df, norm_mu=data.mu_clf,
                              norm_std=data.std_clf)
    raw = clf.predict(ds_te, verbose=0)
    if isinstance(raw, dict):
        return {t: raw[t] for t in TASKS}
    return {t: raw[i] for i, t in enumerate(TASKS)}


def recon_metrics(model, data: ECGData, cfg: dict) -> dict:
    input_idx = LIMB_IDX + cfg["obs_chest_idx"]
    ds_te = data.make_dataset(data.test_df, apply_filter=True,
                              input_idx=input_idx,
                              target_idx=cfg["rec_chest_idx"],
                              norm_mu=data.mu_rec, norm_std=data.std_rec,
                              for_reconstruction=True)
    y_preds, y_trues, x_ins = [], [], []
    for xb, yb in ds_te:
        y_preds.append(model(xb, training=False).numpy())
        y_trues.append(yb.numpy())
        x_ins.append(xb.numpy())
    pred = np.concatenate(y_preds)
    y_true = np.concatenate(y_trues)
    per_lead = {}
    for li_idx, li in enumerate(cfg["rec_chest_idx"]):
        yt, yp = y_true[:, :, li_idx], pred[:, :, li_idx]
        r2 = 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
        std_l = float(data.std_rec[0, 0, li])
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)) * std_l)
        nrmse = float((np.sqrt(np.mean((yt - yp) ** 2, axis=1)) * std_l
                       / (np.abs(yt).max(axis=1) * std_l + 1e-8)).mean())
        per_lead[cfg["rec_chest"][li_idx]] = {"R2": float(r2), "RMSE": rmse,
                                              "NRMSE": nrmse}
    mean = {k: float(np.mean([per_lead[l][k] for l in cfg["rec_chest"]]))
            for k in ("R2", "RMSE", "NRMSE")}
    return {"per_lead": per_lead, "mean": mean, "n_test": int(len(y_true)),
            "_pred": pred, "_true": y_true, "_x_in": np.concatenate(x_ins)}


def joint_classification(rec_j, clf_j, data: ECGData, cfg: dict,
                         x_in: np.ndarray, pred_chest: np.ndarray) -> dict:
    x12 = assemble_12lead_np(x_in, pred_chest, cfg, data)
    preds = []
    for i in range(0, len(x12), BATCH):
        batch = tf.constant(x12[i:i + BATCH])
        preds.append({t: clf_j(batch, training=False)[t].numpy()
                      for t in TASKS})
    pred_rec = {t: np.concatenate([p[t] for p in preds]) for t in TASKS}
    aucs = {t: safe_macro_auc(data.Y_te[t], pred_rec[t]) for t in TASKS}
    return {"aucs": aucs, "pred": pred_rec}


def evaluate_chapman(joint_models: dict, data: ECGData,
                     chapman_dir: Path, max_records: int = 2000) -> dict:
    """First 2000 sorted .hea records (as __9). FIX: filter raw mV then
    normalise with rec stats, consistent with PTB-XL loader (notebook
    normalised then filtered; R2 may shift slightly)."""
    import wfdb

    records, record_ids = [], []
    for hea in sorted(chapman_dir.rglob("*.hea"))[:max_records]:
        try:
            rec = wfdb.rdrecord(str(hea.with_suffix("")))
            sig = rec.p_signal.astype(np.float32)
            if rec.fs and rec.fs != 500:
                sig = sig[::int(rec.fs / 500)]
            sig = sig[:SEQ_LEN]
            if sig.shape[0] < SEQ_LEN:
                sig = np.pad(sig, ((0, SEQ_LEN - sig.shape[0]), (0, 0)))
            if sig.shape[1] == 12:
                records.append(sig)
                record_ids.append(hea.stem)
        except Exception:
            pass
    x_chap = np.stack(records)
    print(f"Chapman records loaded: {x_chap.shape}")
    x_filt = np.stack([butter_highpass(x_chap[i])
                       for i in range(len(x_chap))])
    x_norm = np.clip((x_filt - data.mu_rec) / data.std_rec, -10.0, 10.0)
    results = {"n_records": int(len(x_chap)), "record_ids": record_ids,
               "selection": "first 2000 sorted .hea (as notebook __9)"}
    for name, cfg in RECON_CFGS.items():
        rec_j = joint_models[name]["rec"]
        x_in = x_norm[:, :, LIMB_IDX + cfg["obs_chest_idx"]]
        x_tgt = x_norm[:, :, cfg["rec_chest_idx"]]
        preds = []
        for i in range(0, len(x_in), BATCH):
            preds.append(rec_j(tf.constant(x_in[i:i + BATCH]),
                               training=False).numpy())
        pred = np.concatenate(preds)
        # Pooled R2 over all leads/samples (notebook method).
        r2 = 1 - np.sum((x_tgt - pred) ** 2) / np.sum(
            (x_tgt - x_tgt.mean()) ** 2)
        per_lead = {}
        for li_idx, lead in enumerate(cfg["rec_chest"]):
            yt, yp = x_tgt[:, :, li_idx], pred[:, :, li_idx]
            per_lead[lead] = float(
                1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2))
        results[name] = {"R2": float(r2), "per_lead_R2": per_lead}
        print(f"  {cfg['label']}: R2={r2:.3f} "
              f"(notebook {NOTEBOOK_RESULTS['chapman_R2'][name]})")
    return results


# --------------------------------------------------------------------------
# Explainability (faithful methods, correctly named)
# --------------------------------------------------------------------------
def compute_gradcam_1d(model, x_input, class_idx, task="diagnostic"):
    """Notebook GradCAM variant: gradients pooled over filter dimension
    (nonstandard vs channel-weighted GradCAM; kept faithful, documented).
    Heatmap length = last-conv timesteps (156; final MaxPool -> 78)."""
    conv_layers = [layer.name for layer in model.layers
                   if isinstance(layer, tf.keras.layers.Conv1D)]
    last_conv = conv_layers[-1]
    grad_model = Model(inputs=model.input,
                       outputs=[model.get_layer(last_conv).output,
                                model.output[task]])
    x_tensor = tf.cast(tf.expand_dims(x_input, 0), tf.float32)
    with tf.GradientTape() as tape:
        conv_out, predictions = grad_model(x_tensor)
        tape.watch(conv_out)
        loss = tf.reduce_sum(predictions[0, class_idx])
    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=-1)
    heatmap = tf.reduce_sum(conv_out[0] * pooled_grads[0, :, tf.newaxis],
                            axis=-1)
    heatmap = tf.nn.relu(heatmap).numpy()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap


def plot_gradcam(x_ecg_lead, heatmap, class_name, save_path: Path):
    """FIX: heatmap upsampled to full 5000 timesteps (notebook plotted
    156-step heatmap against truncated ECG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    heat_full = np.interp(np.linspace(0, len(heatmap) - 1, len(x_ecg_lead)),
                          np.arange(len(heatmap)), heatmap)
    time_ax = np.arange(len(x_ecg_lead)) / 500.0
    fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
    axes[0].plot(time_ax, x_ecg_lead, color="black", lw=0.8)
    points = np.array([time_ax, x_ecg_lead]).T.reshape(-1, 1, 2)
    segs = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segs, cmap="RdYlGn_r", norm=plt.Normalize(0, 1))
    lc.set_array(heat_full[:-1])
    lc.set_linewidth(1.5)
    axes[0].add_collection(lc)
    plt.colorbar(lc, ax=axes[0], label="Attention")
    axes[0].set_ylabel("Lead II (norm)")
    axes[0].set_title(f"GradCAM — Class: {class_name}")
    axes[1].fill_between(time_ax, heat_full, alpha=0.7, color="red",
                         label="Attention")
    axes[1].set_ylabel("GradCAM Activation")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path.name}")


def gradient_lead_importance(reconstructor, x_test, n_samples=50, seed=42):
    """Gradient saliency d(mean output)/d(input), rows normalised.
    This is what the notebook computed — NOT integrated gradients
    (no baseline/path integral) and NOT SHAP."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_test), min(n_samples, len(x_test)), replace=False)
    x = tf.constant(x_test[idx], dtype=tf.float32)
    n_out = reconstructor.output_shape[-1]
    importance = np.zeros((n_out, x.shape[-1]), dtype=np.float32)
    for out_idx in range(n_out):
        with tf.GradientTape() as tape:
            tape.watch(x)
            pred = reconstructor(x, training=False)
            target = tf.reduce_mean(pred[:, :, out_idx])
        grads = tape.gradient(target, x)
        importance[out_idx] = tf.reduce_mean(tf.abs(grads),
                                             axis=(0, 1)).numpy()
    return importance / (importance.sum(axis=1, keepdims=True) + 1e-8)


def integrated_gradients_lead_importance(reconstructor, x_test,
                                         n_samples=50, steps=50, seed=42):
    """OPTIONAL true integrated gradients (zero baseline, Riemann path).
    Not in the notebook; provided so the manuscript method claim can be
    made true if desired. Results will differ from gradient saliency."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_test), min(n_samples, len(x_test)), replace=False)
    x = tf.constant(x_test[idx], dtype=tf.float32)
    n_out = reconstructor.output_shape[-1]
    importance = np.zeros((n_out, x.shape[-1]), dtype=np.float32)
    for out_idx in range(n_out):
        total_grad = tf.zeros_like(x)
        for step in range(1, steps + 1):
            alpha = step / steps
            x_interp = tf.Variable(alpha * x)
            with tf.GradientTape() as tape:
                pred = reconstructor(x_interp, training=False)
                target = tf.reduce_sum(pred[:, :, out_idx])
            total_grad += tape.gradient(target, x_interp)
        ig = x * (total_grad / steps)
        importance[out_idx] = tf.reduce_mean(tf.abs(ig),
                                             axis=(0, 1)).numpy()
    return importance / (importance.sum(axis=1, keepdims=True) + 1e-8)


def plot_lead_importance(importance, input_names, output_names, title,
                         save_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(7, len(input_names) * 0.9),
                                    max(3, len(output_names) * 0.9)))
    im = ax.imshow(importance, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(len(input_names)))
    ax.set_xticklabels(input_names, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(output_names)))
    ax.set_yticklabels(output_names, fontsize=10)
    ax.set_xlabel("Input lead", fontsize=11)
    ax.set_ylabel("Reconstructed lead", fontsize=11)
    ax.set_title(title, fontsize=12)
    plt.colorbar(im, ax=ax, label="Relative importance")
    for i in range(len(output_names)):
        for j in range(len(input_names)):
            v = importance[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > importance.max() * 0.65 else "black")
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {save_path.name}")


def benchmark_model(model, input_shape, warmup=5, iters=20) -> dict:
    dummy = tf.random.normal([1] + list(input_shape))
    for _ in range(warmup):
        _ = model(dummy, training=False)
    times = []
    for _ in range(iters):
        start = time.time()
        _ = model(dummy, training=False)
        times.append((time.time() - start) * 1000)
    params = int(model.count_params())
    return {"params": params, "memory_mb": round(params * 4 / 1024 ** 2, 2),
            "latency_ms_mean": round(float(np.mean(times)), 2),
            "latency_ms_std": round(float(np.std(times)), 2),
            "input_shape": [int(s) for s in input_shape]}


# --------------------------------------------------------------------------
# Results JSON + LaTeX tables + zip
# --------------------------------------------------------------------------
def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items()
                if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    return obj


def save_results(out: Path, results: dict) -> Path:
    path = out / "results.json"
    path.write_text(json.dumps(strip_private(results), indent=2))
    print(f"Wrote {path}")
    return path


def make_latex_tables(out: Path, results: dict) -> list[Path]:
    """LaTeX tables from real results JSON, manuscript formats.
    Baseline rows labelled as own replication (b8__2), not Rajotte."""
    def fmt(v):
        return f"{v:.3f}" if v is not None and np.isfinite(v) else "--"

    recon = results.get("recon_standalone", {})
    joint_recon = results.get("recon_joint", {})
    lines = [r"\begin{table}[htbp]",
             r"\caption{Lead Reconstruction Performance (Mean on PTB-XL Test Set)}",
             r"\label{tab:reconstruction}", r"\centering",
             r"\begin{tabular}{p{2.6cm}p{1.6cm}ccc}", r"\toprule",
             r"\textbf{Model} & \textbf{Config} & \textbf{R$^2$} & "
             r"\textbf{RMSE} & \textbf{NRMSE} \\",
             r" & & & \textbf{(mV)} & \\", r"\midrule"]
    for i, name in enumerate(RECON_CFGS):
        r2, rmse, nrmse = BASELINE_RECON[name]
        label = "CNN-LSTM (own replication)" if i == 0 else ""
        lines.append(f"{label} & {name} & {r2:.3f} & {rmse:.3f} & "
                     f"{nrmse:.3f} " + r"\\")
    lines.append(r"\midrule")
    for i, name in enumerate(RECON_CFGS):
        m = recon.get(name, {}).get("mean", {})
        label = "TCN (stand-alone)" if i == 0 else ""
        lines.append(f"{label} & {name} & {fmt(m.get('R2'))} & "
                     f"{fmt(m.get('RMSE'))} & {fmt(m.get('NRMSE'))} " + r"\\")
    lines.append(r"\midrule")
    for i, name in enumerate(RECON_CFGS):
        m = joint_recon.get(name, {}).get("mean", {})
        label = r"TCN (joint, \textbf{ours})" if i == 0 else ""
        cells = [fmt(m.get(k)) for k in ("R2", "RMSE", "NRMSE")]
        cells = [rf"\textbf{{{c}}}" if c != "--" else c for c in cells]
        lines.append(f"{label} & {name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule",
              r"\multicolumn{5}{p{8.2cm}}{\footnotesize 3-lead: V2,V4,V5 "
              r"kept;~~4-lead: V1,V3--V5 kept;~~5-lead: V1,V3,V6 kept. "
              r"Baseline: authors' replication of Rajotte et al.}",
              r"\end{tabular}", r"\end{table}"]
    paths = [out / "table_reconstruction.tex"]
    paths[0].write_text("\n".join(lines) + "\n")

    clf = results.get("clf_12lead", {})
    joint_clf = results.get("clf_joint", {})
    lines = [r"\begin{table}[htbp]",
             r"\caption{Multi-Task Classification Macro AUC (PTB-XL Test Set; "
             r"diagnostic = 5 superclasses)}",
             r"\label{tab:classification}", r"\centering",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"\textbf{Model} & \textbf{Diag} & \textbf{Form} & "
             r"\textbf{Rhythm} & \textbf{Avg} \\", r"\midrule",
             f"Plain CNN 12-lead (own replication) & "
             f"{BASELINE_CLF['diagnostic']:.3f} & {BASELINE_CLF['form']:.3f} & "
             f"{BASELINE_CLF['rhythm']:.3f} & "
             f"{np.mean(list(BASELINE_CLF.values())):.3f} " + r"\\"]
    if clf:
        avg = np.mean([clf[t] for t in TASKS])
        lines.append(f"Ours ResNet1D (12-lead) & {fmt(clf.get('diagnostic'))} "
                     f"& {fmt(clf.get('form'))} & {fmt(clf.get('rhythm'))} "
                     f"& {avg:.3f} " + r"\\")
    lines.append(r"\midrule")
    for name in RECON_CFGS:
        aucs = joint_clf.get(name, {})
        if aucs:
            avg = np.mean([aucs[t] for t in TASKS])
            lines.append(f"Ours Joint ({name}) & {fmt(aucs.get('diagnostic'))} "
                         f"& {fmt(aucs.get('form'))} & "
                         f"{fmt(aucs.get('rhythm'))} & {avg:.3f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    paths.append(out / "table_classification.tex")
    paths[-1].write_text("\n".join(lines) + "\n")

    chapman = results.get("chapman", {})
    kept = {"3-lead": "V2, V4, V5", "4-lead": "V1, V3--V5",
            "5-lead": "V1, V3, V6"}
    lines = [r"\begin{table}[htbp]",
             r"\caption{Cross-Dataset Reconstruction R\textsuperscript{2} "
             r"(Chapman-Shaoxing)}",
             r"\label{tab:chapman}", r"\centering",
             r"\begin{tabular}{lc}", r"\toprule",
             r"\textbf{Configuration} & \textbf{R\textsuperscript{2}} \\",
             r"\midrule"]
    for name in RECON_CFGS:
        value = fmt(chapman.get(name, {}).get("R2"))
        if name == "5-lead" and value != "--":
            value = rf"\textbf{{{value}}}"
        lines.append(f"{name} ({kept[name]} kept) & {value} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    paths.append(out / "table_chapman.tex")
    paths[-1].write_text("\n".join(lines) + "\n")
    for path in paths:
        print(f"Wrote {path}")
    return paths


def zip_outputs(out: Path) -> Path:
    zip_path = out.parent / "ecg_outputs.zip" \
        if Path("/kaggle/working").exists() else out / "ecg_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path != zip_path:
                zf.write(path, path.relative_to(out))
    print(f"Wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    print("IMPORTANT: download this zip / Save Version before the session "
          "ends — /kaggle/working does not persist by itself.")
    return zip_path
