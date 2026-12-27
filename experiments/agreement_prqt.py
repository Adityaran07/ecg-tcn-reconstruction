#!/usr/bin/env python3
"""JECG revision addendum: Bland-Altman agreement + PR/QT delineation.

INFERENCE ONLY (no training). Attach on Kaggle (free GPU T4 x2):
  * ECG leads and patients            (PTB-XL, fold 10 test = 2,198 records)
  * ECG_TEST output                   (10 .weights.h5: standalone + joint TCNs)
  * ECG_REVISION_EXPERIMENTS output   (OPTIONAL: revision_predictions_*.npz,
                                       enables Bonferroni-simultaneous CIs)
Outputs: agreement_outputs/agreement_prqt_results.json + agreement_table.csv
         + beat_level_measurements.csv.gz (paired beats, for audit)

WHY / PROTOCOL (locked before running; do not tune after seeing results)
-----------------------------------------------------------------------
Five-seed results are the frozen primary baseline. This addendum only adds
validation: does reconstruction preserve clinically meaningful measurements,
not just classifier AUC? The SAME deterministic delineation function is run
independently on the original and on the reconstructed signal of each
reconstructed chest lead; beats are then paired by R-peak proximity
(<=100 ms). Nothing is measured on a retained lead and credited to a
reconstructed lead. Joint TCN is primary; standalone TCN secondary.
All 3 configs x their reconstructed leads, full fold-10 test set.

Signals are the pipeline's own space: 0.5 Hz zero-phase high-pass filtered,
denormalised back to approx. mV with the reconstructor norm stats. The
0.5 Hz high-pass distorts ST/T relative to diagnostic 0.05 Hz recording
(AHA/ACCF/HRS standardisation), so ST/T agreement here is agreement
*within the filtered pipeline space*, NOT clinical ST/T measurement
validity. This caveat must travel with any number quoted from this file.

PREDEFINED TOLERANCES (fixed here, before results are inspected)
----------------------------------------------------------------
Intervals, per-measurement |recon - orig| tolerance, from IEC 60601-2-25
delineation accuracy tolerances as summarised in: Sensors 2024;24:4645
(PMC11280871) -- PQ/PR and QRS duration error mean <=10 ms, SD <=10 ms;
QT mean <=25 ms, SD <=30 ms. We apply the mean tolerances as the
per-measurement tolerance (stricter than the standard, which bounds the
mean/SD over a record set) AND report the IEC-style mean/SD check itself.
  QRS duration : +/-10 ms      PR interval : +/-10 ms
  QT interval  : +/-25 ms
Amplitudes: ST elevation/depression decision thresholds are 0.1 mV in
most leads (AHA/ACCF/HRS Part VI, Circulation 2009;
doi:10.1161/CIRCULATIONAHA.108.191098; Fourth Universal Definition of MI,
Eur Heart J 2019;40:237-269), so ST tolerance = half a decision step:
  ST level (J+60 ms) : +/-0.05 mV     T-wave amplitude : +/-0.05 mV
  R-wave amplitude   : +/-max(0.10 mV, 10% of original)  [primary]
    secondary, device-style: +/-max(0.04 mV, 5%) per ANSI/AAMI EC11 /
    IEC 60601-2-25 amplitude accuracy (+/-5% or +/-40 uV).
  T polarity: positive / flat (|T|<0.05 mV) / negative must match exactly.
Agreement statistics follow Bland & Altman, Lancet 1986;1:307-310
(doi:10.1016/S0140-6736(86)90837-8): bias = mean(recon-orig),
95% limits of agreement = bias +/- 1.96*SD(diff). Primary unit is the
RECORD (median of paired beats per record-lead) so beats within a record
do not inflate n; CIs for bias, both LoA and % within tolerance come
from a patient-cluster bootstrap (resample patients, keep all their
records; 1000 resamples, seed 123 -- same scheme as revision bootstrap).
Beat-level pooled stats are reported secondarily, labelled as such.
Measurement failures are counted by stage and side, never silently
dropped: orig-only, recon-only, both-fail and unmatched beats all appear
in the JSON. A negative PR/QT/amplitude result is a reportable result.

HOLM FAMILY DECISION (classification comparisons, from revision run)
--------------------------------------------------------------------
Primary family = the 9 average-AUC paired comparisons actually claimed
on: 3 configs x {B-A, C-A, C-B}, patient-cluster bootstrap, seed 42
weights. Holm step-down (Scand J Stat 1979;6:65-70) is applied to those
9 raw bootstrap p-values (embedded below from revision_results.json,
26 Dec 2026 run, and recomputed live if the predictions npz is attached).
Per-head (diagnostic/form/rhythm) comparisons are SECONDARY/exploratory:
reported with unadjusted CIs and labelled exploratory, no significance
claims. The 95% CIs in revision_results.json are UNADJUSTED; mentioning
Holm does not adjust them. If simultaneous interval coverage is wanted,
this script additionally reports Bonferroni simultaneous CIs at level
1-0.05/9 = 99.44% from the same bootstrap distribution (needs the npz).
No equivalence / non-inferiority claim is made anywhere: no margin was
prespecified for AUC, so CIs crossing zero are "unresolved", not "equal".
"""
from __future__ import annotations
import argparse, csv, gc, gzip, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
for _p in (Path(__file__).resolve().parent,
           Path(__file__).resolve().parent.parent / "src",
           Path(__file__).resolve().parent.parent / "experiments",
           Path("/kaggle/working")):
    if (_p / "ecg_pipeline.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ecg_pipeline as P
import strengthening as S
from scipy.signal import find_peaks

FS = 500                      # Hz, PTB-XL records500
MS = FS / 1000.0              # samples per ms
BOOT_N, BOOT_SEED = 1000, 123
CONFIGS = ["3-lead", "4-lead", "5-lead"]

# --- predefined tolerances (see docstring; do not edit post hoc) -------
TOL = {"qrs_ms": 10.0, "pr_ms": 10.0, "qt_ms": 25.0,
       "st_mv": 0.05, "t_amp_mv": 0.05}
IEC_MEAN_SD = {"qrs_ms": (10.0, 10.0), "pr_ms": (10.0, 10.0),
               "qt_ms": (25.0, 30.0)}          # IEC 60601-2-25 via Sensors24
MEASURES = ["qrs_ms", "pr_ms", "qt_ms", "r_amp_mv", "st_mv", "t_amp_mv"]

# Raw average-AUC bootstrap p-values from revision_results.json (seed-42
# weights, patient-cluster paired bootstrap, 1000 resamples, seed 123).
# Recomputed live below if revision_predictions_*.npz is attached; the
# embedded copy keeps the Holm table available either way.
REVISION_RAW_P = {  # config: {pair: (point, ci95_lo, ci95_hi, raw_p)}
 "5-lead": {"B-A": (0.014164, 0.009869, 0.018902, 0.001),
            "C-A": (0.013157, 0.008871, 0.017524, 0.001),
            "C-B": (-0.001007, -0.002861, 0.000886, 0.304)},
 "3-lead": {"B-A": (0.009325, 0.004616, 0.014340, 0.001),
            "C-A": (0.014442, 0.009320, 0.020571, 0.001),
            "C-B": (0.005117, 0.002246, 0.008630, 0.001)},
 "4-lead": {"B-A": (0.013844, 0.008002, 0.020371, 0.001),
            "C-A": (0.000131, -0.006386, 0.022708, 0.692),
            "C-B": (-0.013713, -0.018901, 0.006515, 0.604)},
}

def out_dir():
    return (Path("/kaggle/working/agreement_outputs")
            if Path("/kaggle/working").exists() else Path("agreement_outputs"))

# ======================================================================
# Delineation: ONE deterministic function, applied identically to the
# original and reconstructed signal. No learned delineator, no per-side
# tuning. Returns per-beat dicts; every failure carries a reason code.
# ======================================================================
def _baseline(sig, qrs_on):
    """Isoelectric reference: median of PR segment [QRSon-60, QRSon-20] ms."""
    a, b = qrs_on - int(60 * MS), qrs_on - int(20 * MS)
    if a < 0 or b <= a:
        return None
    return float(np.median(sig[a:b]))

def _qrs_bounds(sig, r):
    """QRS onset/offset by slope-threshold walk from R (sign-agnostic).

    Onset: walk left from R while |slope| stays above 10% of the max
    upstroke slope in [R-120ms, R]; first sample below threshold after
    leaving the steep segment is onset. Offset symmetric on [R, R+160ms]
    (allows an S wave). Bounds sanity-checked to 40-220 ms duration.
    """
    d = np.abs(np.diff(sig))
    lo, hi = max(0, r - int(120 * MS)), min(len(d), r + int(160 * MS))
    if r - lo < 10 or hi - r < 10:
        return None, None, "qrs_window_edge"
    thr_on = 0.10 * d[lo:r].max() if r > lo else 0.0
    on = r
    while on > lo and d[on - 1] > thr_on:
        on -= 1
    thr_off = 0.10 * d[r:hi].max() if hi > r else 0.0
    off = r
    while off < hi - 1 and d[off] > thr_off:
        off += 1
    dur_ms = (off - on) / MS
    if not (40.0 <= dur_ms <= 220.0):
        return None, None, "qrs_duration_implausible"
    return on, off, None

def _p_onset(sig, qrs_on, base):
    """P peak = max |deviation| in [QRSon-260ms, QRSon-40ms]; onset =
    walk back to 20% of P amplitude. Requires |P| >= 0.03 mV."""
    a, b = qrs_on - int(260 * MS), qrs_on - int(40 * MS)
    if a < 0 or b <= a:
        return None, "p_window_edge"
    seg = sig[a:b] - base
    pk = a + int(np.argmax(np.abs(seg)))
    amp = sig[pk] - base
    if abs(amp) < 0.03:
        return None, "p_amplitude_too_small"
    thr = base + 0.20 * amp
    on = pk
    if amp > 0:
        while on > a and sig[on] > thr:
            on -= 1
    else:
        while on > a and sig[on] < thr:
            on -= 1
    if on <= a:
        return None, "p_onset_not_found"
    return on, None

def _t_wave(sig, qrs_off, r, next_r, base):
    """T peak = max |deviation| in [QRSoff+80ms, min(R+600ms, nextR-160ms)].
    T end by tangent method: steepest return slope after the peak,
    extrapolated to baseline. Returns (t_peak_idx, t_amp, t_end, err)."""
    a = qrs_off + int(80 * MS)
    b = r + int(600 * MS)
    if next_r is not None:
        b = min(b, next_r - int(160 * MS))
    b = min(b, len(sig) - 1)
    if b - a < int(60 * MS):
        return None, None, None, "t_window_too_short"
    seg = sig[a:b] - base
    pk = a + int(np.argmax(np.abs(seg)))
    amp = float(sig[pk] - base)
    if abs(amp) < 0.03:
        return pk, amp, None, "t_amplitude_too_small"
    # tangent: extremal slope on the return limb, sign-aware
    d = np.diff(sig)
    lo, hi = pk, min(b, pk + int(300 * MS))
    if hi - lo < 5:
        return pk, amp, None, "t_return_too_short"
    slope_idx = lo + (int(np.argmin(d[lo:hi])) if amp > 0
                      else int(np.argmax(d[lo:hi])))
    slope = d[slope_idx]                      # mV per sample
    if slope == 0 or np.sign(slope) == np.sign(amp):
        return pk, amp, None, "t_tangent_wrong_sign"
    t_end = slope_idx + (base - sig[slope_idx]) / slope
    if not (pk < t_end <= b + int(100 * MS)):
        return pk, amp, None, "t_end_out_of_window"
    return pk, amp, float(t_end), None

def delineate(sig):
    """All beats in one lead signal (mV, filtered space).

    Returns (beats, failures): beats = list of dicts with r_idx and any
    of qrs_ms/pr_ms/qt_ms/r_amp_mv/st_mv/t_amp_mv/t_polarity that could
    be measured; failures = Counter of reason codes (per beat-stage).
    A beat missing PR still contributes QRS/R/ST/T -- stages fail
    independently and are counted independently.
    """
    sig = np.asarray(sig, dtype=np.float64)
    prom = max(0.2 * np.std(sig), 0.05)
    peaks, _ = find_peaks(sig, distance=int(300 * MS), prominence=prom)
    peaks = peaks[(peaks > int(320 * MS)) & (peaks < len(sig) - int(650 * MS))]
    beats, failures = [], Counter()
    if len(peaks) == 0:
        failures["no_rpeak_detected"] += 1
        return beats, failures
    for i, r in enumerate(peaks):
        beat = {"r_idx": int(r)}
        on, off, err = _qrs_bounds(sig, int(r))
        if err:
            failures[err] += 1
            beats.append(beat)
            continue
        beat["qrs_ms"] = (off - on) / MS
        base = _baseline(sig, on)
        if base is None:
            failures["baseline_window_edge"] += 1
            beats.append(beat)
            continue
        beat["r_amp_mv"] = float(sig[r] - base)
        j60 = off + int(60 * MS)
        if j60 < len(sig):
            beat["st_mv"] = float(sig[j60] - base)   # J+60 ms level
        else:
            failures["st_window_edge"] += 1
        p_on, err = _p_onset(sig, on, base)
        if err:
            failures[err] += 1
        else:
            pr = (on - p_on) / MS
            if 80.0 <= pr <= 400.0:
                beat["pr_ms"] = pr
            else:
                failures["pr_implausible"] += 1
        next_r = int(peaks[i + 1]) if i + 1 < len(peaks) else None
        _, t_amp, t_end, err = _t_wave(sig, off, int(r), next_r, base)
        if t_amp is not None:
            beat["t_amp_mv"] = t_amp
            beat["t_polarity"] = ("positive" if t_amp >= 0.05 else
                                  "negative" if t_amp <= -0.05 else "flat")
        if err:
            failures[err] += 1
        elif t_end is not None:
            qt = (t_end - on) / MS
            if 200.0 <= qt <= 700.0:
                beat["qt_ms"] = qt
            else:
                failures["qt_implausible"] += 1
        beats.append(beat)
    return beats, failures

def pair_beats(orig_beats, rec_beats, tol_samples=int(100 * MS)):
    """Greedy nearest-R pairing within 100 ms. Returns (pairs, n_orig_only,
    n_rec_only); pairs = [(orig_beat, rec_beat), ...]."""
    used, pairs = set(), []
    for ob in orig_beats:
        best, best_d = None, tol_samples + 1
        for j, rb in enumerate(rec_beats):
            if j in used:
                continue
            d = abs(rb["r_idx"] - ob["r_idx"])
            if d < best_d:
                best, best_d = j, d
        if best is not None and best_d <= tol_samples:
            used.add(best)
            pairs.append((ob, rec_beats[best]))
    return pairs, len(orig_beats) - len(pairs), len(rec_beats) - len(used)

# ======================================================================
# Agreement statistics
# ======================================================================
def _within(measure, orig, diff):
    if measure == "r_amp_mv":
        return np.abs(diff) <= np.maximum(0.10, 0.10 * np.abs(orig))
    return np.abs(diff) <= TOL[measure]

def _stats(orig, rec):
    """Point agreement stats for paired arrays (diff = rec - orig)."""
    orig, rec = np.asarray(orig, float), np.asarray(rec, float)
    diff = rec - orig
    bias, sd = float(diff.mean()), float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    return {"n": int(len(diff)), "orig_mean": float(orig.mean()),
            "rec_mean": float(rec.mean()), "bias": bias, "sd_diff": sd,
            "mae": float(np.abs(diff).mean()),
            "median_abs_err": float(np.median(np.abs(diff))),
            "loa95": [bias - 1.96 * sd, bias + 1.96 * sd]}

def _patient_counts(patient_ids):
    """(1000 x n_records) cluster-bootstrap multiplicities, seed 123 --
    identical scheme to revision_experiments.patient_counts."""
    uniq, inv = np.unique(np.asarray(patient_ids).astype(str),
                          return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)
    counts = np.zeros((BOOT_N, len(patient_ids)))
    for b in range(BOOT_N):
        mult = np.bincount(rng.integers(0, len(uniq), size=len(uniq)),
                           minlength=len(uniq)).astype(float)
        counts[b] = mult[inv]
    return counts

def agreement(orig, rec, patient_ids, measure):
    """Record-level agreement + patient-cluster bootstrap CIs.

    orig/rec: per-record medians (NaN where unmeasurable on that side);
    pairs with either side NaN are excluded here but counted by caller.
    """
    orig, rec = np.asarray(orig, float), np.asarray(rec, float)
    ok = np.isfinite(orig) & np.isfinite(rec)
    o, r, pid = orig[ok], rec[ok], np.asarray(patient_ids)[ok]
    if len(o) < 10:
        return {"n_paired_records": int(len(o)), "note": "too few paired records"}
    diff = r - o
    out = _stats(o, r)
    out["n_paired_records"] = int(len(o))
    within = _within(measure, o, diff).astype(float)
    out["pct_within_tolerance"] = float(100 * within.mean())
    if measure == "r_amp_mv":
        out["pct_within_aami_style"] = float(
            100 * np.mean(np.abs(diff) <= np.maximum(0.04, 0.05 * np.abs(o))))
    if measure in IEC_MEAN_SD:
        m_tol, s_tol = IEC_MEAN_SD[measure]
        out["iec_style_check"] = {
            "mean_tol_ms": m_tol, "sd_tol_ms": s_tol,
            "abs_bias_within": bool(abs(out["bias"]) <= m_tol),
            "sd_within": bool(out["sd_diff"] <= s_tol)}
    counts = _patient_counts(pid)                 # vectorised bootstrap
    n_b = counts.sum(1)
    bias_b = counts @ diff / n_b
    var_b = np.maximum(counts @ diff**2 / n_b - bias_b**2, 0) * n_b / (n_b - 1)
    sd_b = np.sqrt(var_b)
    pct_b = 100 * (counts @ within) / n_b
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out["bias_ci95"] = ci(bias_b)
    out["loa95_lower_ci95"] = ci(bias_b - 1.96 * sd_b)
    out["loa95_upper_ci95"] = ci(bias_b + 1.96 * sd_b)
    out["pct_within_tolerance_ci95"] = ci(pct_b)
    out["bootstrap"] = f"patient-cluster, {BOOT_N} resamples, seed {BOOT_SEED}"
    return out

def polarity_agreement(orig_pol, rec_pol):
    cats = ["positive", "flat", "negative"]
    pairs = [(a, b) for a, b in zip(orig_pol, rec_pol) if a and b]
    if not pairs:
        return {"n": 0}
    conf = {a: {b: 0 for b in cats} for a in cats}
    for a, b in pairs:
        conf[a][b] += 1
    n = len(pairs)
    agree = sum(conf[c][c] for c in cats) / n
    pe = sum((sum(conf[c].values()) / n) *
             (sum(conf[a][c] for a in cats) / n) for c in cats)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "agreement_pct": float(100 * agree),
            "cohen_kappa": float(kappa), "confusion_orig_x_rec": conf}

def st_threshold_agreement(orig_st, rec_st):
    """|ST| >= 0.1 mV classification agreement (decision-threshold check)."""
    o, r = np.asarray(orig_st, float), np.asarray(rec_st, float)
    ok = np.isfinite(o) & np.isfinite(r)
    o, r = np.abs(o[ok]) >= 0.1, np.abs(r[ok]) >= 0.1
    tp = int((o & r).sum()); fp = int((~o & r).sum())
    fn = int((o & ~r).sum()); tn = int((~o & ~r).sum())
    return {"n": int(ok.sum()), "threshold_mv": 0.1, "tp": tp, "fp": fp,
            "fn": fn, "tn": tn,
            "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1)}

# ======================================================================
# Holm adjustment for the 9 primary average-AUC comparisons
# ======================================================================
def holm(pvals):
    """Holm step-down adjusted p-values, input order preserved."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()

def holm_table():
    rows = []
    for cfg in CONFIGS:
        for pair in ("B-A", "C-A", "C-B"):
            point, lo, hi, p = REVISION_RAW_P[cfg][pair]
            rows.append({"config": cfg, "pair": pair, "point": point,
                         "ci95_unadjusted": [lo, hi], "raw_p": p})
    for row, adj in zip(rows, holm([r["raw_p"] for r in rows])):
        row["holm_p"] = adj
        row["significant_holm_0.05"] = bool(adj < 0.05)
    return {"family": "primary: 9 average-AUC paired comparisons "
                      "(3 configs x B-A/C-A/C-B), patient-cluster bootstrap",
            "secondary": "per-head comparisons exploratory, unadjusted, "
                         "no significance claims",
            "ci_note": "ci95_unadjusted are ordinary 95% CIs; Holm adjusts "
                       "p-values only. Simultaneous CIs (Bonferroni "
                       "99.44%) reported separately when npz attached.",
            "equivalence_note": "no prespecified margin -> no equivalence/"
                                "non-inferiority claim; CI crossing zero = "
                                "unresolved",
            "rows": rows}

def simultaneous_cis():
    """Bonferroni simultaneous CIs from revision predictions, if attached.
    Rebuilds the identical patient-cluster bootstrap (seed 123, 1000)."""
    hits = (list(Path("/kaggle/input").rglob("revision_predictions_*.npz"))
            if Path("/kaggle/input").exists() else [])
    if not hits:
        return {"available": False,
                "note": "attach ECG_REVISION_EXPERIMENTS output for "
                        "simultaneous CIs; Holm p-table above stands alone"}
    alpha = 0.05 / 9
    out = {"available": True, "level": 1 - alpha,
           "method": "Bonferroni percentile, same patient-cluster "
                     "bootstrap (1000, seed 123) as revision run",
           "configs": {}}
    arm_key = {"A": "A_separate_unchanged", "B": "B_separate_finetuned",
               "C": "C_joint"}
    for hit in sorted(hits):
        cfg = hit.stem.replace("revision_predictions_", "")
        z = np.load(hit, allow_pickle=False)
        pid = z["patient_ids"].astype(str)
        uniq, inv = np.unique(pid, return_inverse=True)
        rng = np.random.default_rng(BOOT_SEED)
        counts = np.zeros((BOOT_N, len(pid)))
        for b in range(BOOT_N):
            mult = np.bincount(rng.integers(0, len(uniq), size=len(uniq)),
                               minlength=len(uniq)).astype(float)
            counts[b] = mult[inv]
        boots = {}
        for arm, key in arm_key.items():
            task_boots = []
            for t in P.TASKS:
                y, p = z[f"y_{t}"], z[f"{key}_{t}"]
                cb = [S._auc_from_counts(counts, y[:, j], p[:, j])
                      for j in range(y.shape[1])
                      if 0 < y[:, j].sum() < len(y)]
                task_boots.append(np.mean(np.stack(cb, 1), 1))
            boots[arm] = np.mean(np.stack(task_boots, 1), 1)
        out["configs"][cfg] = {}
        for pair, (hi, lo) in {"B-A": ("B", "A"), "C-A": ("C", "A"),
                               "C-B": ("C", "B")}.items():
            d = boots[hi] - boots[lo]
            out["configs"][cfg][pair] = {
                "simultaneous_ci": [float(np.percentile(d, 100 * alpha / 2)),
                                    float(np.percentile(d, 100 * (1 - alpha / 2)))],
                "ci95_unadjusted_recomputed": [float(np.percentile(d, 2.5)),
                                               float(np.percentile(d, 97.5))]}
    return out

# ======================================================================
# Inference: reconstructions in filtered mV, delineate, agree
# ======================================================================
def recon_mv(ctx, cfg_name, model):
    """(orig_mv, rec_mv) arrays [n, 5000, n_rec_leads] on fold-10 test."""
    cfg = P.RECON_CFGS[cfg_name]
    idx = P.LIMB_IDX + cfg["obs_chest_idx"]
    ds = ctx.data.make_dataset(ctx.data.test_df, apply_filter=True,
                               input_idx=idx, target_idx=cfg["rec_chest_idx"],
                               norm_mu=ctx.data.mu_rec,
                               norm_std=ctx.data.std_rec,
                               for_reconstruction=True)
    ys, ps = [], []
    for xb, yb in ds:
        ys.append(yb.numpy())
        ps.append(model(xb, training=False).numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    mu, std = ctx.data.mu_rec[0, 0], ctx.data.std_rec[0, 0]
    for j, lead in enumerate(cfg["rec_chest"]):
        li = P.LEAD_IDX[lead]
        y[:, :, j] = y[:, :, j] * std[li] + mu[li]
        p[:, :, j] = p[:, :, j] * std[li] + mu[li]
    return y, p

def analyse_lead(orig_sigs, rec_sigs, patient_ids, ecg_ids):
    """Delineate both sides identically, pair beats, record-level agreement."""
    n = len(orig_sigs)
    rec_med = {m: (np.full(n, np.nan), np.full(n, np.nan)) for m in MEASURES}
    orig_pol, rec_pol = [None] * n, [None] * n
    fail_o, fail_r = Counter(), Counter()
    n_pairs = n_o_only = n_r_only = 0
    beat_rows = []
    for i in range(n):
        ob, fo = delineate(orig_sigs[i])
        rb, fr = delineate(rec_sigs[i])
        fail_o.update(fo); fail_r.update(fr)
        pairs, oo, ro = pair_beats(ob, rb)
        n_pairs += len(pairs); n_o_only += oo; n_r_only += ro
        for m in MEASURES:
            ov = [a[m] for a, b in pairs if m in a and m in b]
            rv = [b[m] for a, b in pairs if m in a and m in b]
            if ov:
                rec_med[m][0][i] = np.median(ov)
                rec_med[m][1][i] = np.median(rv)
        op = [a["t_polarity"] for a, b in pairs
              if "t_polarity" in a and "t_polarity" in b]
        rp = [b["t_polarity"] for a, b in pairs
              if "t_polarity" in a and "t_polarity" in b]
        if op:
            orig_pol[i] = Counter(op).most_common(1)[0][0]
            rec_pol[i] = Counter(rp).most_common(1)[0][0]
        for a, b in pairs:
            row = {"ecg_id": str(ecg_ids[i]), "patient_id": str(patient_ids[i]),
                   "r_idx_orig": a["r_idx"], "r_idx_rec": b["r_idx"]}
            for m in MEASURES:
                row[f"{m}_orig"] = a.get(m)
                row[f"{m}_rec"] = b.get(m)
            row["t_polarity_orig"] = a.get("t_polarity")
            row["t_polarity_rec"] = b.get("t_polarity")
            beat_rows.append(row)
    out = {"n_records": n, "n_paired_beats": n_pairs,
           "beats_orig_only_unmatched": n_o_only,
           "beats_rec_only_unmatched": n_r_only,
           "delineation_failures_orig": dict(fail_o),
           "delineation_failures_rec": dict(fail_r),
           "record_level_agreement": {}, "beat_level_pooled_secondary": {}}
    for m in MEASURES:
        o, r = rec_med[m]
        entry = agreement(o, r, patient_ids, m)
        entry["records_unmeasurable_orig"] = int(np.isnan(o).sum())
        entry["records_unmeasurable_rec"] = int(np.isnan(r).sum())
        out["record_level_agreement"][m] = entry
        bo = [row[f"{m}_orig"] for row in beat_rows
              if row[f"{m}_orig"] is not None and row[f"{m}_rec"] is not None]
        br = [row[f"{m}_rec"] for row in beat_rows
              if row[f"{m}_orig"] is not None and row[f"{m}_rec"] is not None]
        if len(bo) > 1:
            bs = _stats(bo, br)
            bs["pct_within_tolerance"] = float(
                100 * np.mean(_within(m, np.asarray(bo),
                                      np.asarray(br) - np.asarray(bo))))
            bs["note"] = "pooled beats, clustered within records; " \
                         "record-level is primary"
            out["beat_level_pooled_secondary"][m] = bs
    out["t_polarity_record_level"] = polarity_agreement(orig_pol, rec_pol)
    out["st_threshold_record_level"] = st_threshold_agreement(
        rec_med["st_mv"][0], rec_med["st_mv"][1])
    return out, beat_rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    out = out_dir(); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = S.Context(out, debug=args.debug)
    test_df = ctx.data.test_df
    patient_ids = (test_df["patient_id"].to_numpy()
                   if "patient_id" in test_df else test_df.index.to_numpy())
    ecg_ids = test_df.index.to_numpy()
    results = {
        "protocol": "agreement/PR-QT addendum; inference only; fold-10 test; "
                    "identical delineation orig vs recon per reconstructed "
                    "lead; record-level primary, patient-cluster bootstrap "
                    "CIs; five-seed baseline frozen, nothing replaced",
        "tolerances_predefined": {**TOL,
            "r_amp_mv": "+/-max(0.10 mV, 10% orig); secondary AAMI-style "
                        "+/-max(0.04 mV, 5%)",
            "t_polarity": "exact category match (pos/flat/neg, flat=|T|<0.05mV)",
            "refs": "IEC 60601-2-25 tolerances via Sensors 2024;24:4645 "
                    "(PMC11280871); ST 0.1mV thresholds AHA/ACCF/HRS "
                    "Circulation 2009 doi:10.1161/CIRCULATIONAHA.108.191098; "
                    "Bland-Altman Lancet 1986 doi:10.1016/S0140-6736(86)90837-8"},
        "signal_space_caveat": "0.5 Hz zero-phase high-pass filtered mV "
                               "(pipeline space); ST/T agreement is NOT "
                               "diagnostic-bandwidth clinical validity",
        "holm_classification_family": holm_table(),
        "simultaneous_cis": simultaneous_cis(),
        "configs": {}}
    all_beat_rows, table_rows = [], []
    for cfg_name in args.configs:
        cfg = P.RECON_CFGS[cfg_name]
        results["configs"][cfg_name] = {}
        for model_name, model in (("joint", ctx.joint_rec(cfg_name)),
                                  ("standalone", ctx.standalone_rec(cfg_name))):
            print(f"\n=== {cfg_name} {model_name} ===", flush=True)
            y_mv, p_mv = recon_mv(ctx, cfg_name, model)
            results["configs"][cfg_name][model_name] = {}
            for j, lead in enumerate(cfg["rec_chest"]):
                lead_out, beat_rows = analyse_lead(
                    y_mv[:, :, j], p_mv[:, :, j], patient_ids, ecg_ids)
                results["configs"][cfg_name][model_name][lead] = lead_out
                for row in beat_rows:
                    all_beat_rows.append({"config": cfg_name,
                                          "model": model_name,
                                          "lead": lead, **row})
                for m in MEASURES:
                    e = lead_out["record_level_agreement"][m]
                    if "bias" in e:
                        table_rows.append({
                            "config": cfg_name, "model": model_name,
                            "lead": lead, "measure": m,
                            "n_records": e["n_paired_records"],
                            "bias": round(e["bias"], 4),
                            "bias_ci95": [round(v, 4) for v in e["bias_ci95"]],
                            "loa95": [round(v, 4) for v in e["loa95"]],
                            "mae": round(e["mae"], 4),
                            "pct_within_tol": round(
                                e["pct_within_tolerance"], 1),
                            "pct_within_tol_ci95": [round(v, 1) for v in
                                e["pct_within_tolerance_ci95"]]})
                print(f" {lead}: paired beats {lead_out['n_paired_beats']}, "
                      f"fail orig {dict(lead_out['delineation_failures_orig'])} "
                      f"rec {dict(lead_out['delineation_failures_rec'])}",
                      flush=True)
            del y_mv, p_mv; gc.collect()
    results["runtime_s"] = time.time() - t0
    (out / "agreement_prqt_results.json").write_text(
        json.dumps(results, indent=2, default=str))
    with open(out / "agreement_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0]))
        w.writeheader(); w.writerows(table_rows)
    if all_beat_rows:
        with gzip.open(out / "beat_level_measurements.csv.gz", "wt",
                       newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_beat_rows[0]))
            w.writeheader(); w.writerows(all_beat_rows)
    print("\nSaved", out / "agreement_prqt_results.json",
          "runtime", round(results["runtime_s"], 1), "s")
    for row in table_rows:
        if row["model"] == "joint":
            print(row)

if __name__ == "__main__":
    main()
