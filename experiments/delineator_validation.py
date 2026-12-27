#!/usr/bin/env python3
"""Validate the agreement_prqt.py delineator against LUDB annotations.

LUDB (Lobachevsky University ECG Database, PhysioNet, DOI
10.13026/eegm-h675): 200 12-lead records, 500 Hz, 10 s, with per-lead
manual delineation annotations (P/QRS/T onset, peak, offset) -- same
sampling rate and chest leads (V1-V6) as the PTB-XL agreement analysis.

The delineator under test is extracted verbatim from agreement_prqt.py
(the delineation section), so this validates the exact code used for the
reconstruction agreement analysis, not a reimplementation.

Protocol (locked before running):
- Leads: V1-V6 (reconstructed leads in the paper) + II as reference.
- Two signal spaces: (a) raw LUDB mV; (b) pipeline space = 0.5 Hz
  zero-phase Butterworth high-pass, matching agreement_prqt.py inputs.
  (b) is primary because that is where the delineator was applied;
  annotations were made on raw signals, so (b) also measures the
  filter's effect on fiducial points.
- Reference beats: annotated QRS complexes. A delineator beat matches
  a reference beat if its R peak is within 100 ms of the annotated
  QRS peak. Unmatched reference beats = missed; unmatched delineator
  beats = extra. Both counted, never dropped silently.
- Per matched beat, errors (delineator - annotation) in ms for:
  QRS onset, QRS offset, QRS duration, P onset, PR interval
  (P onset -> QRS onset), T peak, T end, QT interval
  (QRS onset -> T end). Report n evaluable / n reference, bias (mean),
  SD, MAE, median AE, % within the paper's predefined tolerances
  (QRS/PR +/-10 ms, QT +/-25 ms; onset/offset/T-end shown at +/-10
  and +/-25 ms for context).
- Delineator stage failures (reason codes from delineate()) counted.
- No tuning: delineator parameters are frozen as in the paper.

Usage: python3 delineator_validation.py --data /path/to/ludb/data
       (expects WFDB files 1..200 .hea/.dat + per-lead annotation
        files .v1..v6/.ii; requires wfdb, numpy, scipy)
Outputs delineator_validation_results.json next to this script's
--out path.
"""
from __future__ import annotations
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

FS = 500
LEADS = ["v1", "v2", "v3", "v4", "v5", "v6", "ii"]
TOL = {"qrs_ms": 10.0, "pr_ms": 10.0, "qt_ms": 25.0}


def load_delineator():
    """Extract delineate() verbatim from agreement_prqt.py."""
    src = (Path(__file__).resolve().parent / "agreement_prqt.py").read_text()
    start = src.index("def _baseline")
    end = src.index("def pair_beats")
    code = src[start:end]
    ns = {"np": np, "Counter": Counter, "find_peaks": find_peaks,
          "MS": FS / 1000.0}
    exec(compile(code, "agreement_prqt_delineation", "exec"), ns)
    return ns["delineate"], ns["_qrs_bounds"], ns["_p_onset"], ns["_t_wave"], ns["_baseline"]


def parse_annotations(samples, symbols):
    """LUDB: '(' onset, 'p'/QRS-symbol/'t' peak, ')' offset, grouped
    per wave. Returns list of beats: dicts with p/qrs/t (on, peak, off)
    sample indices where annotated."""
    beats, cur = [], {}
    pending_on = None
    for s, sym in zip(samples, symbols):
        if sym == "(":
            pending_on = int(s)
        elif sym == ")":
            if cur.get("_wave"):
                cur[cur["_wave"]][2] = int(s)
                if cur["_wave"] == "t":
                    beats.append({k: v for k, v in cur.items()
                                  if not k.startswith("_")})
                    cur = {}
            pending_on = None
        else:
            wave = "p" if sym == "p" else "t" if sym == "t" else "qrs"
            if wave == "p" and cur:
                beats.append({k: v for k, v in cur.items()
                              if not k.startswith("_")})
                cur = {}
            cur[wave] = [pending_on, int(s), None]
            cur["_wave"] = wave
            pending_on = None
    if cur:
        beats.append({k: v for k, v in cur.items() if not k.startswith("_")})
    return [b for b in beats if "qrs" in b]


def delineate_full(sig, fns):
    """delineate() plus the fiducial indices it computes internally
    (QRS on/off, P onset, T peak/end), recomputed with the same helper
    functions so onset/offset errors can be scored. Interval values
    come from delineate() itself."""
    delineate, qrs_bounds, p_onset, t_wave, baseline = fns
    beats, failures = delineate(sig)
    peaks = [b["r_idx"] for b in beats]
    for i, b in enumerate(beats):
        r = b["r_idx"]
        on, off, err = qrs_bounds(sig, r)
        if err:
            continue
        b["qrs_on"], b["qrs_off"] = on, off
        base = baseline(sig, on)
        if base is None:
            continue
        p_on, err = p_onset(sig, on, base)
        if not err:
            b["p_on"] = p_on
        next_r = peaks[i + 1] if i + 1 < len(peaks) else None
        t_pk, t_amp, t_end, err = t_wave(sig, off, r, next_r, base)
        if t_pk is not None:
            b["t_peak"] = t_pk
        if t_end is not None and not err:
            b["t_end"] = t_end
    return beats, failures


def err_stats(errs_ms, tol=None):
    e = np.asarray(errs_ms, dtype=float)
    if len(e) == 0:
        return {"n": 0}
    out = {"n": int(len(e)), "bias_ms": float(e.mean()),
           "sd_ms": float(e.std(ddof=1)) if len(e) > 1 else 0.0,
           "mae_ms": float(np.abs(e).mean()),
           "median_ae_ms": float(np.median(np.abs(e))),
           "p90_ae_ms": float(np.percentile(np.abs(e), 90))}
    if tol:
        out[f"pct_within_{tol:g}ms"] = float(100 * np.mean(np.abs(e) <= tol))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="delineator_validation_results.json")
    ap.add_argument("--records", default="1-200")
    args = ap.parse_args()
    import wfdb
    delineate_fns = load_delineator()
    sos = butter(4, 0.5, btype="highpass", fs=FS, output="sos")
    lo, hi = (int(x) for x in args.records.split("-"))

    # errors[space][lead][measure] = [ms...]; counts likewise
    errors = {sp: defaultdict(lambda: defaultdict(list))
              for sp in ("raw", "pipeline_hp05")}
    counts = {sp: defaultdict(Counter) for sp in errors}
    fail_codes = {sp: defaultdict(Counter) for sp in errors}

    for rec in range(lo, hi + 1):
        base = str(Path(args.data) / str(rec))
        try:
            record = wfdb.rdrecord(base)
        except Exception as e:
            print(f"record {rec}: unreadable {e}", file=sys.stderr)
            for space in counts:
                for lead in LEADS:
                    counts[space][lead]["unreadable_record"] += 1
            continue
        if record.fs != FS or record.sig_len != 5000:
            raise ValueError(f"record {rec}: fs={record.fs} sig_len={record.sig_len}, expected 500 Hz/5000")
        sig_names = [s.lower() for s in record.sig_name]
        for lead in LEADS:
            if lead not in sig_names:
                continue
            sig_raw = record.p_signal[:, sig_names.index(lead)].astype(float)
            try:
                ann = wfdb.rdann(base, lead)
            except Exception:
                for space in counts:
                    counts[space][lead]["no_annotation_file"] += 1
                continue
            ref = parse_annotations(ann.sample, ann.symbol)
            for space, sig in (("raw", sig_raw),
                               ("pipeline_hp05", sosfiltfilt(sos, sig_raw))):
                beats, failures = delineate_full(sig, delineate_fns)
                fail_codes[space][lead].update(failures)
                c = counts[space][lead]
                c["ref_beats"] += len(ref)
                c["det_beats"] += len(beats)
                used = set()
                for rb in ref:
                    r_ref = rb["qrs"][1]
                    best, best_d = None, int(0.100 * FS) + 1
                    for j, b in enumerate(beats):
                        if j in used:
                            continue
                        d = abs(b["r_idx"] - r_ref)
                        if d < best_d:
                            best, best_d = j, d
                    if best is None:
                        c["ref_missed"] += 1
                        continue
                    used.add(best)
                    b = beats[best]
                    c["matched"] += 1
                    E = errors[space][lead]
                    def add(name, det, refv):
                        if det is not None and refv is not None:
                            E[name].append((det - refv) / FS * 1000.0)
                    def add_ms(name, det_ms, ref_ms):
                        if det_ms is not None and ref_ms is not None:
                            E[name].append(det_ms - ref_ms)
                    add("r_peak", b["r_idx"], r_ref)
                    add("qrs_onset", b.get("qrs_on"), rb["qrs"][0])
                    add("qrs_offset", b.get("qrs_off"), rb["qrs"][2])
                    if "qrs" in rb and rb["qrs"][0] is not None and rb["qrs"][2] is not None:
                        add_ms("qrs_duration", b.get("qrs_ms"),
                            (rb["qrs"][2] - rb["qrs"][0]) / FS * 1000.0)
                    if "p" in rb:
                        add("p_onset", b.get("p_on"), rb["p"][0])
                        if rb["p"][0] is not None and rb["qrs"][0] is not None:
                            add_ms("pr_interval", b.get("pr_ms"),
                                (rb["qrs"][0] - rb["p"][0]) / FS * 1000.0)
                    if "t" in rb:
                        add("t_peak", b.get("t_peak"), rb["t"][1])
                        add("t_end", b.get("t_end"), rb["t"][2])
                        if rb["t"][2] is not None and rb["qrs"][0] is not None:
                            add_ms("qt_interval", b.get("qt_ms"),
                                (rb["t"][2] - rb["qrs"][0]) / FS * 1000.0)
                c["det_extra"] += len(beats) - len(used)

    tol_map = {"qrs_duration": 10.0, "pr_interval": 10.0, "qt_interval": 25.0,
               "qrs_onset": 10.0, "qrs_offset": 10.0, "p_onset": 10.0,
               "t_end": 25.0, "r_peak": 10.0, "t_peak": 25.0}
    result = {
        "dataset": "LUDB 1.0.1 (PhysioNet, DOI 10.13026/eegm-h675), "
                   "200 records, 500 Hz, per-lead manual delineation",
        "delineator": "agreement_prqt.py delineate(), extracted verbatim, "
                      "parameters frozen as in paper",
        "protocol": "matched R within 100 ms of annotated QRS peak; "
                    "errors delineator-annotation in ms; pipeline_hp05 = "
                    "0.5 Hz zero-phase Butterworth high-pass (paper space), "
                    "primary; raw = unfiltered LUDB mV",
        "spaces": {},
    }
    for space in errors:
        result["spaces"][space] = {}
        pooled = defaultdict(list)
        pooled_counts = Counter()
        for lead in LEADS:
            c = counts[space][lead]
            entry = {"counts": dict(c),
                     "delineator_failure_codes": dict(fail_codes[space][lead]),
                     "errors": {}}
            for meas, errs in sorted(errors[space][lead].items()):
                entry["errors"][meas] = err_stats(errs, tol_map.get(meas))
                if lead != "ii":
                    pooled[meas].extend(errs)
            if lead != "ii":
                pooled_counts.update(c)
            result["spaces"][space][lead] = entry
        result["spaces"][space]["chest_pooled_v1_v6"] = {
            "counts": dict(pooled_counts),
            "errors": {m: err_stats(e, tol_map.get(m))
                       for m, e in sorted(pooled.items())}}
    Path(args.out).write_text(json.dumps(result, indent=1))
    # console summary: primary space, chest pooled + per lead QRS/PR/QT
    for space in ("pipeline_hp05", "raw"):
        print(f"\n== {space} ==")
        for lead in LEADS + ["chest_pooled_v1_v6"]:
            e = result["spaces"][space][lead]
            c = e["counts"]
            line = (f"{lead:22s} ref={c.get('ref_beats',0)} "
                    f"matched={c.get('matched',0)} missed={c.get('ref_missed',0)} "
                    f"extra={c.get('det_extra',0)}")
            for meas in ("qrs_duration", "pr_interval", "qt_interval"):
                s = e["errors"].get(meas, {"n": 0})
                if s["n"]:
                    line += (f" | {meas} n={s['n']} bias={s['bias_ms']:+.1f} "
                             f"sd={s['sd_ms']:.1f} mae={s['mae_ms']:.1f}")
            print(line)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
