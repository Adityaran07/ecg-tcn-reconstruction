#!/usr/bin/env python3
"""Second-delineator cross-check: NeuroKit2 ecg_delineate (DWT method)
on LUDB chest leads, scored against the same manual annotations as
delineator_validation.py, plus head-to-head interval agreement with the
paper delineator on beats both delineators measure.

Purpose: separate "reconstruction disagreement" from "delineator error"
in the agreement analysis. If an established delineator is far more
accurate on LUDB, the paper's wide LoA partly reflects its simple
delineator; if both struggle similarly, waveform disagreement is more
likely reconstruction-driven. Either outcome is reported as-is.

Protocol mirrors delineator_validation.py: V1-V6 + II, pipeline space
(0.5 Hz zero-phase high-pass) primary, raw secondary; R matching
within 100 ms of annotated QRS peak; errors in ms; failures counted.
NeuroKit2 is run on the same filtered signal; its internal cleaning is
disabled where the API allows (method='dwt' on ecg_clean output is
NeuroKit's documented pipeline, so ecg_clean is applied and stated).

Usage: python3 delineator_crosscheck_neurokit.py --data /path/ludb/data
Requires: neurokit2, wfdb, numpy, scipy.
"""
from __future__ import annotations
import argparse, json, sys, warnings
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from delineator_validation import (FS, LEADS, parse_annotations,
                                  load_delineator, delineate_full, err_stats)

warnings.filterwarnings("ignore")


def neurokit_beats(sig):
    """Returns list of dicts r_idx/qrs_on/qrs_off/p_on/t_peak/t_end
    (sample indices, may be None) or (None, reason)."""
    import neurokit2 as nk
    try:
        clean = nk.ecg_clean(sig, sampling_rate=FS, method="neurokit")
        _, info = nk.ecg_peaks(clean, sampling_rate=FS, method="neurokit")
        rpeaks = info["ECG_R_Peaks"]
        if len(rpeaks) == 0:
            return None, "nk_no_rpeaks"
        _, waves = nk.ecg_delineate(clean, rpeaks, sampling_rate=FS,
                                     method="dwt")
    except Exception as e:
        return None, f"nk_error:{type(e).__name__}"
    def col(name, i):
        v = waves.get(name, [np.nan] * len(rpeaks))[i]
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    beats = []
    for i, r in enumerate(rpeaks):
        beats.append({"r_idx": int(r),
                      "qrs_on": col("ECG_R_Onsets", i),
                      "qrs_off": col("ECG_R_Offsets", i),
                      "p_on": col("ECG_P_Onsets", i),
                      "t_peak": col("ECG_T_Peaks", i),
                      "t_end": col("ECG_T_Offsets", i)})
    return beats, None


def intervals(b):
    out = {}
    if b.get("qrs_on") is not None and b.get("qrs_off") is not None:
        out["qrs_duration"] = (b["qrs_off"] - b["qrs_on"]) / FS * 1000
    if b.get("p_on") is not None and b.get("qrs_on") is not None:
        out["pr_interval"] = (b["qrs_on"] - b["p_on"]) / FS * 1000
    if b.get("t_end") is not None and b.get("qrs_on") is not None:
        out["qt_interval"] = (b["t_end"] - b["qrs_on"]) / FS * 1000
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="delineator_crosscheck_results.json")
    ap.add_argument("--records", default="1-200")
    args = ap.parse_args()
    import wfdb, neurokit2 as nk
    fns = load_delineator()
    sos = butter(4, 0.5, btype="highpass", fs=FS, output="sos")
    lo, hi = (int(x) for x in args.records.split("-"))

    errors = {sp: defaultdict(lambda: defaultdict(list))
              for sp in ("raw", "pipeline_hp05")}
    counts = {sp: defaultdict(Counter) for sp in errors}
    head2head = defaultdict(list)   # paper - neurokit, pipeline space, chest
    h2h_counts = Counter()

    for rec in range(lo, hi + 1):
        base = str(Path(args.data) / str(rec))
        try:
            record = wfdb.rdrecord(base)
        except Exception:
            continue
        names = [s.lower() for s in record.sig_name]
        for lead in LEADS:
            if lead not in names:
                continue
            sig_raw = record.p_signal[:, names.index(lead)].astype(float)
            try:
                ann = wfdb.rdann(base, lead)
            except Exception:
                continue
            ref = parse_annotations(ann.sample, ann.symbol)
            for space, sig in (("raw", sig_raw),
                               ("pipeline_hp05", sosfiltfilt(sos, sig_raw))):
                beats, reason = neurokit_beats(sig)
                c = counts[space][lead]
                c["ref_beats"] += len(ref)
                if beats is None:
                    c[f"record_failed:{reason}"] += 1
                    c["ref_missed"] += len(ref)
                    continue
                c["det_beats"] += len(beats)
                used = set()
                for rb in ref:
                    r_ref = rb["qrs"][1]
                    best, best_d = None, int(0.1 * FS) + 1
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
                    iv = intervals(b)
                    def add(name, det, refv):
                        if det is not None and refv is not None:
                            E[name].append((det - refv) / FS * 1000)
                    def add_ms(name, det, refv):
                        if det is not None and refv is not None:
                            E[name].append(det - refv)
                    add("qrs_onset", b["qrs_on"], rb["qrs"][0])
                    add("qrs_offset", b["qrs_off"], rb["qrs"][2])
                    if rb["qrs"][0] is not None and rb["qrs"][2] is not None:
                        add_ms("qrs_duration", iv.get("qrs_duration"),
                               (rb["qrs"][2] - rb["qrs"][0]) / FS * 1000)
                    if "p" in rb:
                        add("p_onset", b["p_on"], rb["p"][0])
                        if rb["p"][0] is not None and rb["qrs"][0] is not None:
                            add_ms("pr_interval", iv.get("pr_interval"),
                                   (rb["qrs"][0] - rb["p"][0]) / FS * 1000)
                    if "t" in rb:
                        add("t_peak", b["t_peak"], rb["t"][1])
                        add("t_end", b["t_end"], rb["t"][2])
                        if rb["t"][2] is not None and rb["qrs"][0] is not None:
                            add_ms("qt_interval", iv.get("qt_interval"),
                                   (rb["t"][2] - rb["qrs"][0]) / FS * 1000)
                c["det_extra"] += len(beats) - len(used)
                # head-to-head vs paper delineator, pipeline space, chest
                if space == "pipeline_hp05" and lead != "ii" and beats:
                    paper_beats, _ = delineate_full(sig, fns)
                    used_p = set()
                    for b in beats:
                        best, best_d = None, int(0.1 * FS) + 1
                        for j, pb in enumerate(paper_beats):
                            if j in used_p:
                                continue
                            d = abs(pb["r_idx"] - b["r_idx"])
                            if d < best_d:
                                best, best_d = j, d
                        if best is None:
                            continue
                        used_p.add(best)
                        pb = paper_beats[best]
                        h2h_counts["paired_beats"] += 1
                        niv = intervals(b)
                        for meas, pkey in (("qrs_duration", "qrs_ms"),
                                           ("pr_interval", "pr_ms"),
                                           ("qt_interval", "qt_ms")):
                            if pb.get(pkey) is not None and meas in niv:
                                head2head[meas].append(pb[pkey] - niv[meas])

    tol = {"qrs_duration": 10, "pr_interval": 10, "qt_interval": 25,
           "qrs_onset": 10, "qrs_offset": 10, "p_onset": 10,
           "t_end": 25, "t_peak": 25}
    result = {"dataset": "LUDB 1.0.1 (PhysioNet DOI 10.13026/eegm-h675)",
              "second_delineator": f"NeuroKit2 {nk.__version__} "
                                   "ecg_clean+ecg_peaks+ecg_delineate(dwt)",
              "protocol": "same matching/tolerances as delineator_validation.py",
              "spaces": {}}
    for space in errors:
        result["spaces"][space] = {}
        pooled, pc = defaultdict(list), Counter()
        for lead in LEADS:
            entry = {"counts": dict(counts[space][lead]),
                     "errors": {m: err_stats(e, tol.get(m)) for m, e in
                                sorted(errors[space][lead].items())}}
            result["spaces"][space][lead] = entry
            if lead != "ii":
                pc.update(counts[space][lead])
                for m, e in errors[space][lead].items():
                    pooled[m].extend(e)
        result["spaces"][space]["chest_pooled_v1_v6"] = {
            "counts": dict(pc),
            "errors": {m: err_stats(e, tol.get(m)) for m, e in
                       sorted(pooled.items())}}
    result["head_to_head_paper_minus_neurokit_pipeline_chest"] = {
        "counts": dict(h2h_counts),
        "errors": {m: err_stats(e, tol.get(m)) for m, e in
                   sorted(head2head.items())}}
    Path(args.out).write_text(json.dumps(result, indent=1))
    for space in ("pipeline_hp05", "raw"):
        e = result["spaces"][space]["chest_pooled_v1_v6"]
        print(space, e["counts"])
        for m, s in e["errors"].items():
            if s["n"]:
                print(f"  {m:14s} n={s['n']} bias={s['bias_ms']:+.1f} "
                      f"sd={s['sd_ms']:.1f} mae={s['mae_ms']:.1f}")
    print("head2head", result["head_to_head_paper_minus_neurokit_pipeline_chest"]["counts"])
    for m, s in result["head_to_head_paper_minus_neurokit_pipeline_chest"]["errors"].items():
        if s["n"]:
            print(f"  {m:14s} n={s['n']} bias={s['bias_ms']:+.1f} sd={s['sd_ms']:.1f} mae={s['mae_ms']:.1f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
