"""Canonical boundary-independent amplitude metrics (manuscript v27).

ONE definition, used for every amplitude number in the main text:

- R peaks detected on recorded lead II (scipy find_peaks,
  distance=200 samples = 0.4 s, prominence=0.5 normalised units);
  peaks kept 25 <= peak < SEQ_LEN-50 so all fixed offsets exist.
- R amplitude per reconstructed chest lead = maximum within
  +/-20 samples (+/-40 ms at 500 Hz) of each lead-II R peak, in mV
  after de-normalising with reconstruction stats. No baseline
  subtraction (not baseline-referenced R amplitude).
- ST proxy = signal value at R+40 samples (R+80 ms), mV, no J-point.
- T proxy = maximum at R+100..R+200 samples (R+200-400 ms), mV.
Signals are 0.5 Hz high-pass filtered; these are fidelity proxies,
not clinical measurements. No delineator boundaries are used.

History: an earlier morphology pass (revision_experiments.morphology)
detected R peaks on each true chest lead (distance=250) and took the
value at the exact R sample over ~23.5k beats/lead, giving larger
R-peak MAE (0.145/0.250/0.165 mV) than the lead-II +/-40 ms
definition over 29,805 beats (0.110/0.215/0.144 mV). Those
morphology-pass amplitude/ST/T values and its QRS-width proxy are
superseded and are not reported in v27.

Usage:
  python amplitude_metrics.py            # regenerate manuscript table
                                         # from saved result JSONs
  compute_amplitude_metrics(...)         # from prediction arrays
                                         # (e.g. on Kaggle with weights)
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

FS = 500
HALF_WIN = 20          # +/-40 ms
ST_OFFSET = 40         # R+80 ms
T_LO, T_HI = 100, 200  # R+200-400 ms
METHOD = ("R peaks on recorded lead II (find_peaks distance=200, "
          "prominence=0.5 normalised units); amplitude = max within "
          "+/-40 ms, mV, no baseline subtraction; ST proxy = value at "
          "R+80 ms; T proxy = max at R+200-400 ms; 0.5 Hz high-pass "
          "filtered signals, no J-point, no delineator boundaries")


def compute_amplitude_metrics(lead_ii, y_true_mv, pred_mv, lead_names):
    """lead_ii: (n, T) normalised recorded lead II.
    y_true_mv / pred_mv: (n, T, n_leads) in mV. Returns per-lead dict."""
    per = {lead: {"amp_true": [], "amp_pred": [], "st_err": [],
                  "t_err": []} for lead in lead_names}
    n_beats = 0
    for i in range(len(lead_ii)):
        peaks, _ = find_peaks(lead_ii[i], distance=200, prominence=0.5)
        peaks = peaks[(peaks >= 25) & (peaks < lead_ii.shape[1] - 50)]
        n_beats += len(peaks)
        for j, lead in enumerate(lead_names):
            for pk in peaks:
                lo, hi = pk - HALF_WIN, pk + HALF_WIN + 1
                per[lead]["amp_true"].append(float(y_true_mv[i, lo:hi, j].max()))
                per[lead]["amp_pred"].append(float(pred_mv[i, lo:hi, j].max()))
                per[lead]["st_err"].append(
                    float(pred_mv[i, pk + ST_OFFSET, j]
                          - y_true_mv[i, pk + ST_OFFSET, j]))
                per[lead]["t_err"].append(abs(
                    float(pred_mv[i, pk + T_LO:pk + T_HI, j].max())
                    - float(y_true_mv[i, pk + T_LO:pk + T_HI, j].max())))
    out = {"method": METHOD, "n_beats": int(n_beats), "per_lead": {}}
    for lead, d in per.items():
        at, ap = np.asarray(d["amp_true"]), np.asarray(d["amp_pred"])
        st, te = np.asarray(d["st_err"]), np.asarray(d["t_err"])
        out["per_lead"][lead] = {
            "n_beats": int(len(at)),
            "amp_mae_mv": float(np.abs(ap - at).mean()),
            "amp_mean_ratio_pred_over_true": float(ap.mean() / at.mean()),
            "amp_variance_ratio_pred_over_true": float(ap.var() / at.var()),
            "amp_pearson_r": float(np.corrcoef(at, ap)[0, 1]),
            "st_proxy_mae_mv": float(np.abs(st).mean()),
            "st_proxy_bias_mv": float(st.mean()),
            "t_proxy_mae_mv": float(te.mean()) if len(te) else None,
        }
    return out


def regenerate_from_saved(root):
    """Rebuild the v27 manuscript amplitude table from the saved
    strengthening clinical JSON (same definition as above; verified
    against strengthening.clinical_metrics) plus sample-wise waveform
    Pearson/PRD from the revision morphology JSON (per-sample metrics,
    independent of beat definition). QRS-width proxy is dropped."""
    root = Path(root)
    clin = json.loads((root / "results/strengthening-2026-12-24"
                       / "strengthening_eval.json").read_text())["clinical"]
    assert clin["n_beats"] == 29805, clin["n_beats"]
    assert "+-40ms" in clin["method"] and "R+80ms" in clin["method"]
    rev_path = (root / "results/revision-2026-12-26/revision_results.json")
    morph = (json.loads(rev_path.read_text())["morphology_joint_5lead"]
             if rev_path.exists() else {})
    table = {"method": METHOD, "config": "5-lead joint",
             "n_beats": clin["n_beats"], "per_lead": {}}
    for lead in ["V2", "V4", "V5"]:
        c = clin["per_lead"][lead]
        row = {k: c[k] for k in
               ["amp_mae_mv", "amp_mean_ratio_pred_over_true",
                "amp_variance_ratio_pred_over_true", "amp_pearson_r",
                "st_proxy_mae_mv", "st_proxy_bias_mv"]}
        if lead in morph:  # sample-wise, beat-definition independent
            row["waveform_pearson_r"] = morph[lead]["pearson_r"]
            row["prd_percent"] = morph[lead]["PRD_percent"]
            row["waveform_r2"] = morph[lead]["R2"]
        table["per_lead"][lead] = row
    return table


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    table = regenerate_from_saved(here)
    out = here / "results/amplitude_metrics_v27.json"
    out.write_text(json.dumps(table, indent=1))
    for lead, r in table["per_lead"].items():
        print(lead, " ".join(f"{k}={v:.3f}" for k, v in r.items()))
    print("n_beats", table["n_beats"], "->", out)
