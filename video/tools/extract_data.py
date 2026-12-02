"""Extract the exact series behind the paper figures into src/data.json for the animations."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT.parent / "results"
A = json.loads((R / "aurelien_audit.json").read_text())
P = json.loads((R / "physiology.json").read_text())
C = json.loads((R / "study11/finite_curves.json").read_text())["audited_decoding"]["signals"]
M = json.loads((R / "generalization_clinical.json").read_text())["module10e_clinical_monitoring"]
r3 = lambda v: round(float(v), 4)

out = {"cascade": {k: {"d": [r3(x) for x in C[k]["d"]], "low": [r3(x) for x in C[k]["low"]],
                       "high": [r3(x) for x in C[k]["high"]]} for k in ["eeg_central_delta", "hr", "resp_amp", "sc"]},
       "cascade_t": [-2.5 + i for i in range(15)]}

eff, rr = P["ecg_morphology"]["ecg_effects"], P["ecg_morphology"]["ecg_rr_controlled_and_coupling"]
rows = [("rr", "RR interval", "pos"), ("hr", "Heart rate", "pos"), ("qtc_baz", "QTc Bazett", "art"),
        ("qtc_frid", "QTc Fridericia", "art"), ("rt_pk", "R-T interval", "art"), ("qt", "QT interval", "art"),
        ("t_amp", "T-wave amplitude", "neg"), ("pr_on", "PR interval", "neg"), ("qrs", "QRS duration", "neg"),
        ("rmssd", "HRV (RMSSD)", "neg"), ("pr_pk", "P-R peak", "neg"), ("pr_seg", "PR segment", "neg")]
out["ecg"] = []
for k, lab, kind in rows:
    v, lo, hi, _ = eff[k]["vid_change"]["stress"]
    out["ecg"].append({"key": k, "label": lab, "kind": kind, "d": r3(v), "lo": r3(lo), "hi": r3(hi),
                       "adj": r3(rr[k]["rr_controlled"][0]) if kind == "art" else None})

m, s = A["main_models_284"], A["sanity_controls"]
def mt(x): return {"auc": r3(x["within_person_auc"]["mean"]), "auc_ci": [r3(v) for v in x["within_person_auc"]["ci95"]],
                   "f1": r3(x["macro_f1_calibrated"]["value"])}
out["models"] = [{"name": n, **mt(x)} for n, x in [
    ("Ridge (valence & arousal)", m["ridge_va_nested_no_pca"]["metrics"]), ("Random forest", m["rf_nested"]["metrics"]),
    ("XGBoost", m["xgb_nested"]["metrics"]), ("Logistic regression", m["logreg_nested_pca64"]["metrics"]),
    ("Gradient boosting", m["gbdt_nested"]["metrics"]), ("Neural network (MLP)", m["mlp_nested_balanced"]["metrics"])]]
out["controls"] = [{"name": n, **mt(x)} for n, x in [
    ("Before the clip", s["pre_onset_strict_0s"]["logreg"]), ("Trial order", s["epoch_number"]["logreg"]),
    ("Shuffled labels", s["shuffled_labels"]["xgb"])]]

sw = A["hyperparam_sensitivity_284"]
sweeps = [("Ridge", ["alpha=100000", "alpha=10000", "alpha=1000", "alpha=100", "alpha=10", "alpha=1"], "ridge_va"),
          ("Random forest", ["depth=3_leaf=40", "depth=6_leaf=20", "depth=10_leaf=10", "depth=None_leaf=5"], "rf"),
          ("XGBoost", ["d=2_lr=0.03_l2=10", "d=3_lr=0.03_l2=10", "d=3_lr=0.05_l2=50", "d=5_lr=0.05_l2=10", "d=7_lr=0.05_l2=1"], "xgb"),
          ("Logistic", ["C=0.0001", "C=0.001", "C=0.01", "C=0.1", "C=1.0", "C=10.0"], "logreg"),
          ("MLP", ["h=(128, 64)_a=10.0", "h=(64, 32)_a=3.0", "h=(32,)_a=1.0", "h=(64, 32)_a=0.1"], "mlp")]
out["sweep"] = [{"name": n, "auc": [r3(sw[f][k]["within_person_auc"]["mean"]) for k in ks]} for n, ks, f in sweeps]

fi = A["feature_importances_284"]
fams = [("EEG_Bands", "EEG brain waves"), ("EDA_SC", "Sweat (EDA)"), ("EEG_Spatial", "EEG spatial pattern"),
        ("EEG_TemporalVar", "EEG fluctuations"), ("ECG_PQRST", "ECG waveform"), ("Respiration", "Breathing"),
        ("ECG_HR_RR", "Heart rate")]
out["importance"] = [{"name": lab, "xgb": r3(fi["xgb"]["by_family_oof_perm"][k]["auc_drop_mean"] * 100),
                      "rf": r3(fi["rf"]["by_family_oof_perm"][k]["auc_drop_mean"] * 100)} for k, lab in fams]
ab = A["modality_ablations_284"]
out["only"] = {k: r3(ab[f"only_{k}"]["ridge_va"]["within_person_auc"]["mean"]) for k in ["eeg", "eda", "ecg", "resp"]}
out["drop_pqrst"] = r3(ab["drop_ecg_pqrst"]["ridge_va"]["within_person_auc"]["mean"])

out["monitoring"] = []
for key, lab in [("stress_strict37_vs_relaxed64", "Strong stress vs relaxed"),
                 ("acute_threat_vs_calm_neutral", "Acute threat vs calm"),
                 ("stress_standard_vs_nonstress", "Standard stress vs rest")]:
    bk = M[key]["S07_enriched"]["by_k"]; ks = sorted(bk, key=int)
    out["monitoring"].append({"name": lab, "t": [bk[k]["window_seconds"] for k in ks],
                              "auc": [r3(bk[k]["auc"]["mean"]) for k in ks]})
out["tsne"] = {k: A["emotion_tsne"][k] for k in ["n_tsne_subsample", "knn15_purity_tsne2d", "kmeans_k7_ari_emotion"]}
(ROOT / "src/data.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ["models", "controls", "only", "drop_pqrst"]}, indent=0)[:1500])
print([ (r["label"], r["d"], r["adj"]) for r in out["ecg"]])
print(out["monitoring"][2])
