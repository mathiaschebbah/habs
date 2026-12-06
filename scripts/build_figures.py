"""Generate all English figures for paper/submission_paper.tex from results/*.json.

Produces four deterministic two-panel PDFs in ``paper/figures/`` (Figure 2,
``fig2_tsne_emotions.pdf``, is generated directly from trial-level data by
``experiments/tabular_benchmark.py``):
- ``fig1_chronology_ecg.pdf``: 10-second multi-organ timeline + 12 ECG markers
- ``fig3_models_checks.pdf``: tabular ML benchmark + complexity sweep
- ``fig4_deep_multimodal_jepa.pdf``: multimodal deep learning/FT + JEPA coupling
- ``fig5_sensors_latency.pdf``: sensor permutation importance + 10 s to 100 s curve
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

C_BLUE = "#1b4f72"
C_RED = "#b03a2e"
C_TEAL = "#117a65"
C_AMBER = "#b9770e"
C_PURPLE = "#6c3483"
C_GRAY = "#7f8c8d"


def load_results(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Load the seven verified aggregate JSON files backing the paper."""
    names = {
        "chronology": "chronology.json",
        "physiology": "physiology.json",
        "tabular": "tabular_benchmark.json",
        "monitoring": "monitoring_curves.json",
        "stack": "deep_multimodal_stack.json",
        "finetuning": "foundation_finetuning.json",
        "jepa": "jepa_coupling.json",
    }
    return {
        k: json.loads((results_dir / fname).read_text(encoding="utf-8"))
        for k, fname in names.items()
    }


def _save(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def plot_fig1_chronology_and_ecg(data: dict[str, Any], out_dir: Path) -> Path:
    """Figure 1: Multi-organ chronology over 10 s + all 12 ECG descriptors."""
    sig = data["chronology"]["audited_decoding"]["signals"]
    ecg_eff = data["physiology"]["ecg_morphology"]["ecg_effects"]
    ecg_rr = data["physiology"]["ecg_morphology"]["ecg_rr_controlled_and_coupling"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    x = np.arange(-2.5, 12.0, 1.0)
    ax.axvspan(0, 10, color="#eef4f7", zorder=0)
    ax.axhline(0, color="#666", ls=":", lw=0.9)
    ax.axvline(0, color="#444", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(10, color="#444", ls="--", lw=0.8, alpha=0.6)

    for key, label, col, fmt in (
        ("eeg_central_delta", "Brain (EEG delta)", C_BLUE, "o-"),
        ("hr", "Heart (rate)", C_RED, "s-"),
        ("resp_amp", "Breathing (amplitude)", C_AMBER, "^-"),
        ("sc", "Sweating (EDA)", C_TEAL, "D-"),
    ):
        d = sig[key]
        ax.fill_between(x, d["low"], d["high"], color=col, alpha=0.10)
        ax.plot(x, d["d"], fmt, color=col, lw=1.7, ms=3.4, label=label)

    ax.text(0.35, 0.225, "0–1 s: cortical\nalert", fontsize=7.6, color=C_BLUE, fontweight="bold", va="top")
    ax.text(1.5, -0.135, "1–3 s: heart &\nbreath slow", fontsize=7.6, color=C_RED, fontweight="bold", va="top")
    ax.text(5.5, 0.225, "4–10 s: delayed\nsweating rise", fontsize=7.6, color=C_TEAL, fontweight="bold", va="top")

    ax.set_xlim(-3, 12)
    ax.set_ylim(-0.185, 0.255)
    ax.set_xlabel("Time from video onset (s)")
    ax.set_ylabel("Stress vs calm shift (effect size d)")
    ax.set_title("A. Chronology of the four organs over 10 seconds", fontsize=9.6, fontweight="bold", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, fontsize=8.0, frameon=False)
    ax.grid(alpha=0.18)

    ecg_rows = [
        ("rr", "RR interval (vagal brake)", "pos"),
        ("hr", "Heart rate (HR)", "pos"),
        ("qtc_baz", "Bazett QTc (rate artifact)", "art"),
        ("qtc_frid", "Fridericia QTc (rate artifact)", "art"),
        ("rt_pk", "R–T interval (rate artifact)", "art"),
        ("qt", "Raw QT interval", "art"),
        ("t_amp", "T-wave amplitude", "neg"),
        ("pr_on", "Clinical PR interval", "neg"),
        ("qrs", "QRS duration", "neg"),
        ("rmssd", "HRV (10 s RMSSD)", "neg"),
        ("pr_pk", "P–R peak", "neg"),
        ("pr_seg", "PR segment (AV node)", "neg"),
    ]
    yb = np.arange(len(ecg_rows))[::-1]
    bx.axvline(0, color="#555", ls=":", lw=0.9)

    shown_leg: set[str] = set()
    for i, (k, _lbl_en, kind) in enumerate(ecg_rows):
        val, lo, hi, _ = ecg_eff[k]["vid_change"]["stress"]
        y = yb[i]
        if kind == "pos":
            lbl = "Real effect (vagal brake)" if "pos" not in shown_leg else None
            shown_leg.add("pos")
            bx.barh(y, val, height=0.58, color=C_BLUE, alpha=0.88, label=lbl)
            bx.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor="#111", capsize=2, lw=1.0)
        elif kind == "art":
            adj_val = ecg_rr[k]["rr_controlled"][0]
            lbl_raw = "Raw (rate-driven)" if "art" not in shown_leg else None
            lbl_adj = "After heart-rate control" if "art" not in shown_leg else None
            shown_leg.add("art")
            bx.barh(y, val, height=0.58, color=C_AMBER, alpha=0.45, edgecolor=C_AMBER, hatch="///", label=lbl_raw)
            bx.plot(adj_val, y, "o", color="#111", ms=4.5, zorder=5, label=lbl_adj)
        else:
            lbl = "Null effect over 10 s" if "neg" not in shown_leg else None
            shown_leg.add("neg")
            bx.barh(y, val, height=0.58, color=C_GRAY, alpha=0.55, label=lbl)
            bx.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor="#555", capsize=2, lw=0.9)

    bx.set_yticks(yb, [r[1] for r in ecg_rows], fontsize=8.0)
    bx.set_xlim(-0.18, 0.19)
    bx.set_xlabel("Stress effect on ECG (d)")
    bx.set_title("B. Verdict on all 12 tested ECG markers", fontsize=9.6, fontweight="bold", loc="left")
    bx.legend(loc="lower center", bbox_to_anchor=(0.45, -0.36), ncol=2, fontsize=7.4, frameon=False)
    bx.grid(axis="x", alpha=0.18)

    fig.tight_layout()
    return _save(fig, out_dir, "fig1_chronology_ecg.pdf")


def plot_fig3_models_and_checks(data: dict[str, Any], out_dir: Path) -> Path:
    """Figure 3: Mainstream tabular ML benchmark + complexity sweep."""
    m284 = data["tabular"]["main_models_284"]
    san = data["tabular"]["sanity_controls"]
    sw = data["tabular"]["hyperparam_sensitivity_284"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    entries = [
        ("Ridge regression (V & A)", m284["ridge_va_nested_no_pca"]["metrics"], False),
        ("Random Forest (RF)", m284["rf_nested"]["metrics"], False),
        ("XGBoost", m284["xgb_nested"]["metrics"], False),
        ("Logistic regression", m284["logreg_nested_pca64"]["metrics"], False),
        ("Gradient Boosting (GBDT)", m284["gbdt_nested"]["metrics"], False),
        ("Neural network (MLP)", m284["mlp_nested_balanced"]["metrics"], False),
        ("Before the clip (< 0 s)", san["pre_onset_strict_0s"]["logreg"], True),
        ("Trial order only", san["epoch_number"]["logreg"], True),
        ("Shuffled labels", san["shuffled_labels"]["xgb"], True),
    ]

    ys = np.arange(len(entries))[::-1]
    ax.axvspan(0.47, 0.505, color="#f2f3f4", zorder=0)
    ax.axvline(0.50, color="#666", ls=":", lw=1.0)
    ax.axhline(2.5, color="#bbb", ls="--", lw=0.9)
    ax.text(0.472, 8.35, "Chance\n(0.50)", fontsize=7.3, color="#666", va="top")

    for i, (_lbl, mt, is_ctrl) in enumerate(entries):
        y = ys[i]
        auc = mt["within_person_auc"]["mean"]
        alo, ahi = mt["within_person_auc"]["ci95"]
        f1 = mt["macro_f1_calibrated"]["value"]
        flo, fhi = mt["macro_f1_calibrated"]["ci95"]
        c_auc = C_GRAY if is_ctrl else C_BLUE
        c_f1 = "#a6acaf" if is_ctrl else C_RED

        ax.errorbar(
            auc,
            y + 0.14,
            xerr=[[auc - alo], [ahi - auc]],
            fmt="o",
            ms=5.0,
            capsize=2.5,
            lw=1.4,
            color=c_auc,
            label="ROC-AUC (ranking)" if i == 0 else None,
        )
        ax.errorbar(
            f1,
            y - 0.14,
            xerr=[[f1 - flo], [fhi - f1]],
            fmt="s",
            ms=4.3,
            capsize=2.5,
            lw=1.3,
            color=c_f1,
            label="Macro-F1 (decision)" if i == 0 else None,
        )
        if not is_ctrl:
            ax.text(ahi + 0.0025, y + 0.14, f"{auc:.2f}", va="center", fontsize=7.4, color=C_BLUE)

    ax.set_yticks(ys, [e[0] for e in entries], fontsize=8.4)
    ax.set_xlim(0.47, 0.598)
    ax.set_ylim(-0.6, len(entries) - 0.35)
    ax.set_xlabel("Score on unseen people and unseen videos")
    ax.set_title("A. Model comparison and negative controls", fontsize=9.6, fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=7.9, frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.20)

    curves = [
        ("Ridge", ["alpha=100000", "alpha=10000", "alpha=1000", "alpha=100", "alpha=10", "alpha=1"], sw["ridge_va"], C_BLUE, "o-"),
        ("Random Forest", ["depth=3_leaf=40", "depth=6_leaf=20", "depth=10_leaf=10", "depth=None_leaf=5"], sw["rf"], C_TEAL, "s-"),
        ("XGBoost", ["d=2_lr=0.03_l2=10", "d=3_lr=0.03_l2=10", "d=3_lr=0.05_l2=50", "d=5_lr=0.05_l2=10", "d=7_lr=0.05_l2=1"], sw["xgb"], C_RED, "^-"),
        ("Logistic", ["C=0.0001", "C=0.001", "C=0.01", "C=0.1", "C=1.0", "C=10.0"], sw["logreg"], C_AMBER, "D--"),
        ("MLP", ["h=(128, 64)_a=10.0", "h=(64, 32)_a=3.0", "h=(32,)_a=1.0", "h=(64, 32)_a=0.1"], sw["mlp"], C_PURPLE, "v--"),
    ]
    bx.axhline(0.50, color="#666", ls=":", lw=1.0)
    for cname, keys, dct, col, fmt in curves:
        xs = np.linspace(0.0, 1.0, len(keys))
        vals = [dct[k]["within_person_auc"]["mean"] for k in keys]
        bx.plot(xs, vals, fmt, color=col, lw=1.7, ms=4.5, label=cname)

    bx.annotate(
        "More complexity =\nworse generalization",
        xy=(0.82, 0.531),
        xytext=(0.06, 0.505),
        arrowprops={"arrowstyle": "->", "color": "#444", "lw": 1.1},
        fontsize=7.6,
        fontweight="bold",
        color="#333",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fcf3cf", "edgecolor": "#d4ac0d", "alpha": 0.90},
    )
    bx.set_xticks(
        [0.0, 0.5, 1.0],
        ["Simple model\n(tightly regularized)", "Moderate", "Complex model\n(weakly regularized)"],
        fontsize=8.0,
    )
    bx.set_ylim(0.495, 0.576)
    bx.set_ylabel("ROC-AUC (unseen people & videos)")
    bx.set_title("B. Effect of model complexity (hyperparameters)", fontsize=9.6, fontweight="bold", loc="left")
    bx.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, ncol=2)
    bx.grid(alpha=0.20)

    fig.tight_layout()
    return _save(fig, out_dir, "fig3_models_checks.pdf")


def plot_fig4_deep_multimodal_and_jepa(data: dict[str, Any], out_dir: Path) -> Path:
    """Figure 4: Deep multimodal fusion/FT progression + JEPA emotion coupling."""
    fin = data["stack"]["master_final_stack"]
    gpu2 = data["stack"]["gpu_v2"]
    reve = data["finetuning"]["reve_suite"]["models"]
    eegpt = data["finetuning"]["eegpt_suite"]["models"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    def _wp_ci(node: dict[str, Any]) -> tuple[float, float, float]:
        wp = node["within_person_auc"]
        return float(wp["mean"]), float(wp["ci95"][0]), float(wp["ci95"][1])

    def _s_ci(node: dict[str, Any]) -> tuple[float, float, float]:
        st = node["stress"]
        return float(st["auc"]), float(st["ci95"][0]), float(st["ci95"][1])

    rows = [
        ("Final 6-family stack (equal z)", *_wp_ci(fin["meta_ensembles_dev"]["master_top_specialists_equal_z"]), C_BLUE, "ens"),
        ("100% raw-signal GPU ensemble", *_s_ci(gpu2["gpu_ensembles"]["gpu_v2_all_multimodal_ensemble"]), C_BLUE, "ens"),
        ("4 frozen EEG foundation models", *_wp_ci(fin["base_models_dev"]["fam_fm_pretrained"]), C_TEAL, "eeg"),
        ("Multi-scale EEGNet (2.9k params)", *_wp_ci(fin["base_models_dev"]["eegnet_multiscale_10s_v2_direct"]), C_TEAL, "eeg"),
        ("Frozen REVE L2-sphere (RBF)", *_wp_ci(data["stack"]["cpu_r2_clean10s"]["base_models"]["reve_cs10_rbf"]), C_TEAL, "eeg"),
        ("Ridge baseline (284 tabular feat.)", *_wp_ci(fin["base_models_dev"]["ridge_va_284"]), C_GRAY, "base"),
        ("Compact raw multimodal (24k params)", *_wp_ci(fin["base_models_dev"]["compact_mm_fbcsp_periph_v2_blend"]), C_AMBER, "mm"),
        ("EEGPT FT top-50% EEG (12.8M)", *_s_ci(eegpt["eegpt_ft_top50_eeg"]["stress_direct"]), C_RED, "ft"),
        ("REVE-CrossModal-JEPA + MM FT", *_s_ci(reve["reve_crossmodal_jepa"]["finetuned_multimodal"]["stress_direct"]), C_RED, "ft"),
        ("REVE FT top-4 + raw encoders (13.3M)", *_s_ci(reve["reve_ft_top4_mm_encoders"]["stress_direct"]), C_RED, "ft"),
    ]

    ys = np.arange(len(rows))[::-1]
    base_auc = fin["base_models_dev"]["ridge_va_284"]["within_person_auc"]["mean"]
    ax.axvline(0.50, color="#888", ls=":", lw=0.9)
    ax.axvline(base_auc, color=C_GRAY, ls="--", lw=1.0, alpha=0.8)

    seen_leg: set[str] = set()
    leg_names = {
        "ens": "Late multimodal / GPU ensemble",
        "eeg": "Frozen FM or compact EEG CNN",
        "base": "284-feature tabular baseline",
        "mm": "Compact raw multimodal (24k)",
        "ft": "Heavy FT (13M) / large encoders",
    }
    for i, (_lbl, val, lo, hi, col, grp) in enumerate(rows):
        y = ys[i]
        lbl_leg = leg_names[grp] if grp not in seen_leg else None
        seen_leg.add(grp)
        ax.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="o", ms=5.3, capsize=2.6, lw=1.5, color=col, label=lbl_leg)
        ax.text(hi + 0.002, y, f"{val:.3f}", va="center", fontsize=7.3, color=col, fontweight="bold" if i == 0 else "normal")

    ax.set_yticks(ys, [r[0] for r in rows], fontsize=7.9)
    ax.set_xlim(0.495, 0.635)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Within-person ROC-AUC on dev (strict [-3, 10) s)")
    ax.set_title("A. Multimodal deep learning, fine-tuning, and hill-climbing", fontsize=9.4, fontweight="bold", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=7.1, frameon=False)
    ax.grid(axis="x", alpha=0.20)

    emos = [
        ("fear_minus_neutral", "Fear"),
        ("disgust_minus_neutral", "Disgust"),
        ("anger_minus_neutral", "Anger"),
        ("joy_minus_neutral", "Joy"),
        ("sadness_minus_neutral", "Sadness"),
        ("relaxation_minus_neutral", "Relaxation"),
    ]
    yb = np.arange(len(emos))[::-1]
    bx.axvline(0.0, color="#555", ls=":", lw=1.0)

    jepa_arch = data["jepa"]["architectures"]
    series_specs = [
        (jepa_arch["physio_jepa_allpairs"]["dev_oof_3x3"]["within_person_emotion_contrasts"], +0.21, C_BLUE, "o", "PhysioJEPA (dev, 147 IDs)"),
        (jepa_arch["physio_jepa_allpairs"]["unseen_people_replication"]["within_person_emotion_contrasts"], +0.07, C_TEAL, "s", "PhysioJEPA (62 unseen IDs)"),
        (jepa_arch["reve_multimodal_jepa_allpairs"]["dev_oof_3x3"]["within_person_emotion_contrasts"], -0.07, C_PURPLE, "^", "REVE-MM-JEPA (dev)"),
        (jepa_arch["reve_multimodal_jepa_allpairs"]["unseen_people_replication"]["within_person_emotion_contrasts"], -0.21, C_RED, "D", "REVE-MM-JEPA (62 unseen)"),
    ]
    for src, off, col, mk, lbl in series_specs:
        for i, (ck, _) in enumerate(emos):
            ed = src[ck]["eeg->eda"]["excess_diff"]
            m, lo, hi = float(ed["mean"]), float(ed["ci95"][0]), float(ed["ci95"][1])
            bx.errorbar(m, yb[i] + off, xerr=[[m - lo], [hi - m]], fmt=mk, ms=4.3, capsize=2.0, lw=1.2, color=col, label=lbl if i == 0 else None)

    bx.axhspan(yb[0] - 0.42, yb[0] + 0.42, color="#ebf5fb", zorder=0)
    bx.set_yticks(yb, [e[1] for e in emos], fontsize=8.3)
    bx.set_xlim(-0.068, 0.115)
    bx.set_xticks([-0.05, 0.00, 0.05, 0.10], ["-0.05", "0.00", "+0.05", "+0.10"], fontsize=8.3)
    bx.set_xlabel("Excess JEPA coupling EEG to EDA (vs neutral)")
    bx.set_title("B. Emotion-specific JEPA coupling (dev vs 62 unseen)", fontsize=9.4, fontweight="bold", loc="left")
    bx.legend(loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2, fontsize=7.1, frameon=False)
    bx.grid(axis="x", alpha=0.20)

    fig.tight_layout()
    return _save(fig, out_dir, "fig4_deep_multimodal_jepa.pdf")


def plot_fig5_sensors_and_latency(data: dict[str, Any], out_dir: Path) -> Path:
    """Figure 5: Sensor permutation importance + 10 s to 100 s monitoring curve."""
    imp_xgb = data["tabular"]["feature_importances_284"]["xgb"]["by_family_oof_perm"]
    imp_rf = data["tabular"]["feature_importances_284"]["rf"]["by_family_oof_perm"]
    m10e = data["monitoring"]["module10e_clinical_monitoring"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.0, 3.85), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )

    fams = [
        ("EEG_Bands", "EEG brain waves\n(early frontal/central delta)"),
        ("EDA_SC", "Sweating (EDA)\n(only 9 features)"),
        ("EEG_Spatial", "EEG spatial pattern"),
        ("EEG_TemporalVar", "EEG rapid fluctuations"),
        ("ECG_PQRST", "ECG waveform (P-QRS-T)"),
        ("Respiration", "Breathing"),
        ("ECG_HR_RR", "Heart rate (HR/RR)"),
    ]
    ys = np.arange(len(fams))[::-1]
    h = 0.34
    ax.barh(ys + h / 2, [imp_xgb[k]["auc_drop_mean"] * 100 for k, _ in fams], height=h, color=C_RED, alpha=0.86, label="XGBoost")
    ax.barh(ys - h / 2, [imp_rf[k]["auc_drop_mean"] * 100 for k, _ in fams], height=h, color=C_TEAL, alpha=0.86, label="Random Forest")
    ax.set_yticks(ys, [lbl for _, lbl in fams], fontsize=8.1)
    ax.set_xlim(0, 3.2)
    ax.set_xlabel("AUC drop when scrambling this sensor (AUC points)")
    ax.set_title("A. Which sensors actually drive detection", fontsize=9.6, fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.20)

    for key, label, col, fmt in (
        ("stress_strict37_vs_relaxed64", "Strong stress vs relaxed", C_RED, "o-"),
        ("acute_threat_vs_calm_neutral", "Acute threat vs calm", C_AMBER, "s-"),
        ("stress_standard_vs_nonstress", "Standard stress vs rest", C_BLUE, "^-"),
    ):
        by_k = m10e[key]["S07_enriched"]["by_k"]
        ks = sorted(by_k.keys(), key=int)
        xs = [by_k[k]["window_seconds"] for k in ks]
        ys_auc = [by_k[k]["auc"]["mean"] for k in ks]
        lo = [by_k[k]["auc"]["ci95"][0] for k in ks]
        hi = [by_k[k]["auc"]["ci95"][1] for k in ks]
        bx.fill_between(xs, lo, hi, color=col, alpha=0.10)
        bx.plot(xs, ys_auc, fmt, color=col, lw=1.8, ms=4.8, label=label)

    bx.axhline(0.50, color="#666", ls=":", lw=0.9)
    bx.annotate(
        "1 clip (10 s):\nweak signal (~0.57)",
        xy=(10, 0.569),
        xytext=(24, 0.528),
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.0},
        fontsize=7.7,
        color=C_BLUE,
    )
    bx.annotate(
        "10 episodes (~2 min):\nclear trend (~0.68–0.70)",
        xy=(100, 0.680),
        xytext=(48, 0.715),
        arrowprops={"arrowstyle": "->", "color": "#333", "lw": 1.0},
        fontsize=7.7,
        fontweight="bold",
        color="#222",
    )
    bx.set_xlim(5, 106)
    bx.set_ylim(0.51, 0.745)
    bx.set_xticks([10, 20, 30, 50, 80, 100])
    bx.set_xlabel("Cumulative observation time (seconds)")
    bx.set_ylabel("ROC-AUC (offline simulation)")
    bx.set_title("B. Effect of observation window (10 s to 100 s)", fontsize=9.6, fontweight="bold", loc="left")
    bx.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)
    bx.grid(alpha=0.20)

    fig.tight_layout()
    return _save(fig, out_dir, "fig5_sensors_latency.pdf")


def generate_all(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> list[Path]:
    """Regenerate all four JSON-backed English figures for paper/submission_paper.tex."""
    data = load_results(results_dir)
    return [
        plot_fig1_chronology_and_ecg(data, out_dir),
        plot_fig3_models_and_checks(data, out_dir),
        plot_fig4_deep_multimodal_and_jepa(data, out_dir),
        plot_fig5_sensors_and_latency(data, out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    paths = generate_all(args.results_dir, args.out_dir)
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
