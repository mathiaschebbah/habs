"""Generate clear, low-jargon bilingual figures for the revised paper.

Produces three two-panel figures (FR and EN) from verified aggregate JSON files:
1. fig1_chronology_ecg_{fr,en}.pdf : 10-second multi-organ response timeline +
   all 12 ECG features classified into real vagal effect, null, or rate artifact.
2. fig3_models_checks_{fr,en}.pdf  : mainstream ML comparison (AUC & Macro-F1)
   against non-classifying controls + hyperparameter complexity sweep.
3. fig4_sensors_latency_{fr,en}.pdf: sensor importance (XGBoost/RF + ablations)
   + offline temporal aggregation curve from 10 s to 100 s.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"

AUDIT = json.loads((ROOT / "results" / "aurelien_audit.json").read_text(encoding="utf-8"))
PHYS = json.loads((ROOT / "results" / "physiology.json").read_text(encoding="utf-8"))
CURVES = json.loads((ROOT / "results" / "study11" / "finite_curves.json").read_text(encoding="utf-8"))
CLIN = json.loads((ROOT / "results" / "generalization_clinical.json").read_text(encoding="utf-8"))
S12_HC = json.loads((ROOT / "results" / "study12_hillclimb.json").read_text(encoding="utf-8"))
S12_FT = json.loads((ROOT / "results" / "study12_gpu_ft_dapt.json").read_text(encoding="utf-8"))
S12_JEPA = json.loads((ROOT / "results" / "study12_jepa_coupling.json").read_text(encoding="utf-8"))

C_BLUE = "#1b4f72"
C_RED = "#b03a2e"
C_TEAL = "#117a65"
C_AMBER = "#b9770e"
C_PURPLE = "#6c3483"
C_GRAY = "#7f8c8d"
C_LIGHT = "#d5dbdb"


def _save(fig: plt.Figure, stem: str, fr: bool) -> None:
    suf = "_fr" if fr else "_en"
    fig.savefig(
        FIG / f"{stem}{suf}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(ROOT / "out" / f"{stem}{suf}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_fig1_chronology_and_ecg(fr: bool) -> None:
    """Figure 1: Multi-organ chronology over 10 s + all 12 ECG features."""
    sig = CURVES["audited_decoding"]["signals"]
    ecg_eff = PHYS["ecg_morphology"]["ecg_effects"]
    ecg_rr = PHYS["ecg_morphology"]["ecg_rr_controlled_and_coupling"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # Panel A: Clean 10-second chronology of the 4 organs
    x = np.arange(-2.5, 12.0, 1.0)
    ax.axvspan(0, 10, color="#eef4f7", zorder=0)
    ax.axhline(0, color="#666", ls=":", lw=0.9)
    ax.axvline(0, color="#444", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(10, color="#444", ls="--", lw=0.8, alpha=0.6)

    series = [
        ("eeg_central_delta", "Cerveau (EEG delta)" if fr else "Brain (EEG delta)", C_BLUE, "o-"),
        ("hr", "Cœur (rythme)" if fr else "Heart (rate)", C_RED, "s-"),
        ("resp_amp", "Respiration (amplitude)" if fr else "Breathing (amplitude)", C_AMBER, "^-"),
        ("sc", "Sueur (conductance EDA)" if fr else "Sweating (EDA)", C_TEAL, "D-"),
    ]
    for key, label, col, fmt in series:
        d = sig[key]
        ax.fill_between(x, d["low"], d["high"], color=col, alpha=0.10)
        ax.plot(x, d["d"], fmt, color=col, lw=1.7, ms=3.4, label=label)

    # Pedagogical callouts directly on the timeline
    ax.text(
        0.35,
        0.225,
        "0–1 s : alerte\ncérébrale" if fr else "0–1 s: cortical\nalert",
        fontsize=7.6,
        color=C_BLUE,
        fontweight="bold",
        va="top",
    )
    ax.text(
        1.5,
        -0.135,
        "1–3 s : cœur et\nsouffle freinent" if fr else "1–3 s: heart &\nbreath slow",
        fontsize=7.6,
        color=C_RED,
        fontweight="bold",
        va="top",
    )
    ax.text(
        5.5,
        0.225,
        "4–10 s : montée\ntardive de sueur" if fr else "4–10 s: delayed\nsweating rise",
        fontsize=7.6,
        color=C_TEAL,
        fontweight="bold",
        va="top",
    )

    ax.set_xlim(-3, 12)
    ax.set_ylim(-0.185, 0.255)
    ax.set_xlabel("Temps depuis le début de la vidéo (s)" if fr else "Time from video onset (s)")
    ax.set_ylabel("Écart stress vs calme (taille d'effet d)" if fr else "Stress vs calm shift (effect size d)")
    ax.set_title(
        "A. Chronologie des quatre organes sur 10 secondes"
        if fr
        else "A. Chronology of the four organs over 10 seconds",
        fontsize=9.6,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, fontsize=8.0, frameon=False)
    ax.grid(alpha=0.18)

    # Panel B: All 12 ECG features (Positive vs Artifact vs Negative)
    ecg_rows = [
        # (key, label_fr, label_en, kind)
        ("rr", "Intervalle RR (frein vagal)", "RR interval (vagal brake)", "pos"),
        ("hr", "Fréquence cardiaque (FC)", "Heart rate (HR)", "pos"),
        ("qtc_baz", "QTc Bazett (artefact FC)", "Bazett QTc (rate artifact)", "art"),
        ("qtc_frid", "QTc Fridericia (artefact FC)", "Fridericia QTc (rate artifact)", "art"),
        ("rt_pk", "Intervalle R–T (artefact FC)", "R–T interval (rate artifact)", "art"),
        ("qt", "Intervalle QT brut", "Raw QT interval", "art"),
        ("t_amp", "Amplitude onde T", "T-wave amplitude", "neg"),
        ("pr_on", "Intervalle PR clinique", "Clinical PR interval", "neg"),
        ("qrs", "Durée QRS", "QRS duration", "neg"),
        ("rmssd", "HRV (RMSSD sur 10 s)", "HRV (10 s RMSSD)", "neg"),
        ("pr_pk", "Pic P–R", "P–R peak", "neg"),
        ("pr_seg", "Segment PR (nœud AV)", "PR segment (AV node)", "neg"),
    ]
    yb = np.arange(len(ecg_rows))[::-1]
    bx.axvline(0, color="#555", ls=":", lw=0.9)

    shown_leg: set[str] = set()
    for i, (k, _lfr, _len, kind) in enumerate(ecg_rows):
        val, lo, hi, _ = ecg_eff[k]["vid_change"]["stress"]
        y = yb[i]
        if kind == "pos":
            col = C_BLUE
            lbl = ("Effet réel (frein vagal)" if fr else "Real effect (vagal brake)") if "pos" not in shown_leg else None
            shown_leg.add("pos")
            bx.barh(y, val, height=0.58, color=col, alpha=0.88, label=lbl)
            bx.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor="#111", capsize=2, lw=1.0)
        elif kind == "art":
            adj_val = ecg_rr[k]["rr_controlled"][0]
            lbl_raw = ("Brut (lié au rythme)" if fr else "Raw (rate-driven)") if "art" not in shown_leg else None
            lbl_adj = ("Après contrôle du rythme" if fr else "After heart-rate control") if "art" not in shown_leg else None
            shown_leg.add("art")
            bx.barh(y, val, height=0.58, color=C_AMBER, alpha=0.45, edgecolor=C_AMBER, hatch="///", label=lbl_raw)
            bx.plot(adj_val, y, "o", color="#111", ms=4.5, zorder=5, label=lbl_adj)
        else:
            lbl = ("Effet nul sur 10 s" if fr else "Null effect over 10 s") if "neg" not in shown_leg else None
            shown_leg.add("neg")
            bx.barh(y, val, height=0.58, color=C_GRAY, alpha=0.55, label=lbl)
            bx.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor="#555", capsize=2, lw=0.9)

    bx.set_yticks(yb, [r[1] if fr else r[2] for r in ecg_rows], fontsize=8.0)
    bx.set_xlim(-0.18, 0.19)
    bx.set_xlabel("Effet du stress sur l'ECG (d)" if fr else "Stress effect on ECG (d)")
    bx.set_title(
        "B. Bilan des 12 marqueurs ECG testés"
        if fr
        else "B. Verdict on all 12 tested ECG markers",
        fontsize=9.6,
        fontweight="bold",
        loc="left",
    )
    bx.legend(loc="lower center", bbox_to_anchor=(0.45, -0.36), ncol=2, fontsize=7.4, frameon=False)
    bx.grid(axis="x", alpha=0.18)

    fig.tight_layout()
    _save(fig, "fig1_chronology_ecg", fr)


def plot_fig3_models_and_checks(fr: bool) -> None:
    """Figure 3: Clean mainstream model comparison + complexity sanity-check."""
    m284 = AUDIT["main_models_284"]
    san = AUDIT["sanity_controls"]
    sw = AUDIT["hyperparam_sensitivity_284"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    entries = [
        ("Régression Ridge (V & A)" if fr else "Ridge regression (V & A)", m284["ridge_va_nested_no_pca"]["metrics"], False),
        ("Forêt aléatoire (RF)" if fr else "Random Forest (RF)", m284["rf_nested"]["metrics"], False),
        ("XGBoost" if fr else "XGBoost", m284["xgb_nested"]["metrics"], False),
        ("Régression logistique" if fr else "Logistic regression", m284["logreg_nested_pca64"]["metrics"], False),
        ("Gradient Boosting (GBDT)" if fr else "Gradient Boosting (GBDT)", m284["gbdt_nested"]["metrics"], False),
        ("Réseau de neurones (MLP)" if fr else "Neural network (MLP)", m284["mlp_nested_balanced"]["metrics"], False),
        ("Avant la vidéo (< 0 s)" if fr else "Before the clip (< 0 s)", san["pre_onset_strict_0s"]["logreg"], True),
        ("Numéro de l'essai seul" if fr else "Trial order only", san["epoch_number"]["logreg"], True),
        ("Étiquettes mélangées" if fr else "Shuffled labels", san["shuffled_labels"]["xgb"], True),
    ]

    ys = np.arange(len(entries))[::-1]
    ax.axvspan(0.47, 0.505, color="#f2f3f4", zorder=0)
    ax.axvline(0.50, color="#666", ls=":", lw=1.0)
    ax.axhline(2.5, color="#bbb", ls="--", lw=0.9)
    ax.text(
        0.472,
        8.35,
        "Hasard\n(0,50)" if fr else "Chance\n(0.50)",
        fontsize=7.3,
        color="#666",
        va="top",
    )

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
            label=("AUC-ROC (classement)" if fr else "ROC-AUC (ranking)") if i == 0 else None,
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
            label=("Macro-F1 (décision)" if fr else "Macro-F1 (decision)") if i == 0 else None,
        )
        if not is_ctrl:
            ax.text(ahi + 0.0025, y + 0.14, f"{auc:.2f}".replace(".", "," if fr else "."), va="center", fontsize=7.4, color=C_BLUE)

    ax.set_yticks(ys, [e[0] for e in entries], fontsize=8.4)
    ax.set_xlim(0.47, 0.598)
    ax.set_ylim(-0.6, len(entries) - 0.35)
    ax.set_xlabel("Performance sur nouvelles personnes et nouvelles vidéos" if fr else "Score on unseen people and unseen videos")
    ax.set_title(
        "A. Comparaison des modèles et contrôles négatifs"
        if fr
        else "A. Model comparison and negative controls",
        fontsize=9.6,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower right", fontsize=7.9, frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.20)

    # Panel B: Complexity / hyperparameter sweep
    curves = [
        ("Ridge", ["alpha=100000", "alpha=10000", "alpha=1000", "alpha=100", "alpha=10", "alpha=1"], sw["ridge_va"], C_BLUE, "o-"),
        ("Forêt aléatoire" if fr else "Random Forest", ["depth=3_leaf=40", "depth=6_leaf=20", "depth=10_leaf=10", "depth=None_leaf=5"], sw["rf"], C_TEAL, "s-"),
        ("XGBoost", ["d=2_lr=0.03_l2=10", "d=3_lr=0.03_l2=10", "d=3_lr=0.05_l2=50", "d=5_lr=0.05_l2=10", "d=7_lr=0.05_l2=1"], sw["xgb"], C_RED, "^-"),
        ("Logistique" if fr else "Logistic", ["C=0.0001", "C=0.001", "C=0.01", "C=0.1", "C=1.0", "C=10.0"], sw["logreg"], C_AMBER, "D--"),
        ("MLP", ["h=(128, 64)_a=10.0", "h=(64, 32)_a=3.0", "h=(32,)_a=1.0", "h=(64, 32)_a=0.1"], sw["mlp"], C_PURPLE, "v--"),
    ]
    bx.axhline(0.50, color="#666", ls=":", lw=1.0)
    for cname, keys, dct, col, fmt in curves:
        xs = np.linspace(0.0, 1.0, len(keys))
        vals = [dct[k]["within_person_auc"]["mean"] for k in keys]
        bx.plot(xs, vals, fmt, color=col, lw=1.7, ms=4.5, label=cname)

    bx.annotate(
        "Plus de complexité =\nmoins bonne généralisation" if fr else "More complexity =\nworse generalization",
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
        [
            "Modèle simple\n(très contraint)" if fr else "Simple model\n(tightly regularized)",
            "Réglage moyen" if fr else "Moderate",
            "Modèle complexe\n(peu contraint)" if fr else "Complex model\n(weakly regularized)",
        ],
        fontsize=8.0,
    )
    bx.set_ylim(0.495, 0.576)
    bx.set_ylabel("AUC-ROC (nouvelles personnes et vidéos)" if fr else "ROC-AUC (unseen people & videos)")
    bx.set_title(
        "B. Effet des réglages (hyperparamètres)"
        if fr
        else "B. Effect of model complexity (hyperparameters)",
        fontsize=9.6,
        fontweight="bold",
        loc="left",
    )
    bx.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, ncol=2)
    bx.grid(alpha=0.20)

    fig.tight_layout()
    _save(fig, "fig3_models_checks", fr)


def plot_fig4_sensors_and_latency(fr: bool) -> None:
    """Figure 4: Which sensors matter + detection gain from 10 s to 100 s."""
    imp_xgb = AUDIT["feature_importances_284"]["xgb"]["by_family_oof_perm"]
    imp_rf = AUDIT["feature_importances_284"]["rf"]["by_family_oof_perm"]
    m10e = CLIN["module10e_clinical_monitoring"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.0, 3.85), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )

    # Panel A: Clean human-readable sensor importance (XGB & RF average + range)
    fams = [
        ("EEG_Bands", "Ondes cérébrales EEG\n(delta frontal & central)" if fr else "EEG brain waves\n(early frontal/central delta)"),
        ("EDA_SC", "Sueur (EDA)\n(seulement 9 variables)" if fr else "Sweating (EDA)\n(only 9 features)"),
        ("EEG_Spatial", "Répartition spatiale EEG" if fr else "EEG spatial pattern"),
        ("EEG_TemporalVar", "Variations rapides EEG" if fr else "EEG rapid fluctuations"),
        ("ECG_PQRST", "Morphologie ECG (P-QRS-T)" if fr else "ECG waveform (P-QRS-T)"),
        ("Respiration", "Respiration" if fr else "Breathing"),
        ("ECG_HR_RR", "Rythme cardiaque (FC/RR)" if fr else "Heart rate (HR/RR)"),
    ]
    ys = np.arange(len(fams))[::-1]
    h = 0.34
    v_xgb = [imp_xgb[k]["auc_drop_mean"] * 100 for k, _ in fams]
    v_rf = [imp_rf[k]["auc_drop_mean"] * 100 for k, _ in fams]

    ax.barh(ys + h / 2, v_xgb, height=h, color=C_RED, alpha=0.86, label="XGBoost")
    ax.barh(ys - h / 2, v_rf, height=h, color=C_TEAL, alpha=0.86, label="Forêt aléatoire" if fr else "Random Forest")
    ax.set_yticks(ys, [lbl for _, lbl in fams], fontsize=8.1)
    ax.set_xlim(0, 3.2)
    ax.set_xlabel(
        "Perte d'AUC si on brouille ce capteur (points d'AUC)"
        if fr
        else "AUC drop when scrambling this sensor (AUC points)"
    )
    ax.set_title(
        "A. Ce qui pèse vraiment dans la détection"
        if fr
        else "A. Which sensors actually drive detection",
        fontsize=9.6,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.20)

    # Panel B: Detection latency — aggregating from 10 s (1 clip) to 100 s (10 clips)
    curves = [
        ("stress_strict37_vs_relaxed64", "Stress fort vs relaxation" if fr else "Strong stress vs relaxed", C_RED, "o-"),
        ("acute_threat_vs_calm_neutral", "Menace aiguë vs calme" if fr else "Acute threat vs calm", C_AMBER, "s-"),
        ("stress_standard_vs_nonstress", "Stress standard vs reste" if fr else "Standard stress vs rest", C_BLUE, "^-"),
    ]
    for key, label, col, fmt in curves:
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
        "1 clip (10 s) :\nsignal faible (~0,57)" if fr else "1 clip (10 s):\nweak signal (~0.57)",
        xy=(10, 0.569),
        xytext=(24, 0.528),
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.0},
        fontsize=7.7,
        color=C_BLUE,
    )
    bx.annotate(
        "10 épisodes cumulés (~2 min) :\ntendance lisible (~0,68–0,70)"
        if fr
        else "10 episodes (~2 min):\nclear trend (~0.68–0.70)",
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
    bx.set_xlabel("Durée cumulée d'observation (secondes)" if fr else "Cumulative observation time (seconds)")
    bx.set_ylabel("AUC-ROC (simulation hors ligne)" if fr else "ROC-AUC (offline simulation)")
    bx.set_title(
        "B. Effet de la durée d'observation (10 s → 100 s)"
        if fr
        else "B. Effect of observation window (10 s to 100 s)",
        fontsize=9.6,
        fontweight="bold",
        loc="left",
    )
    bx.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)
    bx.grid(alpha=0.20)

    fig.tight_layout()
    _save(fig, "fig4_sensors_latency", fr)


def plot_fig5_deep_multimodal_and_jepa(fr: bool) -> None:
    """Figure 5: Deep multimodal fusion / FT progression + JEPA emotion coupling replication."""
    fin = S12_HC["master_final_stack"]
    gpu2 = S12_HC["gpu_v2"]
    reve = S12_FT["reve_suite"]["models"]
    eegpt = S12_FT["eegpt_suite"]["models"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    # Panel A: Strictly [-3, 10) s Cold-Start R4 progression (dev, 208 IDs)
    def _wp_ci(node: dict) -> tuple[float, float, float]:
        wp = node["within_person_auc"]
        return float(wp["mean"]), float(wp["ci95"][0]), float(wp["ci95"][1])

    def _s_ci(node: dict) -> tuple[float, float, float]:
        st = node["stress"]
        return float(st["auc"]), float(st["ci95"][0]), float(st["ci95"][1])

    rows = [
        (
            "Stack final 6 familles (z égaux)" if fr else "Final 6-family stack (equal z)",
            *_wp_ci(fin["meta_ensembles_dev"]["master_top_specialists_equal_z"]),
            C_BLUE,
            "ens",
        ),
        (
            "Ensemble 100 % GPU signaux bruts" if fr else "100% raw-signal GPU ensemble",
            *_s_ci(gpu2["gpu_ensembles"]["gpu_v2_all_multimodal_ensemble"]),
            C_BLUE,
            "ens",
        ),
        (
            "4 modèles fondation EEG gelés (FM)" if fr else "4 frozen EEG foundation models",
            *_wp_ci(fin["base_models_dev"]["fam_fm_pretrained"]),
            C_TEAL,
            "eeg",
        ),
        (
            "EEGNet multi-échelle (2,9k params)" if fr else "Multi-scale EEGNet (2.9k params)",
            *_wp_ci(fin["base_models_dev"]["eegnet_multiscale_10s_v2_direct"]),
            C_TEAL,
            "eeg",
        ),
        (
            "REVE gelé sphère L2 (RBF)" if fr else "Frozen REVE L2-sphere (RBF)",
            *_wp_ci(S12_HC["cpu_r2_clean10s"]["base_models"]["reve_cs10_rbf"]),
            C_TEAL,
            "eeg",
        ),
        (
            "Baseline Ridge (284 var. tabulaires)" if fr else "Ridge baseline (284 tabular feat.)",
            *_wp_ci(fin["base_models_dev"]["ridge_va_284"]),
            C_GRAY,
            "base",
        ),
        (
            "Multimodal brut compact (24k params)" if fr else "Compact raw multimodal (24k params)",
            *_wp_ci(fin["base_models_dev"]["compact_mm_fbcsp_periph_v2_blend"]),
            C_AMBER,
            "mm",
        ),
        (
            "EEGPT FT top-50 % EEG (12,8M)" if fr else "EEGPT FT top-50% EEG (12.8M)",
            *_s_ci(eegpt["eegpt_ft_top50_eeg"]["stress_direct"]),
            C_RED,
            "ft",
        ),
        (
            "REVE-CrossModal-JEPA + FT MM" if fr else "REVE-CrossModal-JEPA + MM FT",
            *_s_ci(reve["reve_crossmodal_jepa"]["finetuned_multimodal"]["stress_direct"]),
            C_RED,
            "ft",
        ),
        (
            "REVE FT top-4 + encodeurs bruts (13,3M)" if fr else "REVE FT top-4 + raw encoders (13.3M)",
            *_s_ci(reve["reve_ft_top4_mm_encoders"]["stress_direct"]),
            C_RED,
            "ft",
        ),
    ]

    ys = np.arange(len(rows))[::-1]
    base_auc = fin["base_models_dev"]["ridge_va_284"]["within_person_auc"]["mean"]
    ax.axvline(0.50, color="#888", ls=":", lw=0.9)
    ax.axvline(base_auc, color=C_GRAY, ls="--", lw=1.0, alpha=0.8)

    seen_leg: set[str] = set()
    leg_names = {
        "ens": "Fusion multimodale tardive / GPU" if fr else "Late multimodal / GPU ensemble",
        "eeg": "Représentations EEG gelées ou compactes" if fr else "Frozen FM or compact EEG CNN",
        "base": "Baseline tabulaire 284 var." if fr else "284-feature tabular baseline",
        "mm": "Multimodal brut compact (24k)" if fr else "Compact raw multimodal (24k)",
        "ft": "Fine-tuning lourd (13M) / gros encodeurs" if fr else "Heavy FT (13M) / large encoders",
    }
    for i, (_lbl, val, lo, hi, col, grp) in enumerate(rows):
        y = ys[i]
        lbl_leg = leg_names[grp] if grp not in seen_leg else None
        seen_leg.add(grp)
        ax.errorbar(
            val,
            y,
            xerr=[[val - lo], [hi - val]],
            fmt="o",
            ms=5.3,
            capsize=2.6,
            lw=1.5,
            color=col,
            label=lbl_leg,
        )
        txt = f"{val:.3f}".replace(".", "," if fr else ".")
        ax.text(hi + 0.002, y, txt, va="center", fontsize=7.3, color=col, fontweight="bold" if i == 0 else "normal")

    ax.set_yticks(ys, [r[0] for r in rows], fontsize=7.9)
    ax.set_xlim(0.495, 0.635)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("AUC-ROC intra-sujet sur dev (strict [-3, 10) s)" if fr else "Within-person ROC-AUC on dev (strict [-3, 10) s)")
    ax.set_title(
        "A. Deep multimodal, fine-tuning et hill-climbing"
        if fr
        else "A. Multimodal deep learning, fine-tuning, and hill-climbing",
        fontsize=9.4,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=7.1, frameon=False)
    ax.grid(axis="x", alpha=0.20)

    # Panel B: JEPA Emotion-Specific Cross-Modal Coupling (EEG -> EDA vs Neutral)
    emos = [
        ("fear_minus_neutral", "Peur" if fr else "Fear"),
        ("disgust_minus_neutral", "Dégoût" if fr else "Disgust"),
        ("anger_minus_neutral", "Colère" if fr else "Anger"),
        ("joy_minus_neutral", "Joie" if fr else "Joy"),
        ("sadness_minus_neutral", "Tristesse" if fr else "Sadness"),
        ("relaxation_minus_neutral", "Relaxation" if fr else "Relaxation"),
    ]
    yb = np.arange(len(emos))[::-1]
    bx.axvline(0.0, color="#555", ls=":", lw=1.0)

    pj_dev = S12_JEPA["architectures"]["physio_jepa_allpairs"]["dev_oof_3x3"]["within_person_emotion_contrasts"]
    pj_rep = S12_JEPA["architectures"]["physio_jepa_allpairs"]["unseen_people_replication"]["within_person_emotion_contrasts"]
    rv_dev = S12_JEPA["architectures"]["reve_multimodal_jepa_allpairs"]["dev_oof_3x3"]["within_person_emotion_contrasts"]
    rv_rep = S12_JEPA["architectures"]["reve_multimodal_jepa_allpairs"]["unseen_people_replication"]["within_person_emotion_contrasts"]

    series_specs = [
        (pj_dev, +0.21, C_BLUE, "o", "PhysioJEPA (dev, 147 sujets)" if fr else "PhysioJEPA (dev, 147 IDs)"),
        (pj_rep, +0.07, C_TEAL, "s", "PhysioJEPA (62 sujets inédits)" if fr else "PhysioJEPA (62 unseen IDs)"),
        (rv_dev, -0.07, C_PURPLE, "^", "REVE-MM-JEPA (dev)" if fr else "REVE-MM-JEPA (dev)"),
        (rv_rep, -0.21, C_RED, "D", "REVE-MM-JEPA (62 inédits)" if fr else "REVE-MM-JEPA (62 unseen)"),
    ]
    for src, off, col, mk, lbl in series_specs:
        for i, (ck, _) in enumerate(emos):
            ed = src[ck]["eeg->eda"]["excess_diff"]
            m, lo, hi = float(ed["mean"]), float(ed["ci95"][0]), float(ed["ci95"][1])
            bx.errorbar(
                m,
                yb[i] + off,
                xerr=[[m - lo], [hi - m]],
                fmt=mk,
                ms=4.3,
                capsize=2.0,
                lw=1.2,
                color=col,
                label=lbl if i == 0 else None,
            )

    bx.axhspan(yb[0] - 0.42, yb[0] + 0.42, color="#ebf5fb", zorder=0)
    bx.set_yticks(yb, [e[1] for e in emos], fontsize=8.3)
    bx.set_xlim(-0.068, 0.115)
    bx.set_xticks([-0.05, 0.00, 0.05, 0.10])
    bx.set_xticklabels(["-0,05", "0,00", "+0,05", "+0,10"] if fr else ["-0.05", "0.00", "+0.05", "+0.10"], fontsize=8.3)
    bx.set_xlabel(
        "Excès de couplage JEPA EEG vers EDA (vs neutre)"
        if fr
        else "Excess JEPA coupling EEG to EDA (vs neutral)"
    )
    bx.set_title(
        "B. Couplage JEPA par émotion (dev vs 62 inédits)"
        if fr
        else "B. Emotion-specific JEPA coupling (dev vs 62 unseen)",
        fontsize=9.4,
        fontweight="bold",
        loc="left",
    )
    bx.legend(loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2, fontsize=7.1, frameon=False)
    bx.grid(axis="x", alpha=0.20)

    fig.tight_layout()
    _save(fig, "fig5_deep_multimodal_jepa", fr)


def main() -> None:
    (ROOT / "out").mkdir(exist_ok=True)
    for fr in (True, False):
        plot_fig1_chronology_and_ecg(fr)
        plot_fig3_models_and_checks(fr)
        plot_fig4_sensors_and_latency(fr)
        plot_fig5_deep_multimodal_and_jepa(fr)
    print("Generated clear pedagogical figures in paper/figures/.")


if __name__ == "__main__":
    main()
