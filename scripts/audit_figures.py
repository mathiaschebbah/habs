"""Generate bilingual publication figures from results/aurelien_audit.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = json.loads((ROOT / "results" / "aurelien_audit.json").read_text(encoding="utf-8"))
FIG = ROOT / "paper" / "figures"

C_BLUE = "#184f76"
C_RED = "#b03a2e"
C_TEAL = "#0e7a6d"
C_GOLD = "#b7791f"
C_PURPLE = "#6c3483"
C_GRAY = "#5d6d7e"


def _save(fig: plt.Figure, stem: str, fr: bool) -> None:
    suf = "_fr" if fr else "_en"
    fig.savefig(
        FIG / f"{stem}{suf}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(FIG / f"{stem}{suf}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_models_and_sweep(fr: bool) -> None:
    """Figure: Mainstream ML comparison (AUC + Macro-F1) & hyperparameter sensitivity."""
    m284 = AUDIT["main_models_284"]
    san = AUDIT["sanity_controls"]
    sw = AUDIT["hyperparam_sensitivity_284"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.28, 1.0]}
    )

    # Panel A: Mainstream models + negative controls (within-ID AUC & Macro-F1)
    entries = [
        (
            "Ridge V&A (sans ACP)" if fr else "Ridge V&A (no PCA)",
            m284["ridge_va_nested_no_pca"]["metrics"],
            False,
        ),
        (
            "Random Forest (imbriqué)" if fr else "Random Forest (nested)",
            m284["rf_nested"]["metrics"],
            False,
        ),
        (
            "XGBoost (imbriqué)" if fr else "XGBoost (nested)",
            m284["xgb_nested"]["metrics"],
            False,
        ),
        (
            "LogReg L2 (ACP 64)" if fr else "LogReg L2 (PCA 64)",
            m284["logreg_nested_pca64"]["metrics"],
            False,
        ),
        (
            "HistGBDT (imbriqué)" if fr else "HistGBDT (nested)",
            m284["gbdt_nested"]["metrics"],
            False,
        ),
        (
            "MLP équilibré (imbriqué)" if fr else "Balanced MLP (nested)",
            m284["mlp_nested_balanced"]["metrics"],
            False,
        ),
        (
            "MLP ancien (non équilibré)" if fr else "Legacy MLP (unbalanced)",
            m284["mlp_legacy_s07_unbalanced"]["metrics"],
            False,
        ),
        (
            "Contrôle : pré-onset (<0 s)" if fr else "Control: pre-onset (<0 s)",
            san["pre_onset_strict_0s"]["logreg"],
            True,
        ),
        (
            "Contrôle : indice d'essai" if fr else "Control: epoch number",
            san["epoch_number"]["logreg"],
            True,
        ),
        (
            "Contrôle : labels permutés" if fr else "Control: shuffled labels",
            san["shuffled_labels"]["xgb"],
            True,
        ),
    ]

    ys = np.arange(len(entries))[::-1]
    ax.axvline(0.5, color="#777", ls=":", lw=1.0)
    ax.axhline(2.5, color="#bbb", ls="--", lw=0.8)

    for idx, (_label, mt, is_ctrl) in enumerate(entries):
        y = ys[idx]
        auc = mt["within_person_auc"]["mean"]
        alo, ahi = mt["within_person_auc"]["ci95"]
        f1 = mt["macro_f1_calibrated"]["value"]
        flo, fhi = mt["macro_f1_calibrated"]["ci95"]

        col_auc = C_GRAY if is_ctrl else C_BLUE
        col_f1 = "#8e9ba8" if is_ctrl else C_RED

        ax.errorbar(
            auc,
            y + 0.14,
            xerr=[[auc - alo], [ahi - auc]],
            fmt="o",
            ms=4.6,
            capsize=2.5,
            lw=1.3,
            color=col_auc,
            label=("ROC-AUC intra-ID" if fr else "Within-ID ROC-AUC") if idx == 0 else None,
        )
        ax.errorbar(
            f1,
            y - 0.14,
            xerr=[[f1 - flo], [fhi - f1]],
            fmt="s",
            ms=4.0,
            capsize=2.5,
            lw=1.2,
            color=col_f1,
            label=(
                ("Macro-F1 (seuil interne)" if fr else "Macro-F1 (inner threshold)")
                if idx == 0
                else None
            ),
        )

    ax.set_yticks(ys, [e[0] for e in entries], fontsize=8.2)
    ax.set_xlim(0.46, 0.595)
    ax.set_ylim(-0.6, len(entries) - 0.4)
    ax.set_xlabel("Score hors-pli R4 (IC 95 %)" if fr else "Out-of-fold R4 score (95% CI)")
    ax.set_title(
        "A. Modèles mainstream & contrôles (284 variables intra-clip)"
        if fr
        else "A. Mainstream models & controls (284 intra-clip features)",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.9)
    ax.grid(axis="x", alpha=0.22)

    # Panel B: Hyperparameter complexity sweep (strong reg -> weak reg / high flexibility)
    curves = [
        (
            "Ridge V&A (α: 10⁵→1)" if fr else "Ridge V&A (α: 10⁵→1)",
            ["alpha=100000", "alpha=10000", "alpha=1000", "alpha=100", "alpha=10", "alpha=1"],
            sw["ridge_va"],
            C_BLUE,
            "o-",
        ),
        (
            "Random Forest (prof. 3→∞)" if fr else "Random Forest (depth 3→∞)",
            ["depth=3_leaf=40", "depth=6_leaf=20", "depth=10_leaf=10", "depth=None_leaf=5"],
            sw["rf"],
            C_TEAL,
            "s-",
        ),
        (
            "XGBoost (prof. 2→7)" if fr else "XGBoost (depth 2→7)",
            [
                "d=2_lr=0.03_l2=10",
                "d=3_lr=0.03_l2=10",
                "d=3_lr=0.05_l2=50",
                "d=5_lr=0.05_l2=10",
                "d=7_lr=0.05_l2=1",
            ],
            sw["xgb"],
            C_RED,
            "^-",
        ),
        (
            "LogReg L2 (C: 10⁻⁴→10)" if fr else "LogReg L2 (C: 10⁻⁴→10)",
            ["C=0.0001", "C=0.001", "C=0.01", "C=0.1", "C=1.0", "C=10.0"],
            sw["logreg"],
            C_GOLD,
            "D--",
        ),
        (
            "MLP (α: 10→0,1)" if fr else "MLP (α: 10→0.1)",
            ["h=(128, 64)_a=10.0", "h=(64, 32)_a=3.0", "h=(32,)_a=1.0", "h=(64, 32)_a=0.1"],
            sw["mlp"],
            C_PURPLE,
            "v--",
        ),
    ]

    bx.axhline(0.5, color="#777", ls=":", lw=1.0)
    for cname, keys, dct, col, fmt in curves:
        xs = np.linspace(0.0, 1.0, len(keys))
        vals = [dct[k]["within_person_auc"]["mean"] for k in keys]
        bx.plot(xs, vals, fmt, color=col, lw=1.6, ms=4.5, label=cname)

    bx.set_xticks(
        [0.0, 0.5, 1.0],
        ["Forte régul.\n(simple)" if fr else "Strong reg.\n(simple)",
         "Intermédiaire" if fr else "Intermediate",
         "Faible régul.\n(flexible)" if fr else "Weak reg.\n(flexible)"],
        fontsize=8,
    )
    bx.set_ylim(0.495, 0.578)
    bx.set_ylabel("ROC-AUC intra-ID (R4)" if fr else "Within-ID ROC-AUC (R4)")
    bx.set_title(
        "B. Sensibilité aux hyperparamètres (5 familles)"
        if fr
        else "B. Hyperparameter sensitivity (5 families)",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
    )
    bx.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.9)
    bx.grid(alpha=0.22)

    fig.tight_layout()
    _save(fig, "audit_models_sweep", fr)


def plot_importance_and_ablation(fr: bool) -> None:
    """Figure: OOF permutation importance (XGB & RF) and modality ablations."""
    imp_xgb = AUDIT["feature_importances_284"]["xgb"]["by_family_oof_perm"]
    imp_rf = AUDIT["feature_importances_284"]["rf"]["by_family_oof_perm"]
    nat_xgb = AUDIT["feature_importances_284"]["xgb"]["by_family_native"]
    ab = AUDIT["modality_ablations_284"]
    base_ridge = AUDIT["main_models_284"]["ridge_va_nested_no_pca"]["metrics"]["within_person_auc"]["mean"]
    base_xgb = AUDIT["main_models_284"]["xgb_nested"]["metrics"]["within_person_auc"]["mean"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    # Panel A: Family-level OOF permutation AUC drop (XGB & RF)
    fam_order = [
        ("EEG_Bands", "EEG Bandes (90)" if fr else "EEG Bands (90)"),
        ("EDA_SC", "EDA Conductance (9)" if fr else "EDA Skin Cond. (9)"),
        ("EEG_Spatial", "EEG Spatial (105)" if fr else "EEG Spatial (105)"),
        ("EEG_TemporalVar", "EEG Volatilité (30)" if fr else "EEG Temp. Var. (30)"),
        ("ECG_PQRST", "ECG P-QRS-T (35)" if fr else "ECG P-QRS-T (35)"),
        ("Respiration", "Respiration (9)" if fr else "Respiration (9)"),
        ("ECG_HR_RR", "ECG FC/RR (6)" if fr else "ECG HR/RR (6)"),
    ]
    ys = np.arange(len(fam_order))[::-1]
    h = 0.34
    xgb_drops = [imp_xgb[k]["auc_drop_mean"] * 1000 for k, _ in fam_order]
    rf_drops = [imp_rf[k]["auc_drop_mean"] * 1000 for k, _ in fam_order]

    ax.barh(ys + h / 2, xgb_drops, height=h, color=C_RED, alpha=0.88, label="XGBoost (perm. OOF)")
    ax.barh(ys - h / 2, rf_drops, height=h, color=C_TEAL, alpha=0.88, label="Random Forest (perm. OOF)")
    for i, (k, _) in enumerate(fam_order):
        val_max = max(xgb_drops[i], rf_drops[i])
        n_f = nat_xgb[k]["n_features"]
        wt = nat_xgb[k]["rel_weight"] * 100
        ax.text(
            val_max + 0.5,
            ys[i],
            f"{wt:.1f}% gain ({n_f}v)",
            va="center",
            fontsize=7.1,
            color="#333",
        )

    ax.set_yticks(ys, [lbl for _, lbl in fam_order], fontsize=8.3)
    ax.set_xlim(0, 41.5)
    ax.set_xlabel(
        "Baisse d'AUC hors-pli par permutation (×10⁻³)"
        if fr
        else "OOF permutation AUC drop (×10⁻³)"
    )
    ax.set_title(
        "A. Poids exploratoire par famille (XGB & RF)"
        if fr
        else "A. Exploratory family importance (XGB & RF)",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.9)
    ax.grid(axis="x", alpha=0.22)

    # Panel B: Modality ablations (Ridge V&A vs XGBoost)
    ab_rows = [
        ("Complet (284 intra-clip)" if fr else "Full (284 intra-clip)", base_ridge, base_xgb),
        ("Sans ECG P-QRS-T (249)" if fr else "Drop ECG P-QRS-T (249)", ab["drop_ecg_pqrst"]["ridge_va"]["within_person_auc"]["mean"], ab["drop_ecg_pqrst"]["xgb"]["within_person_auc"]["mean"]),
        ("Sans ECG complet (243)" if fr else "Drop all ECG (243)", ab["drop_ecg"]["ridge_va"]["within_person_auc"]["mean"], ab["drop_ecg"]["xgb"]["within_person_auc"]["mean"]),
        ("Sans Respiration (275)" if fr else "Drop Respiration (275)", ab["drop_resp"]["ridge_va"]["within_person_auc"]["mean"], ab["drop_resp"]["xgb"]["within_person_auc"]["mean"]),
        ("Sans EDA (275)" if fr else "Drop EDA (275)", ab["drop_eda"]["ridge_va"]["within_person_auc"]["mean"], ab["drop_eda"]["xgb"]["within_person_auc"]["mean"]),
        ("Sans EEG (corps seul, 59)" if fr else "Drop EEG (body only, 59)", ab["drop_eeg"]["ridge_va"]["within_person_auc"]["mean"], ab["drop_eeg"]["xgb"]["within_person_auc"]["mean"]),
        ("EDA seule (9 variables)" if fr else "EDA only (9 features)", ab["only_eda"]["ridge_va"]["within_person_auc"]["mean"], ab["only_eda"]["xgb"]["within_person_auc"]["mean"]),
        ("EEG seul (225 variables)" if fr else "EEG only (225 features)", ab["only_eeg"]["ridge_va"]["within_person_auc"]["mean"], ab["only_eeg"]["xgb"]["within_person_auc"]["mean"]),
        ("Respiration seule (9)" if fr else "Respiration only (9)", ab["only_resp"]["ridge_va"]["within_person_auc"]["mean"], ab["only_resp"]["xgb"]["within_person_auc"]["mean"]),
        ("ECG seul (41)" if fr else "ECG only (41)", ab["only_ecg"]["ridge_va"]["within_person_auc"]["mean"], ab["only_ecg"]["xgb"]["within_person_auc"]["mean"]),
    ]

    yb = np.arange(len(ab_rows))[::-1]
    bx.axvline(0.5, color="#777", ls=":", lw=0.9)
    bx.axvline(base_ridge, color=C_BLUE, ls="--", lw=0.8, alpha=0.45)
    bx.axhline(3.5, color="#bbb", ls="--", lw=0.8)

    for i, (_, vr, vx) in enumerate(ab_rows):
        bx.plot(vr, yb[i] + 0.13, "o", color=C_BLUE, ms=5.0, label="Ridge V&A" if i == 0 else None)
        bx.plot(vx, yb[i] - 0.13, "^", color=C_RED, ms=5.0, label="XGBoost" if i == 0 else None)
        bx.plot([vx, vr], [yb[i], yb[i]], color="#ccc", lw=0.7, zorder=0)

    bx.set_yticks(yb, [r[0] for r in ab_rows], fontsize=8.0)
    bx.set_xlim(0.495, 0.580)
    bx.set_xlabel("ROC-AUC intra-ID (R4)" if fr else "Within-ID ROC-AUC (R4)")
    bx.set_title(
        "B. Suppression de variables et modalités isolées"
        if fr
        else "B. Feature removal and single modalities",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
    )
    bx.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.9)
    bx.grid(axis="x", alpha=0.22)

    fig.tight_layout()
    _save(fig, "audit_importance_ablation", fr)


def main() -> None:
    for fr in (True, False):
        plot_models_and_sweep(fr)
        plot_importance_and_ablation(fr)
    print("Generated audit figures in paper/figures/.")


if __name__ == "__main__":
    main()
