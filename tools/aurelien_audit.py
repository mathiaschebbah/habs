"""Comprehensive ML audit, Macro-F1 benchmark, feature importances, and emotion t-SNE.

Addresses team review requirements on the canonical audited HABS development split
(``habs-ssl-2026-11-24-b``, 12,693 trials, 228 IDs, 66 themes) under strict
double-unseen Cold-Start R4 (3x3 ID x theme CV, blocked inner CV):
1. Mainstream ML comparison (LogReg, Ridge V&A, Random Forest, HistGBDT, XGBoost,
   MLP) with both within-person ROC-AUC and Macro-F1 (leak-free inner-fold threshold),
   plus side-by-side audit against legacy hardcoded Study-07 heuristics.
2. Hyperparameter sensitivity sweeps across all 5 model families.
3. Feature-group / modality ablations (linear Ridge vs nonlinear XGBoost).
4. Non-classifying sanity-check controls (epoch number, pre-onset signals, shuffled labels).
5. Exploratory feature importances (XGBoost gain & OOF permutation, RF MDI & OOF
   permutation, Ridge standardized weights) by modality family and individual feature.
6. Emotion t-SNE visualization (cohorts 2-5, person-centred intra-clip physiology)
   rendered directly to publication PDF/PNG figures so no row-level private data leaves CI.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from habs_stress.protocol import inner_blocked_folds, svd_ridge_fit_predict
from habs_stress.pub_revision import (
    BANDS,
    DRAWS,
    MIN_EACH,
    REGIONS,
    STUDY09_BASE_SALT,
    _preprocess_fit_transform,
    build_s07_feature_df,
    build_session_order_and_prev_trial,
    load_cached_tables,
    split_post_columns,
    stress_label,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MAJOR_EMOTIONS = (
    "fear",
    "disgust",
    "anger",
    "sadness",
    "joy",
    "relaxation",
    "neutral",
)

EMOTION_LABELS_FR = {
    "fear": "Peur",
    "disgust": "Dégoût",
    "anger": "Colère",
    "sadness": "Tristesse",
    "joy": "Joie",
    "relaxation": "Relaxation",
    "neutral": "Neutre",
}

EMOTION_LABELS_EN = {
    "fear": "Fear",
    "disgust": "Disgust",
    "anger": "Anger",
    "sadness": "Sadness",
    "joy": "Joy",
    "relaxation": "Relaxation",
    "neutral": "Neutral",
}

EMOTION_COLORS = {
    "fear": "#C0392B",
    "disgust": "#8E44AD",
    "anger": "#E67E22",
    "sadness": "#2980B9",
    "joy": "#F1C40F",
    "relaxation": "#27AE60",
    "neutral": "#7F8C8D",
}


# ---------------------------------------------------------------------------
# Metrics & leak-free threshold calibration
# ---------------------------------------------------------------------------


def _within_person_aucs(
    people: np.ndarray, y: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pids = np.unique(people)
    vals: list[float] = []
    kept: list[str] = []
    for pid in pids:
        m = (people == pid) & np.isfinite(scores)
        if m.sum() == 0:
            continue
        yi = y[m]
        if yi.sum() >= MIN_EACH and (1 - yi).sum() >= MIN_EACH:
            vals.append(float(roc_auc_score(yi, scores[m])))
            kept.append(str(pid))
    return np.asarray(vals, dtype=float), np.asarray(kept, dtype=str)


def _boot_ci_1d(vals: np.ndarray, draws: int = DRAWS, seed: int = 0) -> dict[str, Any]:
    if len(vals) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(draws, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(vals.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(len(vals)),
    }


def _boot_person_cluster_metric(
    people: np.ndarray,
    y: np.ndarray,
    arr: np.ndarray,
    metric_fn: Any,
    draws: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    valid = np.isfinite(arr)
    p_v, y_v, a_v = people[valid], y[valid], arr[valid]
    if len(y_v) == 0 or len(np.unique(y_v)) < 2:
        return {"value": None, "ci95": [None, None]}
    point = float(metric_fn(y_v, a_v))
    uniq, inv = np.unique(p_v, return_inverse=True)
    buckets_y = [y_v[inv == i] for i in range(len(uniq))]
    buckets_a = [a_v[inv == i] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        yb = np.concatenate([buckets_y[i] for i in pick])
        ab = np.concatenate([buckets_a[i] for i in pick])
        if len(np.unique(yb)) < 2:
            continue
        samples.append(float(metric_fn(yb, ab)))
    if not samples:
        return {"value": round(point, 4), "ci95": [None, None]}
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"value": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _best_macro_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    valid = np.isfinite(scores)
    yv, sv = y_true[valid], scores[valid]
    if len(yv) == 0 or len(np.unique(yv)) < 2:
        return 0.0
    qs = np.unique(np.quantile(sv, np.linspace(0.05, 0.95, 73)))
    best_thr = float(qs[len(qs) // 2])
    best_f1 = -1.0
    for thr in qs:
        f1 = float(f1_score(yv, (sv >= thr).astype(int), average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def evaluate_oof(
    people: np.ndarray,
    y: np.ndarray,
    scores: np.ndarray,
    preds_cal: np.ndarray,
    preds_default: np.ndarray,
    *,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Compute ROC-AUC (within-ID & pooled) and Macro-F1 (calibrated & default)."""
    valid = np.isfinite(scores)
    wp_aucs, _ = _within_person_aucs(people, y, scores)
    wp_f1s = []
    for pid in np.unique(people):
        m = (people == pid) & valid
        if m.sum() == 0:
            continue
        yi = y[m]
        if yi.sum() >= MIN_EACH and (1 - yi).sum() >= MIN_EACH:
            wp_f1s.append(
                float(f1_score(yi, preds_cal[m], average="macro", zero_division=0))
            )

    pooled_auc = _boot_person_cluster_metric(
        people, y, scores, roc_auc_score, draws=min(draws, 1000), seed=1
    )
    macro_f1_cal = _boot_person_cluster_metric(
        people,
        y,
        preds_cal.astype(float),
        lambda yt, yp: f1_score(yt, yp.astype(int), average="macro", zero_division=0),
        draws=min(draws, 1000),
        seed=2,
    )
    macro_f1_def = _boot_person_cluster_metric(
        people,
        y,
        preds_default.astype(float),
        lambda yt, yp: f1_score(yt, yp.astype(int), average="macro", zero_division=0),
        draws=min(draws, 1000),
        seed=3,
    )

    yv, pc = y[valid], preds_cal[valid].astype(int)
    pos_f1 = float(f1_score(yv, pc, pos_label=1, zero_division=0))
    pos_prec = float(precision_score(yv, pc, pos_label=1, zero_division=0))
    pos_rec = float(recall_score(yv, pc, pos_label=1, zero_division=0))
    bal_acc = float(balanced_accuracy_score(yv, pc))

    return {
        "within_person_auc": _boot_ci_1d(wp_aucs, draws=draws, seed=0),
        "pooled_auc": pooled_auc,
        "macro_f1_calibrated": macro_f1_cal,
        "macro_f1_default": macro_f1_def,
        "within_person_macro_f1": _boot_ci_1d(
            np.asarray(wp_f1s, dtype=float), draws=draws, seed=4
        ),
        "balanced_accuracy": round(bal_acc, 4),
        "pos_f1": round(pos_f1, 4),
        "pos_precision": round(pos_prec, 4),
        "pos_recall": round(pos_rec, 4),
        "pred_pos_rate_cal": round(float(pc.mean()), 4),
    }


# ---------------------------------------------------------------------------
# Feature family classification
# ---------------------------------------------------------------------------


def feature_family(col: str) -> str:
    if col.startswith("ecg_hr_") or col.startswith("ecg_rr_"):
        return "ECG_HR_RR"
    if col.startswith("ecg_"):
        return "ECG_PQRST"
    if col.startswith("sc_"):
        return "EDA_SC"
    if col.startswith("resp_"):
        return "Respiration"
    if any(
        col.startswith(f"eeg_{fam}_")
        for fam in ("sp_std", "sp_iqr", "sp_ent", "reg_std", "ap_grad", "faa", "temp_asym")
    ):
        return "EEG_Spatial"
    if any(col.startswith(f"eeg_{fam}_") for fam in ("tvar", "tslope", "maxjump")):
        return "EEG_TemporalVar"
    if col.startswith("eeg_"):
        return "EEG_Bands"
    return "Other"


# ---------------------------------------------------------------------------
# Unified model fit/predict helpers (fold-isolated)
# ---------------------------------------------------------------------------


def _prep_raw(
    x_tr: np.ndarray, x_ev: np.ndarray, *, max_pca: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    return _preprocess_fit_transform(x_tr, x_ev, max_pca=max_pca)


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    n = len(y)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    w = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    return w.astype(np.float32)


def _fit_score_single(
    family: str,
    params: dict[str, Any],
    x_tr: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Fit a single model configuration on training fold and return (score, default_pred, model)."""
    max_pca = params.get("max_pca", None)
    zt, ze = _prep_raw(x_tr, x_ev, max_pca=max_pca)

    if family == "logreg":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(
                C=float(params["C"]),
                class_weight="balanced",
                max_iter=1000,
                random_state=0,
            ).fit(zt, y_tr)
        sc = clf.decision_function(ze).astype(float)
        pred_def = (sc >= 0.0).astype(int)
        return sc, pred_def, clf

    if family == "ridge_va":
        alpha = float(params["alpha"])
        ppl = df_tr["participant_id"]
        yv = (
            df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")
        ).to_numpy(float)
        ya = (
            df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")
        ).to_numpy(float)
        pv_tr = svd_ridge_fit_predict(zt, yv, zt, alpha)
        pa_tr = svd_ridge_fit_predict(zt, ya, zt, alpha)
        sd_v = max(float(np.std(pv_tr)), 1e-6)
        sd_a = max(float(np.std(pa_tr)), 1e-6)
        pv = svd_ridge_fit_predict(zt, yv, ze, alpha)
        pa = svd_ridge_fit_predict(zt, ya, ze, alpha)
        sc = (pa / sd_a - pv / sd_v).astype(float)
        pred_def = (sc >= 0.0).astype(int)
        # Also compute linear weight vector for interpretability when no PCA
        coef_info = None
        if max_pca is None:
            xm = zt.mean(axis=0, keepdims=True)
            u, s, vt = np.linalg.svd(zt - xm, full_matrices=False)
            cv = vt.T @ ((s / (s * s + alpha)) * (u.T @ (yv - yv.mean())))
            ca = vt.T @ ((s / (s * s + alpha)) * (u.T @ (ya - ya.mean())))
            coef_info = np.abs(ca / sd_a - cv / sd_v)
        return sc, pred_def, coef_info

    if family == "rf":
        clf = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 250)),
            max_depth=params.get("max_depth", 8),
            min_samples_leaf=int(params.get("min_samples_leaf", 20)),
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced_subsample",
            random_state=0,
            n_jobs=-1,
        ).fit(zt, y_tr)
        prob = clf.predict_proba(ze)[:, 1].astype(float)
        return prob, (prob >= 0.5).astype(int), clf

    if family == "gbdt":
        clf = HistGradientBoostingClassifier(
            max_iter=int(params.get("max_iter", 200)),
            max_depth=params.get("max_depth", 4),
            learning_rate=float(params.get("learning_rate", 0.05)),
            min_samples_leaf=int(params.get("min_samples_leaf", 40)),
            l2_regularization=float(params.get("l2_regularization", 10.0)),
            class_weight="balanced",
            random_state=0,
        ).fit(zt, y_tr)
        prob = clf.predict_proba(ze)[:, 1].astype(float)
        return prob, (prob >= 0.5).astype(int), clf

    if family == "xgb":
        n_pos = max(int((y_tr == 1).sum()), 1)
        n_neg = max(int((y_tr == 0).sum()), 1)
        clf = XGBClassifier(
            n_estimators=int(params.get("n_estimators", 250)),
            max_depth=int(params.get("max_depth", 3)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            reg_lambda=float(params.get("reg_lambda", 10.0)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.5)),
            min_child_weight=float(params.get("min_child_weight", 20.0)),
            scale_pos_weight=float(n_neg / n_pos),
            tree_method="hist",
            eval_metric="logloss",
            random_state=0,
            n_jobs=-1,
        ).fit(zt, y_tr)
        prob = clf.predict_proba(ze)[:, 1].astype(float)
        return prob, (prob >= 0.5).astype(int), clf

    if family == "mlp":
        balanced = bool(params.get("balanced", True))
        mlp = MLPClassifier(
            hidden_layer_sizes=tuple(params.get("hidden_layer_sizes", (64, 32))),
            alpha=float(params.get("alpha", 3.0)),
            max_iter=int(params.get("max_iter", 200)),
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if balanced and "sample_weight" in inspect.signature(mlp.fit).parameters:
                mlp.fit(zt, y_tr, sample_weight=_balanced_weights(y_tr))
            elif balanced:
                # Deterministic balanced oversampling on training fold only
                rng = np.random.default_rng(0)
                pos_idx = np.where(y_tr == 1)[0]
                neg_idx = np.where(y_tr == 0)[0]
                if len(pos_idx) > 0 and len(neg_idx) > len(pos_idx):
                    extra = rng.choice(pos_idx, size=len(neg_idx) - len(pos_idx), replace=True)
                    idx_bal = np.concatenate([neg_idx, pos_idx, extra])
                    rng.shuffle(idx_bal)
                    mlp.fit(zt[idx_bal], y_tr[idx_bal])
                else:
                    mlp.fit(zt, y_tr)
            else:
                mlp.fit(zt, y_tr)
        prob = np.clip(mlp.predict_proba(ze)[:, 1].astype(float), 1e-6, 1.0 - 1e-6)
        if balanced:
            sc = prob
            pred_def = (prob >= 0.5).astype(int)
        else:
            pi = np.clip(float(y_tr.mean()), 1e-6, 1.0 - 1e-6)
            sc = np.log(prob / (1.0 - prob)) - np.log(pi / (1.0 - pi))
            pred_def = (sc >= 0.0).astype(int)
        return sc, pred_def, mlp

    raise ValueError(f"Unknown model family: {family}")


def run_outer_r4(
    dev_df: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    family: str,
    param_grid: list[dict[str, Any]],
    *,
    inner_k: int = 3,
    shuffle_train_y: bool = False,
    collect_models: bool = False,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Run strict R4 3x3 outer CV with blocked inner CV for hyperparams & threshold."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    people = dev_df["participant_id"].astype(str).to_numpy()
    n = len(dev_df)
    oof_scores = np.full(n, np.nan, dtype=float)
    oof_pred_cal = np.zeros(n, dtype=int)
    oof_pred_def = np.zeros(n, dtype=int)
    chosen_params: list[dict[str, Any]] = []
    chosen_thresholds: list[float] = []
    fold_artifacts: list[dict[str, Any]] = []
    rng_shuf = np.random.default_rng(42)

    for p in range(3):
        for t in range(3):
            ev_m = (pf == p) & (tf == t)
            tr_m = (pf != p) & (tf != t)
            if ev_m.sum() == 0 or tr_m.sum() < 20:
                continue

            df_tr = dev_df.iloc[tr_m].reset_index(drop=True)
            x_tr = x[tr_m]
            x_ev = x[ev_m]
            y_tr = y[tr_m].copy()
            if shuffle_train_y:
                y_tr = rng_shuf.permutation(y_tr)

            # Inner blocked CV for hyperparameter selection + leak-free F1 threshold
            ipf, itf = inner_blocked_folds(df_tr, k=inner_k, salt=f"inner-{p}-{t}")
            inner_scores_by_cfg: list[np.ndarray] = [
                np.full(len(df_tr), np.nan, dtype=float) for _ in param_grid
            ]
            for ci, cfg in enumerate(param_grid):
                for ip in range(inner_k):
                    for it in range(inner_k):
                        iev = (ipf == ip) & (itf == it)
                        itr = (ipf != ip) & (itf != it)
                        if iev.sum() == 0 or itr.sum() < 15 or len(np.unique(y_tr[itr])) < 2:
                            continue
                        sc_in, _, _ = _fit_score_single(
                            family,
                            cfg,
                            x_tr[itr],
                            df_tr.iloc[itr].reset_index(drop=True),
                            y_tr[itr],
                            x_tr[iev],
                        )
                        inner_scores_by_cfg[ci][iev] = sc_in

            best_ci = 0
            best_auc = -1.0
            ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
            for ci, sc_in in enumerate(inner_scores_by_cfg):
                wp, _ = _within_person_aucs(ppl_tr, y_tr, sc_in)
                val = float(wp.mean()) if len(wp) else 0.5
                if val > best_auc:
                    best_auc = val
                    best_ci = ci

            best_cfg = param_grid[best_ci]
            thr = _best_macro_f1_threshold(y_tr, inner_scores_by_cfg[best_ci])
            chosen_params.append(best_cfg)
            chosen_thresholds.append(round(float(thr), 5))

            sc_ev, pred_def_ev, fitted = _fit_score_single(
                family, best_cfg, x_tr, df_tr, y_tr, x_ev
            )
            oof_scores[ev_m] = sc_ev
            oof_pred_cal[ev_m] = (sc_ev >= thr).astype(int)
            oof_pred_def[ev_m] = pred_def_ev

            if collect_models:
                fold_artifacts.append(
                    {
                        "fold": (p, t),
                        "tr_m": tr_m,
                        "ev_m": ev_m,
                        "fitted": fitted,
                        "best_cfg": best_cfg,
                    }
                )

    metrics = evaluate_oof(people, y, oof_scores, oof_pred_cal, oof_pred_def, draws=draws)
    return {
        "family": family,
        "metrics": metrics,
        "chosen_params_by_fold": chosen_params,
        "chosen_thresholds_by_fold": chosen_thresholds,
        "oof_scores": oof_scores,
        "fold_artifacts": fold_artifacts,
    }


# ---------------------------------------------------------------------------
# Feature importance (native + OOF permutation by family & top features)
# ---------------------------------------------------------------------------


def compute_importances(
    dev_df: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    col_names: list[str],
    xgb_run: dict[str, Any],
    rf_run: dict[str, Any],
    ridge_run: dict[str, Any],
    *,
    perm_repeats: int = 5,
) -> dict[str, Any]:
    """Compute native & OOF permutation importances for XGB, RF, and Ridge."""
    people = dev_df["participant_id"].astype(str).to_numpy()
    p_cols = len(col_names)

    # 1. Native importances averaged over 9 outer folds
    xgb_native = np.zeros(p_cols, dtype=float)
    rf_native = np.zeros(p_cols, dtype=float)
    ridge_native = np.zeros(p_cols, dtype=float)

    for art in xgb_run["fold_artifacts"]:
        valid = np.isfinite(x[art["tr_m"]]).any(axis=0)
        imp = np.zeros(p_cols, dtype=float)
        imp[valid] = art["fitted"].feature_importances_
        xgb_native += imp / len(xgb_run["fold_artifacts"])

    for art in rf_run["fold_artifacts"]:
        valid = np.isfinite(x[art["tr_m"]]).any(axis=0)
        imp = np.zeros(p_cols, dtype=float)
        imp[valid] = art["fitted"].feature_importances_
        rf_native += imp / len(rf_run["fold_artifacts"])

    for art in ridge_run["fold_artifacts"]:
        valid = np.isfinite(x[art["tr_m"]]).any(axis=0)
        imp = np.zeros(p_cols, dtype=float)
        imp[valid] = art["fitted"]
        ridge_native += imp / len(ridge_run["fold_artifacts"])

    # Normalize to sum to 1 for clear relative weights
    def _norm(v: np.ndarray) -> np.ndarray:
        s = float(v.sum())
        return v / s if s > 0 else v

    xgb_n = _norm(xgb_native)
    rf_n = _norm(rf_native)
    ridge_n = _norm(ridge_native)

    # Family sums
    families = sorted({feature_family(c) for c in col_names})
    fam_indices = {
        fam: [i for i, c in enumerate(col_names) if feature_family(c) == fam]
        for fam in families
    }
    native_by_family = {}
    for fam, idxs in fam_indices.items():
        native_by_family[fam] = {
            "n_features": len(idxs),
            "xgb_rel_weight": round(float(xgb_n[idxs].sum()), 4),
            "rf_rel_weight": round(float(rf_n[idxs].sum()), 4),
            "ridge_rel_weight": round(float(ridge_n[idxs].sum()), 4),
        }

    # 2. Out-of-fold permutation importance for XGB and RF (by family + top candidate features)
    def _oof_perm_drop(run_obj: dict[str, Any], groups: dict[str, list[int]]) -> dict[str, Any]:
        base_aucs, _ = _within_person_aucs(people, y, run_obj["oof_scores"])
        base_mean = float(base_aucs.mean()) if len(base_aucs) else 0.5
        # Precompute standardized eval matrices per fold
        fold_data = []
        for art in run_obj["fold_artifacts"]:
            tr_m, ev_m = art["tr_m"], art["ev_m"]
            valid = np.isfinite(x[tr_m]).any(axis=0)
            valid_map = np.full(p_cols, -1, dtype=int)
            valid_map[valid] = np.arange(int(valid.sum()))
            _, ze = _prep_raw(x[tr_m], x[ev_m], max_pca=None)
            fold_data.append((ev_m, ze, valid_map, art["fitted"]))

        rng = np.random.default_rng(123)
        out: dict[str, Any] = {}
        for gname, idxs in groups.items():
            drops = []
            for _ in range(perm_repeats):
                sc_perm = np.full(len(y), np.nan, dtype=float)
                for ev_m, ze, valid_map, clf in fold_data:
                    zp = ze.copy()
                    mapped = [valid_map[i] for i in idxs if valid_map[i] >= 0]
                    if mapped:
                        perm = rng.permutation(len(zp))
                        zp[:, mapped] = zp[perm][:, mapped]
                    sc_perm[ev_m] = clf.predict_proba(zp)[:, 1]
                pa, _ = _within_person_aucs(people, y, sc_perm)
                drops.append(base_mean - (float(pa.mean()) if len(pa) else 0.5))
            out[gname] = {
                "auc_drop_mean": round(float(np.mean(drops)), 5),
                "auc_drop_sd": round(float(np.std(drops)), 5),
            }
        return out

    xgb_perm_family = _oof_perm_drop(xgb_run, fam_indices)
    rf_perm_family = _oof_perm_drop(rf_run, fam_indices)

    # Top candidate individual features (union of top 12 from XGB, RF, Ridge)
    top_idxs = sorted(
        set(np.argsort(xgb_n)[::-1][:12].tolist())
        | set(np.argsort(rf_n)[::-1][:12].tolist())
        | set(np.argsort(ridge_n)[::-1][:12].tolist())
    )
    single_groups = {col_names[i]: [i] for i in top_idxs}
    xgb_perm_feat = _oof_perm_drop(xgb_run, single_groups)
    rf_perm_feat = _oof_perm_drop(rf_run, single_groups)

    top_features_table = []
    for i in top_idxs:
        cname = col_names[i]
        top_features_table.append(
            {
                "feature": cname,
                "family": feature_family(cname),
                "xgb_gain_rel": round(float(xgb_n[i]), 5),
                "rf_mdi_rel": round(float(rf_n[i]), 5),
                "ridge_abs_rel": round(float(ridge_n[i]), 5),
                "xgb_perm_drop": xgb_perm_feat[cname]["auc_drop_mean"],
                "rf_perm_drop": rf_perm_feat[cname]["auc_drop_mean"],
            }
        )
    top_features_table.sort(key=lambda r: r["xgb_perm_drop"], reverse=True)

    return {
        "by_family_native": native_by_family,
        "by_family_oof_perm_xgb": xgb_perm_family,
        "by_family_oof_perm_rf": rf_perm_family,
        "top_features": top_features_table,
    }


# ---------------------------------------------------------------------------
# Emotion t-SNE (cohorts 2-5, person-centred intra-clip physiology)
# ---------------------------------------------------------------------------


def _build_core_physio_38(frame: pd.DataFrame) -> pd.DataFrame:
    """38 person-centred core intra-clip physiological features (0-10 s)."""
    s07 = build_s07_feature_df(frame)
    cols: dict[str, pd.Series] = {}
    for nm in (
        "ecg_hr_e_chg",
        "ecg_hr_l_chg",
        "sc_mean_e_chg",
        "sc_mean_l_chg",
        "resp_amp_e_chg",
        "resp_amp_l_chg",
        "resp_rate_e_chg",
        "resp_rate_l_chg",
    ):
        cols[nm] = s07[nm]
    for r in REGIONS:
        for b in BANDS:
            cols[f"eeg_{r}_{b}"] = 0.5 * (
                s07[f"eeg_{r}_{b}_e_chg"] + s07[f"eeg_{r}_{b}_l_chg"]
            )
    feat = pd.DataFrame(cols, index=frame.index)
    # Person-centre so clustering reflects emotional state, not participant identity
    pids = frame["participant_id"].astype(str).to_numpy()
    feat = feat - feat.groupby(pids).transform("mean")
    return feat


def run_emotion_tsne(table: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    """Compute unsupervised metrics + render FR/EN t-SNE figures colored by emotion."""
    emo_raw = table["self_reported_emotion_1"].astype("string").str.strip().str.lower()
    valid_emo = emo_raw.notna() & (~emo_raw.isin(["", "nan", "none", "<na>"]))
    sub = table.loc[valid_emo].reset_index(drop=True)
    emo = emo_raw.loc[valid_emo].reset_index(drop=True).to_numpy(str)
    y_stress = stress_label(sub).to_numpy(int)

    feat_df = _build_core_physio_38(sub)
    x_raw = feat_df.to_numpy(dtype=np.float64)
    meds = np.nanmedian(x_raw, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    x_imp = np.where(np.isfinite(x_raw), x_raw, meds[None, :])
    mu = x_imp.mean(axis=0, keepdims=True)
    sd = np.where(x_imp.std(axis=0, keepdims=True) > 1e-8, x_imp.std(axis=0, keepdims=True), 1.0)
    z = (x_imp - mu) / sd

    # PCA(10) on full cohorts 2-5
    pca = PCA(n_components=10, random_state=0)
    pcs = pca.fit_transform(z)
    km7 = KMeans(n_clusters=7, n_init=20, random_state=0).fit_predict(pcs[:, :8])
    ari_emo = float(adjusted_rand_score(emo, km7))
    nmi_emo = float(normalized_mutual_info_score(emo, km7))
    km2 = KMeans(n_clusters=2, n_init=20, random_state=0).fit_predict(pcs[:, :8])
    ari_stress = float(adjusted_rand_score(y_stress, km2))

    # Balanced stratified subsample of the 7 major emotions for crisp visual t-SNE
    rng = np.random.default_rng(42)
    pick_indices = []
    counts_full = {e: int((emo == e).sum()) for e in MAJOR_EMOTIONS}
    counts_sub = {}
    for e in MAJOR_EMOTIONS:
        idx_e = np.where(emo == e)[0]
        if len(idx_e) == 0:
            counts_sub[e] = 0
            continue
        k = min(len(idx_e), 700)
        chosen = rng.choice(idx_e, size=k, replace=False)
        pick_indices.append(chosen)
        counts_sub[e] = int(k)
    sel = np.concatenate(pick_indices)
    rng.shuffle(sel)

    z_sub = pcs[sel, :10]
    emo_sub = emo[sel]
    stress_sub = y_stress[sel]

    # Silhouette & 15-NN purity in 10D PCA space
    sil_pca = float(silhouette_score(z_sub, emo_sub))
    nn10 = NearestNeighbors(n_neighbors=16).fit(z_sub)
    nbrs10 = nn10.kneighbors(z_sub, return_distance=False)[:, 1:]
    knn_purity_pca = float(np.mean(emo_sub[nbrs10] == emo_sub[:, None]))

    # 2D t-SNE
    tsne = TSNE(
        n_components=2,
        perplexity=min(40.0, max(5.0, len(z_sub) / 10.0)),
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=42,
    )
    emb = tsne.fit_transform(z_sub)
    sil_tsne = float(silhouette_score(emb, emo_sub))
    nn2 = NearestNeighbors(n_neighbors=16).fit(emb)
    nbrs2 = nn2.kneighbors(emb, return_distance=False)[:, 1:]
    knn_purity_tsne = float(np.mean(emo_sub[nbrs2] == emo_sub[:, None]))
    chance_purity = float(np.sum([(np.mean(emo_sub == e)) ** 2 for e in MAJOR_EMOTIONS]))

    # Render FR & EN figures directly on CI (zero private rows exported)
    for lang in ("fr", "en"):
        labels_map = EMOTION_LABELS_FR if lang == "fr" else EMOTION_LABELS_EN
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=220)

        # Panel A: colored by self-reported emotion (rank 1)
        ax = axes[0]
        for e in MAJOR_EMOTIONS:
            m = emo_sub == e
            if not m.any():
                continue
            ax.scatter(
                emb[m, 0],
                emb[m, 1],
                s=7,
                alpha=0.45,
                color=EMOTION_COLORS[e],
                label=f"{labels_map[e]} (n={m.sum()})",
                edgecolors="none",
                rasterized=True,
            )
            # Mark centroid with a bordered diamond
            cx, cy = float(np.median(emb[m, 0])), float(np.median(emb[m, 1]))
            ax.scatter(
                [cx],
                [cy],
                s=75,
                marker="D",
                color=EMOTION_COLORS[e],
                edgecolors="black",
                linewidths=1.0,
                zorder=5,
            )
        ax.set_title(
            "A. t-SNE physiologique coloré par émotion (rang 1)"
            if lang == "fr"
            else "A. Physiological t-SNE colored by emotion (rank 1)",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(
            loc="upper right",
            fontsize=7.2,
            frameon=True,
            framealpha=0.88,
            markerscale=1.8,
            ncol=2,
        )
        txt_a = (
            f"ARI = {ari_emo:.4f} | Silhouette = {sil_tsne:+.3f}\n"
            f"Pureté 15-NN = {100*knn_purity_tsne:.1f}% (hasard {100*chance_purity:.1f}%)"
            if lang == "fr"
            else f"ARI = {ari_emo:.4f} | Silhouette = {sil_tsne:+.3f}\n"
            f"15-NN purity = {100*knn_purity_tsne:.1f}% (chance {100*chance_purity:.1f}%)"
        )
        ax.text(
            0.02,
            0.02,
            txt_a,
            transform=ax.transAxes,
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88},
        )
        ax.grid(alpha=0.18)

        # Panel B: Stress vs Non-Stress
        ax2 = axes[1]
        m0 = stress_sub == 0
        m1 = stress_sub == 1
        ax2.scatter(
            emb[m0, 0],
            emb[m0, 1],
            s=7,
            alpha=0.32,
            color="#5D6D7E",
            label=(
                f"Hors stress (n={m0.sum()})" if lang == "fr" else f"Non-stress (n={m0.sum()})"
            ),
            edgecolors="none",
            rasterized=True,
        )
        ax2.scatter(
            emb[m1, 0],
            emb[m1, 1],
            s=9,
            alpha=0.55,
            color="#C0392B",
            label=(
                f"Stress V≤4, A≥6 (n={m1.sum()})"
                if lang == "fr"
                else f"Stress V≤4, A≥6 (n={m1.sum()})"
            ),
            edgecolors="none",
            rasterized=True,
        )
        for mask_s, col_s in ((m0, "#2C3E50"), (m1, "#922B21")):
            if mask_s.any():
                ax2.scatter(
                    [float(np.median(emb[mask_s, 0]))],
                    [float(np.median(emb[mask_s, 1]))],
                    s=90,
                    marker="D",
                    color=col_s,
                    edgecolors="white",
                    linewidths=1.2,
                    zorder=5,
                )
        ax2.set_title(
            "B. Même projection : Stress vs Hors stress"
            if lang == "fr"
            else "B. Same embedding: Stress vs Non-stress",
            fontsize=10,
            fontweight="bold",
        )
        ax2.set_xlabel("t-SNE 1")
        ax2.set_ylabel("t-SNE 2")
        ax2.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.88, markerscale=1.8)
        txt_b = (
            f"k-means (k=2) ARI = {ari_stress:.4f}\n"
            f"n total cohortes 2–5 = {len(sub):,} | losanges = médianes"
            if lang == "fr"
            else f"k-means (k=2) ARI = {ari_stress:.4f}\n"
            f"total cohorts 2–5 n = {len(sub):,} | diamonds = medians"
        )
        ax2.text(
            0.02,
            0.02,
            txt_b,
            transform=ax2.transAxes,
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88},
        )
        ax2.grid(alpha=0.18)

        fig.tight_layout()
        fig.savefig(out_dir / f"tsne_emotions_{lang}.pdf", bbox_inches="tight")
        fig.savefig(out_dir / f"tsne_emotions_{lang}.png", bbox_inches="tight", dpi=220)
        plt.close(fig)

    return {
        "n_trials_cohorts_2_5": int(len(sub)),
        "n_people_cohorts_2_5": int(sub["participant_id"].nunique()),
        "n_features_core_physio": int(feat_df.shape[1]),
        "n_tsne_subsample": int(len(sel)),
        "counts_full": counts_full,
        "counts_subsample": counts_sub,
        "pca_var_explained_top10": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "kmeans_k7_ari_emotion": round(ari_emo, 5),
        "kmeans_k7_nmi_emotion": round(nmi_emo, 5),
        "kmeans_k2_ari_stress": round(ari_stress, 5),
        "silhouette_pca10_emotion": round(sil_pca, 5),
        "silhouette_tsne2d_emotion": round(sil_tsne, 5),
        "knn15_purity_pca10": round(knn_purity_pca, 4),
        "knn15_purity_tsne2d": round(knn_purity_tsne, 4),
        "knn15_chance_purity": round(chance_purity, 4),
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_all(data_dir: Path, out_dir: Path, *, fast: bool = False) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    draws = 200 if fast else DRAWS
    perm_reps = 2 if fast else 5

    table, _ = load_cached_tables(data_dir)
    dev_df = table[table["split"] == "dev"].copy().reset_index(drop=True)
    y_dev = stress_label(dev_df).to_numpy(int)

    s07_full = build_s07_feature_df(dev_df)
    no_post_cols, post_cols = split_post_columns(list(s07_full.columns))
    x_284 = s07_full[no_post_cols].to_numpy(dtype=np.float32)
    x_448 = s07_full.to_numpy(dtype=np.float32)

    print(
        f"Loaded dev split: n={len(dev_df)}, pos_rate={y_dev.mean():.4f}, "
        f"features={len(no_post_cols)} intra-clip / {len(s07_full.columns)} full",
        flush=True,
    )

    # 1. Mainstream model comparison (R4 strict, 284 intra-clip features)
    n_est_rf = 60 if fast else 250
    n_est_xgb = 60 if fast else 250
    model_specs: list[tuple[str, str, list[dict[str, Any]]]] = [
        (
            "logreg_nested_no_pca",
            "logreg",
            [{"C": c, "max_pca": None} for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)],
        ),
        (
            "logreg_nested_pca64",
            "logreg",
            [{"C": c, "max_pca": 64} for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)],
        ),
        (
            "ridge_va_nested_no_pca",
            "ridge_va",
            [{"alpha": a, "max_pca": None} for a in (10.0, 100.0, 1000.0, 10000.0)],
        ),
        (
            "ridge_va_nested_pca64",
            "ridge_va",
            [{"alpha": a, "max_pca": 64} for a in (10.0, 100.0, 1000.0, 10000.0)],
        ),
        (
            "rf_nested",
            "rf",
            [
                {"n_estimators": n_est_rf, "max_depth": d, "min_samples_leaf": msl}
                for d, msl in ((4, 40), (8, 20), (12, 10), (None, 10))
            ],
        ),
        (
            "gbdt_nested",
            "gbdt",
            [
                {"max_iter": 180 if not fast else 60, "max_depth": d, "learning_rate": lr, "l2_regularization": l2}
                for d, lr, l2 in ((3, 0.03, 10.0), (4, 0.05, 10.0), (5, 0.03, 20.0), (3, 0.08, 1.0))
            ],
        ),
        (
            "xgb_nested",
            "xgb",
            [
                {
                    "n_estimators": n_est_xgb,
                    "max_depth": d,
                    "learning_rate": lr,
                    "reg_lambda": lam,
                }
                for d, lr, lam in (
                    (2, 0.03, 10.0),
                    (3, 0.03, 10.0),
                    (4, 0.05, 20.0),
                    (5, 0.03, 50.0),
                )
            ],
        ),
        (
            "mlp_nested_balanced",
            "mlp",
            [
                {"hidden_layer_sizes": h, "alpha": a, "max_iter": 150 if not fast else 40, "balanced": True}
                for h, a in (((64,), 1.0), ((64, 32), 3.0), ((128, 64), 10.0), ((64, 32), 0.3))
            ],
        ),
        # Legacy Study-07 single-point heuristics for transparent audit
        (
            "gbdt_legacy_s07_heuristic",
            "gbdt",
            [{"max_iter": 120, "max_depth": 4, "learning_rate": 0.05, "min_samples_leaf": 40, "l2_regularization": 10.0}],
        ),
        (
            "mlp_legacy_s07_unbalanced",
            "mlp",
            [{"hidden_layer_sizes": (64, 32), "alpha": 3.0, "max_iter": 80, "balanced": False}],
        ),
    ]

    main_results: dict[str, Any] = {}
    saved_runs: dict[str, dict[str, Any]] = {}
    for name, fam, grid in model_specs:
        ts = time.time()
        need_models = name in ("xgb_nested", "rf_nested", "ridge_va_nested_no_pca")
        res = run_outer_r4(
            dev_df,
            x_284,
            y_dev,
            fam,
            grid,
            collect_models=need_models,
            draws=draws,
        )
        main_results[name] = {
            "family": fam,
            "n_features": int(x_284.shape[1]),
            "metrics": res["metrics"],
            "chosen_params_by_fold": res["chosen_params_by_fold"],
            "chosen_thresholds_by_fold": res["chosen_thresholds_by_fold"],
            "elapsed_s": round(time.time() - ts, 1),
        }
        if need_models:
            saved_runs[name] = res
        m = res["metrics"]
        print(
            f"[284] {name:28s} wpAUC={m['within_person_auc']['mean']} "
            f"pAUC={m['pooled_auc']['value']} "
            f"macroF1={m['macro_f1_calibrated']['value']} "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )

    # Also compare key models on full 448 features (with [10, 12) s post-clip)
    full448_results: dict[str, Any] = {}
    for name, fam, grid in (
        ("logreg_nested_no_pca", "logreg", [{"C": c, "max_pca": None} for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)]),
        ("ridge_va_nested_pca64", "ridge_va", [{"alpha": a, "max_pca": 64} for a in (10.0, 100.0, 1000.0, 10000.0)]),
        ("rf_nested", "rf", [{"n_estimators": n_est_rf, "max_depth": d, "min_samples_leaf": msl} for d, msl in ((4, 40), (8, 20), (12, 10))]),
        ("xgb_nested", "xgb", [{"n_estimators": n_est_xgb, "max_depth": d, "learning_rate": lr, "reg_lambda": lam} for d, lr, lam in ((2, 0.03, 10.0), (3, 0.03, 10.0), (4, 0.05, 20.0))]),
    ):
        res = run_outer_r4(dev_df, x_448, y_dev, fam, grid, draws=draws)
        full448_results[name] = {
            "n_features": int(x_448.shape[1]),
            "metrics": res["metrics"],
        }
        m = res["metrics"]
        print(
            f"[448] {name:28s} wpAUC={m['within_person_auc']['mean']} macroF1={m['macro_f1_calibrated']['value']}",
            flush=True,
        )

    # 2. Hyperparameter sensitivity sweep (sanity check #1)
    sweep_specs: dict[str, tuple[str, list[tuple[str, dict[str, Any]]]]] = {
        "logreg": (
            "logreg",
            [(f"C={c}", {"C": c, "max_pca": None}) for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)],
        ),
        "ridge_va": (
            "ridge_va",
            [(f"alpha={a:g}", {"alpha": a, "max_pca": None}) for a in (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)],
        ),
        "rf": (
            "rf",
            [
                (f"depth={d}_leaf={msl}", {"n_estimators": n_est_rf, "max_depth": d, "min_samples_leaf": msl})
                for d, msl in ((3, 40), (6, 20), (10, 10), (None, 5))
            ],
        ),
        "xgb": (
            "xgb",
            [
                (
                    f"d={d}_lr={lr}_l2={lam:g}",
                    {"n_estimators": n_est_xgb, "max_depth": d, "learning_rate": lr, "reg_lambda": lam},
                )
                for d, lr, lam in (
                    (2, 0.03, 10.0),
                    (3, 0.03, 10.0),
                    (3, 0.05, 50.0),
                    (5, 0.05, 10.0),
                    (7, 0.05, 1.0),
                )
            ],
        ),
        "mlp": (
            "mlp",
            [
                (
                    f"h={h}_a={a}",
                    {"hidden_layer_sizes": h, "alpha": a, "max_iter": 150 if not fast else 40, "balanced": True},
                )
                for h, a in (((32,), 1.0), ((64, 32), 0.1), ((64, 32), 3.0), ((128, 64), 10.0))
            ],
        ),
    }
    hyperparam_sensitivity: dict[str, Any] = {}
    for fam_key, (fam, items) in sweep_specs.items():
        hyperparam_sensitivity[fam_key] = {}
        for label_cfg, cfg in items:
            res = run_outer_r4(dev_df, x_284, y_dev, fam, [cfg], draws=draws)
            hyperparam_sensitivity[fam_key][label_cfg] = res["metrics"]
        print(f"[sweep] completed {fam_key}", flush=True)

    # 3. Feature removal / modality ablations (sanity check #2)
    ablation_masks: dict[str, list[int]] = {
        "drop_eeg": [i for i, c in enumerate(no_post_cols) if not c.startswith("eeg_")],
        "drop_eda": [i for i, c in enumerate(no_post_cols) if not c.startswith("sc_")],
        "drop_ecg": [i for i, c in enumerate(no_post_cols) if not c.startswith("ecg_")],
        "drop_ecg_pqrst": [i for i, c in enumerate(no_post_cols) if feature_family(c) != "ECG_PQRST"],
        "drop_resp": [i for i, c in enumerate(no_post_cols) if not c.startswith("resp_")],
        "only_eeg": [i for i, c in enumerate(no_post_cols) if c.startswith("eeg_")],
        "only_eda": [i for i, c in enumerate(no_post_cols) if c.startswith("sc_")],
        "only_ecg": [i for i, c in enumerate(no_post_cols) if c.startswith("ecg_")],
        "only_resp": [i for i, c in enumerate(no_post_cols) if c.startswith("resp_")],
    }
    ablations: dict[str, Any] = {}
    for ab_name, idxs in ablation_masks.items():
        if not idxs:
            continue
        x_sub = x_284[:, idxs]
        r_ridge = run_outer_r4(
            dev_df,
            x_sub,
            y_dev,
            "ridge_va",
            [{"alpha": a, "max_pca": None} for a in (10.0, 100.0, 1000.0, 10000.0)],
            draws=draws,
        )
        r_xgb = run_outer_r4(
            dev_df,
            x_sub,
            y_dev,
            "xgb",
            [{"n_estimators": n_est_xgb, "max_depth": 3, "learning_rate": 0.03, "reg_lambda": 10.0}],
            draws=draws,
        )
        ablations[ab_name] = {
            "n_features": len(idxs),
            "ridge_va": r_ridge["metrics"],
            "xgb": r_xgb["metrics"],
        }
        print(
            f"[ablation] {ab_name:16s} n={len(idxs):3d} "
            f"ridge={r_ridge['metrics']['within_person_auc']['mean']} "
            f"xgb={r_xgb['metrics']['within_person_auc']['mean']}",
            flush=True,
        )

    # 4. Non-classifying sanity-check controls (epoch number, pre-onset, shuffled labels)
    idx_raw, idx_norm, _, _ = build_session_order_and_prev_trial(dev_df, x_284[:, :1])
    x_epoch = np.column_stack([idx_raw, idx_norm]).astype(np.float32)

    pre_strict_cols = sorted(
        [
            c
            for c in ("b05_sc_ref", "b05_resp_amp_ref", "b05_ecg_hr_ref", "b05_ecg_rr_ref")
            if c in dev_df.columns
        ]
        + [c for c in dev_df.columns if c.startswith("e05_ref_")]
    )
    ref_rich_cols = sorted(
        c for c in dev_df.columns if ("_ref" in c) and (c not in pre_strict_cols) and pd.api.types.is_numeric_dtype(dev_df[c])
    )

    sanity_controls: dict[str, Any] = {}
    for cname, x_ctrl in (
        ("epoch_number", x_epoch),
        (
            "pre_onset_strict_0s",
            dev_df[pre_strict_cols].to_numpy(dtype=np.float32) if pre_strict_cols else None,
        ),
        (
            "pre_onset_rich_ref",
            dev_df[ref_rich_cols].to_numpy(dtype=np.float32) if ref_rich_cols else None,
        ),
    ):
        if x_ctrl is None or x_ctrl.shape[1] == 0:
            continue
        r_log = run_outer_r4(
            dev_df,
            x_ctrl,
            y_dev,
            "logreg",
            [{"C": c, "max_pca": None} for c in (1e-3, 1e-2, 1e-1, 1.0)],
            draws=draws,
        )
        r_xgb = run_outer_r4(
            dev_df,
            x_ctrl,
            y_dev,
            "xgb",
            [{"n_estimators": n_est_xgb, "max_depth": 3, "learning_rate": 0.03, "reg_lambda": 10.0}],
            draws=draws,
        )
        sanity_controls[cname] = {
            "n_features": int(x_ctrl.shape[1]),
            "logreg": r_log["metrics"],
            "xgb": r_xgb["metrics"],
        }
        print(
            f"[sanity] {cname:20s} logreg={r_log['metrics']['within_person_auc']['mean']} "
            f"xgb={r_xgb['metrics']['within_person_auc']['mean']}",
            flush=True,
        )

    # Shuffled-label negative control
    r_shuf_log = run_outer_r4(
        dev_df,
        x_284,
        y_dev,
        "logreg",
        [{"C": 0.01, "max_pca": None}],
        shuffle_train_y=True,
        draws=draws,
    )
    r_shuf_xgb = run_outer_r4(
        dev_df,
        x_284,
        y_dev,
        "xgb",
        [{"n_estimators": n_est_xgb, "max_depth": 3, "learning_rate": 0.03, "reg_lambda": 10.0}],
        shuffle_train_y=True,
        draws=draws,
    )
    sanity_controls["shuffled_labels"] = {
        "n_features": int(x_284.shape[1]),
        "logreg": r_shuf_log["metrics"],
        "xgb": r_shuf_xgb["metrics"],
    }

    # 5. Feature importances (XGBoost, RF, Ridge)
    print("Computing XGB / RF / Ridge feature importances...", flush=True)
    importances = compute_importances(
        dev_df,
        x_284,
        y_dev,
        no_post_cols,
        saved_runs["xgb_nested"],
        saved_runs["rf_nested"],
        saved_runs["ridge_va_nested_no_pca"],
        perm_repeats=perm_reps,
    )

    # 6. Emotion t-SNE (cohorts 2-5)
    print("Computing emotion t-SNE on cohorts 2-5...", flush=True)
    tsne_summary = run_emotion_tsne(table, out_dir)

    result = {
        "salt": STUDY09_BASE_SALT,
        "dev_n_trials": int(len(dev_df)),
        "dev_n_people": int(dev_df["participant_id"].nunique()),
        "dev_n_themes": int(dev_df["theme"].nunique()),
        "dev_stress_rate": round(float(y_dev.mean()), 4),
        "n_features_intra_clip": len(no_post_cols),
        "n_features_full": len(s07_full.columns),
        "n_features_post_clip": len(post_cols),
        "main_models_284": main_results,
        "comparison_models_448": full448_results,
        "hyperparam_sensitivity_284": hyperparam_sensitivity,
        "modality_ablations_284": ablations,
        "sanity_controls": sanity_controls,
        "feature_importances_284": importances,
        "emotion_tsne": tsne_summary,
        "total_elapsed_s": round(time.time() - t0, 1),
    }

    out_json = out_dir / "aurelien_audit_metrics.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Done in {result['total_elapsed_s']}s -> {out_json}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    run_all(args.data, args.out, fast=args.fast)


if __name__ == "__main__":
    main()
