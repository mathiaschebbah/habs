"""Hill-Climb Round 2 (CPU): Strictly Clean [-3, 10) s Full-Rank FM Kernels, Multi-Phase Probes, and Hierarchical Stacking.

Strict zero-leakage Cold-Start R4 protocol on the canonical HABS development split
(``habs-ssl-2026-11-24-b``, 12,693 dev trials, 228 IDs, 208 stress-eligible IDs, 66 themes):
- STRICTLY intra-clip ``[0, 10) s`` (plus ``[-3, 0) s`` pre-stimulus reference ONLY).
  ZERO ``[10, 12) s`` post-clip features AND ZERO 15-s ``PhysioJEPA`` predictions.
- Every outer fold ``(p, t)`` is z-standardized strictly using its training-fold
  statistics before pooling across theme folds, eliminating theme-fold offset drift.
- Exploits 5 discoveries from Round 1:
  1. Full-rank Dual Linear & Cosine-RBF Kernel Ridge (no aggressive PCA(64) truncation!)
     over L2-hypersphere-normalized 5-phase embeddings ``[early, late, late-early,
     early-ref, late-ref]`` across ALL FIVE pretrained EEG foundation models
     (``REVE``, ``EEGPT``, ``CBraMod``, ``LaBraM``, ``S-JEPA``) plus interior-46ch
     ``REVE`` (``ac2``) and a joint 5-FM concatenated kernel.
  2. Within-person pairwise ranking linear models across all FM delta/phase views,
     rich peripheral physiology, EEG trajectories, and cross-modal interactions.
  3. Prior-centered log-odds emotion-risk head (fixes Round-1 theme-prior shift).
  4. Nonlinear HistGradientBoosting & RandomForest over clean peripheral + xmodal
     and FM delta views for low-correlation error diversity.
  5. Hierarchical family-balanced stacking (blending within 5 orthogonal families
     first, then Dirichlet-regularized simplex across families) + flat simplex +
     rank-average meta-learners.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import eigh as sp_eigh
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from habs_stress.protocol import inner_blocked_folds
from habs_stress.pub_revision import (
    DRAWS,
    MIN_EACH,
    _preprocess_fit_transform,
    load_cached_tables,
    stress_label,
)
from tools.hillclimb_cpu_r1 import (
    _fit_target_model,
    build_rich_intraclip_blocks,
)

MAJOR_EMOTIONS = ("fear", "disgust", "anger", "sadness", "joy", "relaxation", "neutral")
NEG_EMOTIONS = ("fear", "disgust", "anger", "sadness")


# ---------------------------------------------------------------------------
# 1. Evaluation & Paired Bootstrap (Strict Within-ID + Same-Fit)
# ---------------------------------------------------------------------------


def _wp_auc_map(people: np.ndarray, y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for pid in np.unique(people):
        m = (people == pid) & np.isfinite(scores)
        if not m.any():
            continue
        yi = y[m]
        if yi.sum() >= MIN_EACH and (1 - yi).sum() >= MIN_EACH:
            out[str(pid)] = float(roc_auc_score(yi, scores[m]))
    return out


def _boot_ci(vals: np.ndarray, draws: int = DRAWS, seed: int = 0) -> dict[str, Any]:
    if len(vals) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(draws, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(vals.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n": int(len(vals))}


def _paired_ci(map_a: dict[str, float], map_b: dict[str, float], draws: int = DRAWS, seed: int = 7) -> dict[str, Any]:
    common = sorted(set(map_a).intersection(map_b))
    if not common:
        return {"delta": None, "ci95": [None, None], "n": 0}
    diffs = np.array([map_a[p] - map_b[p] for p in common], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(draws, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta": round(float(diffs.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(len(diffs)),
        "frac_improved": round(float((diffs > 0).mean()), 4),
    }


def _best_f1_thr(y_true: np.ndarray, scores: np.ndarray) -> float:
    valid = np.isfinite(scores)
    yv, sv = y_true[valid], scores[valid]
    if len(yv) == 0 or len(np.unique(yv)) < 2:
        return 0.0
    qs = np.unique(np.quantile(sv, np.linspace(0.05, 0.95, 51)))
    best_thr, best_f1 = float(qs[len(qs) // 2]), -1.0
    for thr in qs:
        f1 = float(f1_score(yv, (sv >= thr).astype(int), average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


def _same_fit_within_id_auc(df: pd.DataFrame, y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    pf = df["person_fold"].to_numpy(int)
    tf = df["theme_fold"].to_numpy(int)
    ppl = df["participant_id"].astype(str).to_numpy()
    vals = []
    for pid in np.unique(ppl):
        pm = (ppl == pid) & np.isfinite(scores)
        num, den = 0.0, 0
        for p in range(3):
            for t in range(3):
                cm = pm & (pf == p) & (tf == t)
                if not cm.any():
                    continue
                yi, si = y[cm], scores[cm]
                n1, n0 = int((yi == 1).sum()), int((yi == 0).sum())
                if n1 >= 1 and n0 >= 1:
                    w = n1 * n0
                    num += w * float(roc_auc_score(yi, si))
                    den += w
        if den >= 4:
            vals.append(num / den)
    return _boot_ci(np.array(vals, dtype=float), seed=11)


def evaluate_score(
    df: pd.DataFrame,
    y: np.ndarray,
    scores: np.ndarray,
    refs: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    ppl = df["participant_id"].astype(str).to_numpy()
    pmap = _wp_auc_map(ppl, y, scores)
    pf = df["person_fold"].to_numpy(int)
    tf = df["theme_fold"].to_numpy(int)
    pred_cal = np.zeros(len(df), dtype=int)
    for p in range(3):
        for t in range(3):
            ev_m = (pf == p) & (tf == t)
            tr_m = (pf != p) & (tf != t)
            thr = _best_f1_thr(y[tr_m], scores[tr_m])
            pred_cal[ev_m] = (scores[ev_m] >= thr).astype(int)
    valid = np.isfinite(scores)
    res: dict[str, Any] = {
        "within_person_auc": _boot_ci(np.array(list(pmap.values()), dtype=float)),
        "same_fit_within_id_auc": _same_fit_within_id_auc(df, y, scores),
        "pooled_auc": round(float(roc_auc_score(y[valid], scores[valid])), 4) if valid.any() else None,
        "macro_f1_calibrated": round(float(f1_score(y[valid], pred_cal[valid], average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y[valid], pred_cal[valid])), 4),
    }
    if refs:
        res["paired_gains"] = {rname: _paired_ci(pmap, rmap) for rname, rmap in refs.items()}
    return res, pmap


# ---------------------------------------------------------------------------
# 2. Full-Rank L2-Sphere Phase Embeddings + Dual Linear / RBF Kernel Ridge
# ---------------------------------------------------------------------------


def _l2_rows(x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-6)).astype(np.float32)


def _targets_multitask(df_tr: pd.DataFrame) -> np.ndarray:
    ppl = df_tr["participant_id"]
    ys = stress_label(df_tr).to_numpy(np.float64)
    ys_s = ((df_tr["rating_valence"] <= 3.0) & (df_tr["rating_arousal"] >= 7.0)).to_numpy(np.float64)
    yv = (df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")).to_numpy(np.float64)
    ya = (df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(np.float64)
    yv = yv / max(float(np.std(yv)), 1e-4)
    ya = ya / max(float(np.std(ya)), 1e-4)
    ys_c = (ys - ys.mean()) / max(float(np.std(ys)), 1e-4)
    yss_c = (ys_s - ys_s.mean()) / max(float(np.std(ys_s)), 1e-4)
    return np.column_stack([ys_c, yss_c, yv, ya])


def _combine_mt_preds(preds: np.ndarray, ref_preds: np.ndarray) -> np.ndarray:
    """Combine (stress, strict, valence, arousal) standardized strictly using ref_preds."""
    sds = np.maximum(np.std(ref_preds, axis=0), 1e-6)
    mus = np.mean(ref_preds, axis=0)
    z = (preds - mus) / sds
    # Positive weights for stress, strict, arousal; negative for valence
    return 0.30 * z[:, 0] + 0.15 * z[:, 1] - 0.28 * z[:, 2] + 0.27 * z[:, 3]


def _dual_kernel_matrix(
    x_a: np.ndarray, x_b: np.ndarray, *, kernel: str = "linear", gamma: float = 0.25
) -> np.ndarray:
    gram = (x_a @ x_b.T).astype(np.float64)
    if kernel == "linear":
        return gram
    # Squared Euclidean distance on pre-normalized rows
    na = np.sum(x_a.astype(np.float64) ** 2, axis=1, keepdims=True)
    nb = np.sum(x_b.astype(np.float64) ** 2, axis=1, keepdims=True).T
    sq = np.maximum(na + nb - 2.0 * gram, 0.0)
    return np.exp(-gamma * sq)


def _nystrom_rbf_features(
    x_tr: np.ndarray, x_ev: np.ndarray, *, gamma: float, n_comp: int = 1200, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly fold-isolated Nystrom RBF feature map fitted on x_tr ONLY."""
    n = len(x_tr)
    m = min(n_comp, n)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=m, replace=False)
    lm = x_tr[idx]
    k_mm = _dual_kernel_matrix(lm, lm, kernel="rbf", gamma=gamma)
    evals, evecs = sp_eigh(k_mm, driver="evd", check_finite=False)
    keep = evals > 1e-6
    inv_sqrt = (evecs[:, keep] / np.sqrt(evals[keep])[None, :]).astype(np.float64)
    phi_tr = _dual_kernel_matrix(x_tr, lm, kernel="rbf", gamma=gamma) @ inv_sqrt
    phi_ev = _dual_kernel_matrix(x_ev, lm, kernel="rbf", gamma=gamma) @ inv_sqrt
    return phi_tr, phi_ev


def run_r4_dual_kernel(
    dev_df: pd.DataFrame,
    x_full: np.ndarray,
    y: np.ndarray,
    *,
    kernel: str = "linear",
    alphas: tuple[float, ...] = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
    gammas: tuple[float, ...] = (0.08, 0.25),
    standardize_cols: bool = False,
    nystrom_comp: int = 1200,
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]]:
    """Fast exact Primal Linear / fold-isolated Nystrom RBF Multi-Task Ridge under nested 3x3 CV."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    x_arr = np.nan_to_num(x_full.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def _primal_cv_fit(
        f_tr: np.ndarray, f_ev: np.ndarray, y_mt: np.ndarray, y_bin: np.ndarray, ppl_tr: np.ndarray, ipf: np.ndarray, itf: np.ndarray
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        oof_by_a = {a: np.zeros((len(f_tr), 4), dtype=np.float64) for a in alphas}
        for ip in range(3):
            for it in range(3):
                itr = np.where((ipf != ip) & (itf != it))[0]
                iev = np.where((ipf == ip) & (itf == it))[0]
                xs, xe_i = f_tr[itr], f_tr[iev]
                gram = xs.T @ xs
                evals, evecs = sp_eigh(gram, driver="evd", check_finite=False)
                evals = np.maximum(evals, 0.0)
                v_xty = evecs.T @ (xs.T @ y_mt[itr])
                xv = xe_i @ evecs
                for a in alphas:
                    oof_by_a[a][iev] = xv @ (v_xty / (evals + a)[:, None])
        best_a, best_auc = alphas[len(alphas) // 2], -1.0
        best_in = oof_by_a[best_a]
        for a in alphas:
            sc_in = _combine_mt_preds(oof_by_a[a], oof_by_a[a])
            pmap = _wp_auc_map(ppl_tr, y_bin, sc_in)
            auc = float(np.mean(list(pmap.values()))) if pmap else 0.5
            if auc > best_auc:
                best_auc, best_a, best_in = auc, a, oof_by_a[a]
        gram = f_tr.T @ f_tr
        evals, evecs = sp_eigh(gram, driver="evd", check_finite=False)
        evals = np.maximum(evals, 0.0)
        w_mat = evecs @ ((evecs.T @ (f_tr.T @ y_mt)) / (evals + best_a)[:, None])
        ev_raw = f_ev @ w_mat
        return best_auc, best_a, best_in, ev_raw

    def _run_outer(p: int, t: int) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
        tr_m = (pf != p) & (tf != t)
        ev_m = (pf == p) & (tf == t)
        df_tr = dev_df.loc[tr_m].reset_index(drop=True)
        x_tr, x_ev = x_arr[tr_m], x_arr[ev_m]
        if standardize_cols:
            mu = x_tr.mean(axis=0, keepdims=True)
            sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-4)
            x_tr = np.clip((x_tr - mu) / sd, -6.0, 6.0)
            x_ev = np.clip((x_ev - mu) / sd, -6.0, 6.0)
            scale = math.sqrt(max(1, x_tr.shape[1]))
            x_tr = (x_tr / scale).astype(np.float32)
            x_ev = (x_ev / scale).astype(np.float32)
        else:
            mu = x_tr.mean(axis=0, keepdims=True)
            x_tr = x_tr - mu
            x_ev = x_ev - mu
            rms = max(float(np.sqrt(np.mean(np.sum(x_tr**2, axis=1)))), 1e-4)
            x_tr = (x_tr / rms).astype(np.float32)
            x_ev = (x_ev / rms).astype(np.float32)

        y_tr_mt = _targets_multitask(df_tr)
        y_tr_bin = y[tr_m]
        ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
        ipf, itf = inner_blocked_folds(df_tr, k=3, salt=f"krr-{kernel}-{p}-{t}")

        if kernel == "linear":
            if x_tr.shape[1] <= 2600:
                _, _, best_inner_oof, ev_raw = _primal_cv_fit(
                    x_tr.astype(np.float64), x_ev.astype(np.float64), y_tr_mt, y_tr_bin, ppl_tr, ipf, itf
                )
            else:
                # Dual exact linear for wide concatenated 5-FM (>2600 dims)
                k_tr = _dual_kernel_matrix(x_tr, x_tr, kernel="linear")
                k_ev = _dual_kernel_matrix(x_ev, x_tr, kernel="linear")
                oof_by_a = {a: np.zeros((len(df_tr), 4), dtype=np.float64) for a in alphas}
                for ip in range(3):
                    for it in range(3):
                        itr = np.where((ipf != ip) & (itf != it))[0]
                        iev = np.where((ipf == ip) & (itf == it))[0]
                        evals, evecs = sp_eigh(k_tr[np.ix_(itr, itr)], driver="evd", check_finite=False)
                        evals = np.maximum(evals, 0.0)
                        uy = evecs.T @ y_tr_mt[itr]
                        ku = k_tr[np.ix_(iev, itr)] @ evecs
                        for a in alphas:
                            oof_by_a[a][iev] = ku @ (uy / (evals + a)[:, None])
                best_a, best_auc = alphas[len(alphas) // 2], -1.0
                best_inner_oof = oof_by_a[best_a]
                for a in alphas:
                    sc_in = _combine_mt_preds(oof_by_a[a], oof_by_a[a])
                    pmap = _wp_auc_map(ppl_tr, y_tr_bin, sc_in)
                    auc = float(np.mean(list(pmap.values()))) if pmap else 0.5
                    if auc > best_auc:
                        best_auc, best_a, best_inner_oof = auc, a, oof_by_a[a]
                evals, evecs = sp_eigh(k_tr, driver="evd", check_finite=False)
                evals = np.maximum(evals, 0.0)
                coef = evecs @ ((evecs.T @ y_tr_mt) / (evals + best_a)[:, None])
                ev_raw = k_ev @ coef
        else:
            best_auc = -1.0
            best_inner_oof = np.zeros((len(df_tr), 4), dtype=np.float64)
            ev_raw = np.zeros((len(x_ev), 4), dtype=np.float64)
            for gi, g in enumerate(gammas):
                phi_tr, phi_ev = _nystrom_rbf_features(
                    x_tr, x_ev, gamma=g, n_comp=nystrom_comp, seed=100 * p + 10 * t + gi
                )
                auc, _, in_o, ev_o = _primal_cv_fit(phi_tr, phi_ev, y_tr_mt, y_tr_bin, ppl_tr, ipf, itf)
                if auc > best_auc:
                    best_auc, best_inner_oof, ev_raw = auc, in_o, ev_o

        in_sc = _combine_mt_preds(best_inner_oof, best_inner_oof)
        ev_sc = _combine_mt_preds(ev_raw, best_inner_oof)
        mu_s, sd_s = float(np.mean(in_sc)), max(float(np.std(in_sc)), 1e-6)
        return p, t, np.where(ev_m)[0], (in_sc - mu_s) / sd_s, (ev_sc - mu_s) / sd_s

    jobs = Parallel(n_jobs=4)(delayed(_run_outer)(p, t) for p in range(3) for t in range(3))
    oof = np.full(len(dev_df), np.nan, dtype=float)
    per_fold: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for p, t, ev_idx, in_sc, ev_sc in jobs:
        oof[ev_idx] = ev_sc
        per_fold[(p, t)] = (in_sc, ev_sc)
    return oof, per_fold


def _fit_predict_prior_emotion_risk(
    x_tr: np.ndarray, df_tr: pd.DataFrame, x_ev: np.ndarray, cfg: dict[str, Any]
) -> np.ndarray:
    """7-class emotion classifier -> prior-centered log-odds of negative emotion (fixes fold offset!)."""
    emo = df_tr["self_reported_emotion_1"].astype(str).str.strip().str.lower().to_numpy()
    known = np.isin(emo, MAJOR_EMOTIONS)
    if known.sum() < 100 or len(np.unique(emo[known])) < 3:
        return np.zeros(len(x_ev), dtype=float)
    clf = LogisticRegression(C=float(cfg.get("C", 0.05)), max_iter=400, class_weight="balanced")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(x_tr[known], emo[known])
    probs = clf.predict_proba(x_ev)
    cls_list = list(clf.classes_)
    neg_idx = [i for i, c in enumerate(cls_list) if c in NEG_EMOTIONS]
    pos_idx = [i for i, c in enumerate(cls_list) if c not in NEG_EMOTIONS]
    p_neg = np.clip(probs[:, neg_idx].sum(axis=1), 1e-4, 1.0 - 1e-4)
    p_pos = np.clip(probs[:, pos_idx].sum(axis=1), 1e-4, 1.0 - 1e-4)
    return np.log(p_neg / p_pos)


def _fit_predict_hgb_va(
    x_tr: np.ndarray, df_tr: pd.DataFrame, x_ev: np.ndarray, cfg: dict[str, Any]
) -> np.ndarray:
    """Regularized HistGradientBoostingRegressor on centered V & A -> A - V."""
    ppl = df_tr["participant_id"]
    yv = (df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")).to_numpy(float)
    ya = (df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(float)
    kw = {
        "max_depth": int(cfg.get("max_depth", 3)),
        "max_iter": int(cfg.get("max_iter", 90)),
        "learning_rate": float(cfg.get("lr", 0.04)),
        "min_samples_leaf": int(cfg.get("min_leaf", 60)),
        "l2_regularization": float(cfg.get("l2", 20.0)),
        "max_bins": 64,
        "random_state": 42,
    }
    mv = HistGradientBoostingRegressor(**kw).fit(x_tr, yv)
    ma = HistGradientBoostingRegressor(**kw).fit(x_tr, ya)
    pv_tr, pa_tr = mv.predict(x_tr), ma.predict(x_tr)
    pv_ev, pa_ev = mv.predict(x_ev), ma.predict(x_ev)
    sd_v = max(float(np.std(pv_tr)), 1e-6)
    sd_a = max(float(np.std(pa_tr)), 1e-6)
    return pa_ev / sd_a - pv_ev / sd_v


def run_r4_zstd_model(
    dev_df: pd.DataFrame,
    x_raw: np.ndarray,
    pca_k: int | None,
    y: np.ndarray,
    model_kind: str,
    grid: list[dict[str, Any]],
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]]:
    """Nested 3x3 person x theme CV with strict outer-fold training-stats z-standardization."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)

    def _fit_one(x_tr: np.ndarray, df_tr: pd.DataFrame, x_ev: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        if model_kind in ("ridge_va", "ridge_multitask", "rank_linear"):
            return _fit_target_model(model_kind, cfg, x_tr, df_tr, stress_label(df_tr).to_numpy(int), x_ev)
        if model_kind == "prior_emotion_risk":
            return _fit_predict_prior_emotion_risk(x_tr, df_tr, x_ev, cfg)
        if model_kind == "hgb_va":
            return _fit_predict_hgb_va(x_tr, df_tr, x_ev, cfg)
        if model_kind == "rf":
            clf = RandomForestClassifier(
                n_estimators=180,
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=1,
                random_state=42,
            )
            clf.fit(x_tr, stress_label(df_tr).to_numpy(int))
            return clf.predict_proba(x_ev)[:, 1]
        raise ValueError(model_kind)

    def _run_outer(p: int, t: int) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
        tr_m = (pf != p) & (tf != t)
        ev_m = (pf == p) & (tf == t)
        df_tr = dev_df.loc[tr_m].reset_index(drop=True)
        y_tr = y[tr_m]
        ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
        ipf, itf = inner_blocked_folds(df_tr, k=3, salt=f"r2-{model_kind}-{p}-{t}")

        best_cfg, best_auc = grid[0], -1.0
        best_in = np.zeros(len(df_tr), dtype=float)
        for cfg in grid:
            in_oof = np.full(len(df_tr), np.nan, dtype=float)
            for ip in range(3):
                for it in range(3):
                    im_tr = (ipf != ip) & (itf != it)
                    im_ev = (ipf == ip) & (itf == it)
                    xt, xe = _preprocess_fit_transform(x_raw[tr_m][im_tr], x_raw[tr_m][im_ev], max_pca=pca_k)
                    in_oof[im_ev] = _fit_one(xt, df_tr.loc[im_tr], xe, cfg)
            pmap = _wp_auc_map(ppl_tr, y_tr, in_oof)
            auc = float(np.mean(list(pmap.values()))) if pmap else 0.5
            if auc > best_auc:
                best_auc, best_cfg, best_in = auc, cfg, in_oof

        xt, xe = _preprocess_fit_transform(x_raw[tr_m], x_raw[ev_m], max_pca=pca_k)
        ev_pred = _fit_one(xt, df_tr, xe, best_cfg)
        # Strict training-fold z-standardization eliminates theme-fold offset!
        mu_s, sd_s = float(np.nanmean(best_in)), max(float(np.nanstd(best_in)), 1e-6)
        return p, t, np.where(ev_m)[0], (best_in - mu_s) / sd_s, (ev_pred - mu_s) / sd_s

    jobs = Parallel(n_jobs=3)(delayed(_run_outer)(p, t) for p in range(3) for t in range(3))
    oof = np.full(len(dev_df), np.nan, dtype=float)
    per_fold: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for p, t, ev_idx, in_sc, ev_sc in jobs:
        oof[ev_idx] = ev_sc
        per_fold[(p, t)] = (in_sc, ev_sc)
    return oof, per_fold


# ---------------------------------------------------------------------------
# 3. Regularized Simplex, Rank-Average & Hierarchical Family Stacking
# ---------------------------------------------------------------------------


def _fit_reg_simplex_weights(
    z_in: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    *,
    l2_uniform: float = 0.08,
    prior_w: np.ndarray | None = None,
) -> np.ndarray:
    """Optimize simplex weights with L2 shrinkage toward uniform/prior on within-person pairs."""
    n_m = z_in.shape[1]
    if n_m == 1:
        return np.ones(1)
    w0 = np.ones(n_m) / n_m if prior_w is None else prior_w.copy()
    ppl = df_tr["participant_id"].astype(str).to_numpy()
    diffs_list: list[np.ndarray] = []
    rng = np.random.default_rng(42)
    for pid in np.unique(ppl):
        m = (ppl == pid) & np.all(np.isfinite(z_in), axis=1)
        idx = np.where(m)[0]
        pos = idx[y_tr[idx] == 1]
        neg = idx[y_tr[idx] == 0]
        if len(pos) < 1 or len(neg) < 1:
            continue
        p_idx, n_idx = np.meshgrid(pos, neg, indexing="ij")
        d = z_in[p_idx.ravel()] - z_in[n_idx.ravel()]
        if len(d) > 80:
            d = d[rng.choice(len(d), size=80, replace=False)]
        diffs_list.append(d)
    if not diffs_list:
        return w0
    d_all = np.vstack(diffs_list)

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        e = np.exp(theta - theta.max())
        w = e / e.sum()
        margins = d_all @ w
        loss = float(np.mean(np.logaddexp(0.0, -margins))) + l2_uniform * float(np.sum((w - w0) ** 2))
        sig = 1.0 / (1.0 + np.exp(np.clip(margins, -30.0, 30.0)))
        gw = -(d_all.T @ sig) / len(d_all) + 2.0 * l2_uniform * (w - w0)
        gt = w * (gw - float(np.dot(w, gw)))
        return loss, gt

    res = minimize(_obj, np.log(np.maximum(w0, 1e-4)), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    e = np.exp(res.x - res.x.max())
    return e / e.sum()


def run_meta_stack(
    dev_df: pd.DataFrame,
    y: np.ndarray,
    model_names: list[str],
    per_fold_store: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]],
    gpu_oofs: dict[str, np.ndarray],
    refs: dict[str, dict[str, float]],
    *,
    l2_uniform: float = 0.08,
    prior_w: np.ndarray | None = None,
) -> dict[str, Any]:
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    oof_simplex = np.full(len(dev_df), np.nan)
    oof_equal = np.full(len(dev_df), np.nan)
    oof_rank_avg = np.full(len(dev_df), np.nan)
    weights_folds: list[np.ndarray] = []

    for p in range(3):
        for t in range(3):
            tr_m = (pf != p) & (tf != t)
            ev_m = (pf == p) & (tf == t)
            df_tr = dev_df.loc[tr_m].reset_index(drop=True)
            y_tr = y[tr_m]

            z_tr_cols, z_ev_cols, r_ev_cols = [], [], []
            for m_name in model_names:
                if m_name in per_fold_store:
                    in_s, ev_s = per_fold_store[m_name][(p, t)]
                else:
                    raw_s = gpu_oofs[m_name]
                    in_s, ev_s = raw_s[tr_m], raw_s[ev_m]
                mu = float(np.nanmean(in_s))
                sd = max(float(np.nanstd(in_s)), 1e-6)
                zt = np.nan_to_num((in_s - mu) / sd, nan=0.0)
                ze = np.nan_to_num((ev_s - mu) / sd, nan=0.0)
                z_tr_cols.append(zt)
                z_ev_cols.append(ze)
                # Strict fold-internal empirical CDF transform fitted on zt ONLY (Cold-Start!)
                sorted_tr = np.sort(zt)
                cdf_ev = np.searchsorted(sorted_tr, ze, side="right") / float(len(sorted_tr) + 1)
                r_ev_cols.append(cdf_ev - 0.5)

            z_tr = np.column_stack(z_tr_cols)
            z_ev = np.column_stack(z_ev_cols)
            r_ev = np.column_stack(r_ev_cols)
            w = _fit_reg_simplex_weights(z_tr, df_tr, y_tr, l2_uniform=l2_uniform, prior_w=prior_w)
            weights_folds.append(w)
            oof_simplex[ev_m] = z_ev @ w
            oof_equal[ev_m] = z_ev.mean(axis=1)
            oof_rank_avg[ev_m] = r_ev @ w

    w_mean = np.mean(weights_folds, axis=0)
    m_sx, _ = evaluate_score(dev_df, y, oof_simplex, refs=refs)
    m_eq, _ = evaluate_score(dev_df, y, oof_equal, refs=refs)
    m_rk, _ = evaluate_score(dev_df, y, oof_rank_avg, refs=refs)
    return {
        "models": model_names,
        "mean_weights": {m: round(float(w), 4) for m, w in zip(model_names, w_mean, strict=True)},
        "simplex_meta": m_sx,
        "equal_z_blend": m_eq,
        "cdf_rank_meta": m_rk,
    }


def build_family_oof(
    dev_df: pd.DataFrame,
    members: list[str],
    per_fold_store: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]],
    gpu_oofs: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]]:
    """Combine members inside one family with equal z-weights strictly inside each outer fold."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    oof = np.full(len(dev_df), np.nan)
    pf_out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for p in range(3):
        for t in range(3):
            tr_m = (pf != p) & (tf != t)
            ev_m = (pf == p) & (tf == t)
            tr_acc = np.zeros(int(tr_m.sum()), dtype=float)
            ev_acc = np.zeros(int(ev_m.sum()), dtype=float)
            for m_name in members:
                if m_name in per_fold_store:
                    in_s, ev_s = per_fold_store[m_name][(p, t)]
                else:
                    in_s, ev_s = gpu_oofs[m_name][tr_m], gpu_oofs[m_name][ev_m]
                mu = float(np.nanmean(in_s))
                sd = max(float(np.nanstd(in_s)), 1e-6)
                tr_acc += np.nan_to_num((in_s - mu) / sd, nan=0.0)
                ev_acc += np.nan_to_num((ev_s - mu) / sd, nan=0.0)
            tr_acc /= len(members)
            ev_acc /= len(members)
            oof[ev_m] = ev_acc
            pf_out[(p, t)] = (tr_acc, ev_acc)
    return oof, pf_out


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    table, aux = load_cached_tables(args.data)
    dev_df = table.loc[table["split"] == "dev"].reset_index(drop=True)
    y = stress_label(dev_df).to_numpy(int)
    blocks = build_rich_intraclip_blocks(dev_df)

    # Load ALL 5 Foundation Models with full 5-phase L2-hypersphere representation (strictly [-3, 10) s!)
    fm_phase5: dict[str, np.ndarray] = {}
    fm_delta: dict[str, np.ndarray] = {}
    if "reve_extra" in aux:
        re_df = dev_df[["trial_id"]].merge(aux["reve_extra"], on="trial_id", how="left", validate="1:1")
        c10 = [c for c in re_df.columns if c.startswith("reve_cs_vid10_")]
        cac = [c for c in re_df.columns if c.startswith("reve_ac2_")]
        if c10:
            fm_phase5["reve_cs10"] = _l2_rows(re_df[c10].to_numpy(np.float32))
        if cac:
            fm_phase5["reve_ac2_interior46"] = _l2_rows(re_df[cac].to_numpy(np.float32))

    joint_fm_parts: list[np.ndarray] = []
    for name in ("reve", "eegpt", "cbramod", "labram", "sjepa"):
        p_fm = args.data / f"fm_{name}.parquet"
        if not p_fm.is_file():
            continue
        df_fm = dev_df[["trial_id"]].merge(pd.read_parquet(p_fm), on="trial_id", how="left", validate="1:1")
        cr = [c for c in df_fm.columns if c.startswith(f"{name}_ref_")]
        ce = [c for c in df_fm.columns if c.startswith(f"{name}_early_")]
        cl = [c for c in df_fm.columns if c.startswith(f"{name}_late_")]
        if cr and ce and cl:
            zr = df_fm[cr].to_numpy(np.float32)
            ze = df_fm[ce].to_numpy(np.float32)
            zl = df_fm[cl].to_numpy(np.float32)
            # Clean intra-clip 3-phase L2-normalized [early, late, late-early] (no noisy ref padding!)
            v3 = np.hstack([_l2_rows(ze), _l2_rows(zl), _l2_rows(zl - ze)]).astype(np.float32)
            fm_phase5[f"{name}_v3"] = v3
            if name == "reve":
                # REVE also excels with 5-phase causal ref deltas (same_fit=0.5709!)
                p5 = np.hstack([_l2_rows(ze), _l2_rows(zl), _l2_rows(zl - ze), _l2_rows(ze - zr), _l2_rows(zl - zr)])
                fm_phase5["reve_p5"] = p5.astype(np.float32)
            fm_delta[f"{name}_delta"] = np.hstack([_l2_rows(ze - zr), _l2_rows(zl - zr), _l2_rows(zl - ze)]).astype(np.float32)
            joint_fm_parts.append(v3 / math.sqrt(3.0))
    if joint_fm_parts:
        fm_phase5["joint_5fm_v3"] = np.hstack(joint_fm_parts).astype(np.float32)

    # STRICTLY CLEAN [0, 10) s GPU OOFs ONLY (ZERO physio_jepa 15-s!)
    gpu_oofs: dict[str, np.ndarray] = {}
    for pq_name in ("jepa_preds.parquet", "study09_lora_mt_preds.parquet"):
        p_pr = args.data / pq_name
        if not p_pr.is_file():
            continue
        df_p = dev_df[["trial_id"]].merge(pd.read_parquet(p_pr), on="trial_id", how="left", validate="1:1")
        for col in ("eegnet_ens_stress", "eeg_conformer_ens_stress", "reve_mt_frozen_rank_ens_stress_va"):
            if col in df_p.columns:
                gpu_oofs[col] = df_p[col].to_numpy(float)

    g_ridge = [{"alpha": a} for a in (100.0, 500.0, 2000.0, 10000.0)]
    g_rank = [{"C": c} for c in (1e-4, 1e-3, 1e-2, 1e-1)]
    g_emo = [{"C": c} for c in (0.005, 0.02, 0.08, 0.3)]
    g_hgb = [{"max_depth": 3, "l2": 30.0, "min_leaf": 60}, {"max_depth": 4, "l2": 50.0, "min_leaf": 80}]
    g_rf = [{"max_depth": 4, "min_samples_leaf": 35}]

    # Reference baselines
    oof_ref284, pf_ref284 = run_r4_zstd_model(dev_df, blocks["tab_284"], None, y, "ridge_va", g_ridge)
    m_ref284, pmap_ref284 = evaluate_score(dev_df, y, oof_ref284)
    oof_refbody, pf_refbody = run_r4_zstd_model(dev_df, blocks["body_59"], None, y, "ridge_va", g_ridge)
    m_refbody, pmap_refbody = evaluate_score(dev_df, y, oof_refbody)
    refs: dict[str, dict[str, float]] = {"ridge_va_284": pmap_ref284, "ridge_va_body59": pmap_refbody}

    pf_arr = dev_df["person_fold"].to_numpy(int)
    tf_arr = dev_df["theme_fold"].to_numpy(int)
    if "eegnet_ens_stress" in gpu_oofs:
        b50 = np.full(len(dev_df), np.nan)
        for p in range(3):
            for t in range(3):
                ev_m, tr_m = (pf_arr == p) & (tf_arr == t), (pf_arr != p) & (tf_arr != t)
                s1, s2 = gpu_oofs["eegnet_ens_stress"], oof_refbody
                z1 = (s1[ev_m] - np.nanmean(s1[tr_m])) / max(float(np.nanstd(s1[tr_m])), 1e-6)
                z2 = (s2[ev_m] - np.nanmean(s2[tr_m])) / max(float(np.nanstd(s2[tr_m])), 1e-6)
                b50[ev_m] = 0.5 * z1 + 0.5 * z2
        m_prev, pmap_prev = evaluate_score(dev_df, y, b50, refs=refs)
        refs["prev_eegnet_body59"] = pmap_prev
        print(
            f"[REF] ridge_va_284={m_ref284['within_person_auc']['mean']:.4f} "
            f"(sf={m_ref284['same_fit_within_id_auc']['mean']:.4f}) | "
            f"eegnet+body59={m_prev['within_person_auc']['mean']:.4f}",
            flush=True,
        )

    base_results: dict[str, Any] = {"ridge_va_284": m_ref284, "ridge_va_body59": m_refbody}
    per_fold_store: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = {
        "ridge_va_284": pf_ref284,
        "ridge_va_body59": pf_refbody,
    }

    def _log_base(name: str, oof: np.ndarray, pf_d: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]) -> None:
        m, _ = evaluate_score(dev_df, y, oof, refs=refs)
        base_results[name] = m
        per_fold_store[name] = pf_d
        print(
            f"  [BASE] {name:34s} | wp={m['within_person_auc']['mean']:.4f} "
            f"sf={m['same_fit_within_id_auc']['mean']:.4f} f1={m['macro_f1_calibrated']:.4f} "
            f"vs284={m['paired_gains']['ridge_va_284']['delta']:+.4f}",
            flush=True,
        )

    # A. Clean Tabular, Peripheral, EEG & Cross-Modal Models (z-standardized folds!)
    tab_specs: list[tuple[str, np.ndarray, int | None, str, list[dict[str, Any]]]] = [
        ("eda_rich_multitask", blocks["eda_rich"], None, "ridge_multitask", g_ridge),
        ("eda_rich_rank", blocks["eda_rich"], None, "rank_linear", g_rank),
        ("eda_rich_hgb", blocks["eda_rich"], None, "hgb_va", g_hgb),
        ("body_rich_multitask", blocks["body_clean_rich"], None, "ridge_multitask", g_ridge),
        ("body_rich_rank", blocks["body_clean_rich"], None, "rank_linear", g_rank),
        ("body_rich_hgb", blocks["body_clean_rich"], None, "hgb_va", g_hgb),
        ("eeg_tc_rich_multitask", blocks["eeg_tc_rich"], None, "ridge_multitask", g_ridge),
        ("eeg_tc_rich_rank", blocks["eeg_tc_rich"], None, "rank_linear", g_rank),
        ("xmodal_multitask", blocks["xmodal_interact"], None, "ridge_multitask", g_ridge),
        ("xmodal_rank", blocks["xmodal_interact"], None, "rank_linear", g_rank),
        ("tab_284_multitask", blocks["tab_284"], None, "ridge_multitask", g_ridge),
        ("tab_284_rank", blocks["tab_284"], 96, "rank_linear", g_rank),
        ("tab_284_prior_emo_risk", blocks["tab_284"], 64, "prior_emotion_risk", g_emo),
    ]
    for name, x_m, pk, kind, grid in tab_specs:
        oof, pf_d = run_r4_zstd_model(dev_df, x_m, pk, y, kind, grid)
        _log_base(name, oof, pf_d)

    # Dual RBF kernel on rich body & xmodal interactions
    for name, blk in (("body_rich_rbf_krr", blocks["body_clean_rich"]), ("xmodal_rbf_krr", blocks["xmodal_interact"])):
        oof, pf_d = run_r4_dual_kernel(dev_df, blk, y, kernel="rbf", standardize_cols=True)
        _log_base(name, oof, pf_d)

    # B. Full-Rank Primal Linear & Nystrom-RBF Kernel Ridge over ALL 5 Foundation Models ([-3, 10) s!)
    for fm_name, x_fm in fm_phase5.items():
        oof_l, pf_l = run_r4_dual_kernel(dev_df, x_fm, y, kernel="linear")
        _log_base(f"{fm_name}_lin", oof_l, pf_l)
        if fm_name in ("reve_cs10", "reve_p5", "reve_v3", "eegpt_v3", "cbramod_v3", "joint_5fm_v3"):
            oof_r, pf_r = run_r4_dual_kernel(dev_df, x_fm, y, kernel="rbf", nystrom_comp=1200)
            _log_base(f"{fm_name}_rbf", oof_r, pf_r)

    # C. Within-Person Ranking + RF on FM Representations (orthogonal objective!)
    for fm_name in ("reve_delta", "eegpt_delta", "cbramod_delta", "labram_delta"):
        if fm_name in fm_delta:
            oof_rk, pf_rk = run_r4_zstd_model(dev_df, fm_delta[fm_name], 128, y, "rank_linear", g_rank)
            _log_base(f"{fm_name}_rank128", oof_rk, pf_rk)
            if fm_name in ("reve_delta", "eegpt_delta"):
                oof_rf, pf_rf = run_r4_zstd_model(dev_df, fm_delta[fm_name], 64, y, "rf", g_rf)
                _log_base(f"{fm_name}_rf", oof_rf, pf_rf)

    # D. Build 5 Clean Orthogonal Family Super-Learners (100% strictly [-3, 10) s!)
    family_defs: dict[str, list[str]] = {
        "fam_peripheral": [
            "eda_rich_multitask",
            "eda_rich_rank",
            "eda_rich_hgb",
            "body_rich_multitask",
            "body_rich_rank",
            "body_rich_hgb",
            "body_rich_rbf_krr",
        ],
        "fam_tab_eeg_xmodal": [
            "eeg_tc_rich_multitask",
            "xmodal_multitask",
            "xmodal_rank",
            "xmodal_rbf_krr",
            "tab_284_multitask",
            "tab_284_rank",
            "tab_284_prior_emo_risk",
        ],
        "fam_fm_linear_rank": [
            m
            for m in (
                "reve_cs10_lin",
                "reve_p5_lin",
                "reve_v3_lin",
                "reve_ac2_interior46_lin",
                "eegpt_v3_lin",
                "cbramod_v3_lin",
                "labram_v3_lin",
                "sjepa_v3_lin",
                "joint_5fm_v3_lin",
                "reve_delta_rank128",
                "eegpt_delta_rank128",
                "cbramod_delta_rank128",
                "labram_delta_rank128",
            )
            if m in per_fold_store
        ],
        "fam_fm_nonlinear": [
            m
            for m in (
                "reve_cs10_rbf",
                "reve_p5_rbf",
                "reve_v3_rbf",
                "eegpt_v3_rbf",
                "cbramod_v3_rbf",
                "joint_5fm_v3_rbf",
                "reve_delta_rf",
                "eegpt_delta_rf",
            )
            if m in per_fold_store
        ],
        "fam_raw_eeg_deep_clean10s": [
            m
            for m in ("eegnet_ens_stress", "eeg_conformer_ens_stress", "reve_mt_frozen_rank_ens_stress_va")
            if m in gpu_oofs
        ],
    }
    for fname, members in family_defs.items():
        if not members:
            continue
        f_oof, f_pf = build_family_oof(dev_df, members, per_fold_store, gpu_oofs)
        _log_base(fname, f_oof, f_pf)

    # E. Meta-Ensembles (ALL 100% STRICTLY CLEAN [-3, 10) s, ZERO PhysioJEPA 15-s!)
    meta_specs: dict[str, tuple[list[str], float]] = {
        "clean_cpu_plus_5fm_hierarchical": (
            ["fam_peripheral", "fam_tab_eeg_xmodal", "fam_fm_linear_rank", "fam_fm_nonlinear"],
            0.05,
        ),
        "clean_all5_families_hierarchical": (
            [
                "fam_peripheral",
                "fam_tab_eeg_xmodal",
                "fam_fm_linear_rank",
                "fam_fm_nonlinear",
                "fam_raw_eeg_deep_clean10s",
            ],
            0.05,
        ),
        "clean_all5_families_reg015": (
            [
                "fam_peripheral",
                "fam_tab_eeg_xmodal",
                "fam_fm_linear_rank",
                "fam_fm_nonlinear",
                "fam_raw_eeg_deep_clean10s",
            ],
            0.15,
        ),
        "clean_top_specialists_flat": (
            [
                m
                for m in (
                    "eegnet_ens_stress",
                    "eeg_conformer_ens_stress",
                    "reve_mt_frozen_rank_ens_stress_va",
                    "joint_5fm_v3_lin",
                    "joint_5fm_v3_rbf",
                    "reve_cs10_lin",
                    "reve_cs10_rbf",
                    "reve_p5_lin",
                    "reve_p5_rbf",
                    "eegpt_v3_lin",
                    "eegpt_v3_rbf",
                    "cbramod_v3_lin",
                    "cbramod_v3_rbf",
                    "reve_delta_rank128",
                    "eegpt_delta_rank128",
                    "eda_rich_multitask",
                    "eda_rich_rank",
                    "body_rich_multitask",
                    "body_rich_rbf_krr",
                    "xmodal_multitask",
                    "xmodal_rank",
                    "xmodal_rbf_krr",
                    "tab_284_rank",
                    "tab_284_prior_emo_risk",
                )
                if m in per_fold_store or m in gpu_oofs
            ],
            0.12,
        ),
    }

    meta_results: dict[str, Any] = {}
    for m_name, (members, l2_u) in meta_specs.items():
        res = run_meta_stack(dev_df, y, members, per_fold_store, gpu_oofs, refs, l2_uniform=l2_u)
        meta_results[m_name] = res
        sx, eq, rk = res["simplex_meta"], res["equal_z_blend"], res["cdf_rank_meta"]
        print(
            f"  [ENS] {m_name:34s} | sx={sx['within_person_auc']['mean']:.4f} "
            f"(sf={sx['same_fit_within_id_auc']['mean']:.4f}, f1={sx['macro_f1_calibrated']:.4f}, "
            f"vs284={sx['paired_gains']['ridge_va_284']['delta']:+.4f}) | "
            f"eq={eq['within_person_auc']['mean']:.4f} | rk={rk['within_person_auc']['mean']:.4f}",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "study": "study12_hillclimb_cpu_r2_strict_clean_10s",
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "dev_n_trials": int(len(dev_df)),
        "dev_n_people": int(dev_df["participant_id"].nunique()),
        "window_policy": "strict_[-3,10)s_only_zero_15s_physiojepa",
        "base_models": base_results,
        "meta_ensembles": meta_results,
    }
    out_path = args.out / "hillclimb_cpu_r2.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
