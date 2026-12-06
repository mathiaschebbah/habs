"""Deep-learning multimodal fusion, non-linear probing, and emotion coupling baseline (CPU).

Runs in parallel CI stages on the canonical audited HABS development split
(``habs-ssl-2026-11-24-b``, 12,693 trials, 228 IDs, 66 themes) under strict
double-unseen Cold-Start R4 (3x3 ID x theme outer CV, 2x2 blocked inner CV)
using strictly intra-clip ``[0, 10) s`` physiological features (284 tabular
variables, 59 body variables, 225 handcrafted EEG variables; zero ``[10, 12) s``
post-clip variables):

- ``fm_probes_clean``: Linear (Ridge V&A, LogReg) and non-linear (RF, XGBoost,
  MLP) probes on all 5 frozen EEG foundation models (S-JEPA, CBraMod, LaBraM,
  EEGPT, REVE-base, plus Study-09 strict Cold-Start REVE ``[0, 10) s``) and
  frozen PhysioJEPA, with AUC-ROC, calibrated Macro-F1, and paired bootstrap
  deltas against clean 284-feature Ridge V&A and 225-feature handcrafted EEG.
- ``oof_score_fusion``: Two-stage multimodal fusion injecting strictly OOF deep
  EEG outputs (probabilities/logits/VA scores from EEGNet, EEGConformer, REVE,
  REVE LoRA, EEGPT, CBraMod, LaBraM, PhysioJEPA, and an all-deep ensemble)
  alongside clean 59-feature body or 284-feature multimodal features into
  Ridge V&A, LogReg, Random Forest, XGBoost, and MLP meta-classifiers.
- ``embedding_fusion_nonlinear``: Representation-level fusion concatenating
  fold-isolated PCA-compressed frozen embeddings (REVE Cold-Start 10s, EEGPT,
  CBraMod, LaBraM, PhysioJEPA) with clean 59-feature body or 284-feature
  multimodal features inside Ridge V&A, Random Forest, XGBoost, and MLP.
- ``baseline_emotion_coupling``: Handcrafted 7-emotion physiological coupling
  baseline (equal-N unbiased Linear CKA minus trial-permuted null, OOF
  cross-modal Ridge R^2 across 6 modality pairs, and R4 Cold-Start 7-class
  emotion classification Macro-F1 and per-emotion OvR AUC).
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from habs_stress.protocol import inner_blocked_folds
from habs_stress.pub_revision import (
    DRAWS,
    MIN_EACH,
    _preprocess_fit_transform,
    build_s07_feature_df,
    load_cached_tables,
    split_post_columns,
    stress_label,
)

MAJOR_EMOTIONS = (
    "fear",
    "disgust",
    "anger",
    "sadness",
    "joy",
    "relaxation",
    "neutral",
)

FM_NAMES = ("sjepa", "cbramod", "labram", "eegpt", "reve")


# ---------------------------------------------------------------------------
# Metrics, paired bootstrap, and fold-isolated fitting primitives
# ---------------------------------------------------------------------------


def _within_person_auc_map(
    people: np.ndarray, y: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    out: dict[str, float] = {}
    for pid in np.unique(people):
        m = (people == pid) & np.isfinite(scores)
        if not m.any():
            continue
        yi = y[m]
        if yi.sum() >= MIN_EACH and (1 - yi).sum() >= MIN_EACH:
            out[str(pid)] = float(roc_auc_score(yi, scores[m]))
    return out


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


def _paired_gain_ci(
    map_a: dict[str, float],
    map_b: dict[str, float],
    draws: int = DRAWS,
    seed: int = 7,
) -> dict[str, Any]:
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


def _boot_person_cluster_metric(
    people: np.ndarray,
    y: np.ndarray,
    arr: np.ndarray,
    metric_fn: Any,
    draws: int = 800,
    seed: int = 1,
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
    qs = np.unique(np.quantile(sv, np.linspace(0.05, 0.95, 45)))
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
    refs: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    pmap = _within_person_auc_map(people, y, scores)
    vals = np.array(list(pmap.values()), dtype=float)
    valid = np.isfinite(scores)
    yv, pc = y[valid], preds_cal[valid].astype(int)
    res: dict[str, Any] = {
        "within_person_auc": _boot_ci_1d(vals, draws=DRAWS, seed=0),
        "pooled_auc": _boot_person_cluster_metric(
            people, y, scores, roc_auc_score, draws=800, seed=1
        ),
        "macro_f1_calibrated": _boot_person_cluster_metric(
            people,
            y,
            preds_cal.astype(float),
            lambda yt, yp: f1_score(yt, yp.astype(int), average="macro", zero_division=0),
            draws=800,
            seed=2,
        ),
        "balanced_accuracy": round(float(balanced_accuracy_score(yv, pc)), 4)
        if len(yv) and len(np.unique(yv)) >= 2
        else None,
    }
    if refs:
        res["paired_gains"] = {
            rname: _paired_gain_ci(pmap, rmap) for rname, rmap in refs.items()
        }
    return res, pmap


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    n = len(y)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg)).astype(np.float32)


def _fit_score_prepared(
    family: str,
    params: dict[str, Any],
    zt: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    ze: np.ndarray,
) -> np.ndarray:
    if family == "logreg":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(
                C=float(params["C"]),
                class_weight="balanced",
                max_iter=400,
                random_state=0,
            ).fit(zt, y_tr)
        return clf.decision_function(ze).astype(float)

    if family == "ridge_va":
        alpha = float(params["alpha"])
        ppl = df_tr["participant_id"]
        yv = (
            df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")
        ).to_numpy(float)
        ya = (
            df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")
        ).to_numpy(float)
        xm = zt.mean(axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(zt - xm, full_matrices=False)
        shrink = s / (s * s + alpha)
        cv = vt.T @ (shrink * (u.T @ (yv - yv.mean())))
        ca = vt.T @ (shrink * (u.T @ (ya - ya.mean())))
        pv_tr = yv.mean() + (zt - xm) @ cv
        pa_tr = ya.mean() + (zt - xm) @ ca
        sd_v = max(float(np.std(pv_tr)), 1e-6)
        sd_a = max(float(np.std(pa_tr)), 1e-6)
        pv = yv.mean() + (ze - xm) @ cv
        pa = ya.mean() + (ze - xm) @ ca
        return (pa / sd_a - pv / sd_v).astype(float)

    if family == "rf":
        clf = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth", 5),
            min_samples_leaf=int(params.get("min_samples_leaf", 30)),
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced_subsample",
            random_state=0,
            n_jobs=1,
        ).fit(zt, y_tr)
        return clf.predict_proba(ze)[:, 1].astype(float)

    if family == "xgb":
        n_pos = max(int((y_tr == 1).sum()), 1)
        n_neg = max(int((y_tr == 0).sum()), 1)
        clf = XGBClassifier(
            n_estimators=int(params.get("n_estimators", 140)),
            max_depth=int(params.get("max_depth", 3)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            reg_lambda=float(params.get("reg_lambda", 20.0)),
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=float(params.get("min_child_weight", 30.0)),
            scale_pos_weight=float(n_neg / n_pos),
            tree_method="hist",
            eval_metric="logloss",
            random_state=0,
            n_jobs=1,
        ).fit(zt, y_tr)
        return clf.predict_proba(ze)[:, 1].astype(float)

    if family == "mlp":
        mlp = MLPClassifier(
            hidden_layer_sizes=tuple(params.get("hidden_layer_sizes", (64, 32))),
            alpha=float(params.get("alpha", 5.0)),
            max_iter=120,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if "sample_weight" in inspect.signature(mlp.fit).parameters:
                mlp.fit(zt, y_tr, sample_weight=_balanced_weights(y_tr))
            else:
                mlp.fit(zt, y_tr)
        return np.clip(mlp.predict_proba(ze)[:, 1].astype(float), 1e-6, 1.0 - 1e-6)

    raise ValueError(f"Unknown family: {family}")


def _prep_blocks(
    blocks_tr: list[tuple[np.ndarray, int | None]],
    blocks_ev: list[tuple[np.ndarray, int | None]],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit separate fold-isolated preprocessing/PCA per feature block, then concatenate."""
    zt_parts, ze_parts = [], []
    for (xtr, mp), (xev, _) in zip(blocks_tr, blocks_ev, strict=True):
        zt, ze = _preprocess_fit_transform(xtr, xev, max_pca=mp)
        zt_parts.append(zt)
        ze_parts.append(ze)
    return np.hstack(zt_parts), np.hstack(ze_parts)


def _run_one_fold_blocks(
    p: int,
    t: int,
    dev_df: pd.DataFrame,
    blocks: list[tuple[np.ndarray, int | None]],
    y: np.ndarray,
    family: str,
    param_grid: list[dict[str, Any]],
    inner_k: int = 2,
) -> dict[str, Any]:
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    ev_m = (pf == p) & (tf == t)
    tr_m = (pf != p) & (tf != t)
    df_tr = dev_df.iloc[tr_m].reset_index(drop=True)
    y_tr = y[tr_m]

    ipf, itf = inner_blocked_folds(df_tr, k=inner_k, salt=f"inner-df-{p}-{t}")
    inner_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    tr_blocks = [(arr[tr_m], mp) for arr, mp in blocks]
    ev_blocks = [(arr[ev_m], mp) for arr, mp in blocks]

    for ip in range(inner_k):
        for it in range(inner_k):
            iev = (ipf == ip) & (itf == it)
            itr = (ipf != ip) & (itf != it)
            if iev.sum() == 0 or itr.sum() < 15 or len(np.unique(y_tr[itr])) < 2:
                continue
            zt, ze = _prep_blocks(
                [(arr[itr], mp) for arr, mp in tr_blocks],
                [(arr[iev], mp) for arr, mp in tr_blocks],
            )
            inner_cache[(ip, it)] = (itr, iev, zt, ze)

    inner_scores = [np.full(len(df_tr), np.nan, dtype=float) for _ in param_grid]
    for ci, cfg in enumerate(param_grid):
        for (_ip, _it), (itr, iev, zt, ze) in inner_cache.items():
            inner_scores[ci][iev] = _fit_score_prepared(
                family, cfg, zt, df_tr.iloc[itr].reset_index(drop=True), y_tr[itr], ze
            )

    ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
    best_ci, best_auc = 0, -1.0
    for ci, sc in enumerate(inner_scores):
        pmap = _within_person_auc_map(ppl_tr, y_tr, sc)
        val = float(np.mean(list(pmap.values()))) if pmap else 0.5
        if val > best_auc:
            best_auc = val
            best_ci = ci

    best_cfg = param_grid[best_ci]
    thr = _best_macro_f1_threshold(y_tr, inner_scores[best_ci])
    zt_f, ze_f = _prep_blocks(tr_blocks, ev_blocks)
    sc_ev = _fit_score_prepared(family, best_cfg, zt_f, df_tr, y_tr, ze_f)
    return {
        "ev_idx": np.where(ev_m)[0],
        "sc_ev": sc_ev,
        "pred_cal_ev": (sc_ev >= thr).astype(int),
        "best_cfg": best_cfg,
    }


def run_r4_blocks(
    dev_df: pd.DataFrame,
    blocks: list[tuple[np.ndarray, int | None]],
    y: np.ndarray,
    family: str,
    param_grid: list[dict[str, Any]],
    refs: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, float]]:
    n = len(dev_df)
    ppl = dev_df["participant_id"].astype(str).to_numpy()
    folds = [(p, t) for p in range(3) for t in range(3)]
    outs = Parallel(n_jobs=-1)(
        delayed(_run_one_fold_blocks)(p, t, dev_df, blocks, y, family, param_grid)
        for p, t in folds
    )
    oof_sc = np.full(n, np.nan, dtype=float)
    oof_cal = np.zeros(n, dtype=int)
    for fo in outs:
        oof_sc[fo["ev_idx"]] = fo["sc_ev"]
        oof_cal[fo["ev_idx"]] = fo["pred_cal_ev"]
    metrics, pmap = evaluate_oof(ppl, y, oof_sc, oof_cal, refs=refs)
    return metrics, oof_sc, pmap


def _stage1_leakfree_two_stage_fold(
    p: int,
    t: int,
    dev_df: pd.DataFrame,
    x_deep: np.ndarray,
    deep_pca: int | None,
    x_tab: np.ndarray,
    tab_pca: int | None,
    y: np.ndarray,
    meta_family: str,
    meta_grid: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strictly nested two-stage fusion: Stage-1 deep OOF predictions generated INSIDE outer train fold."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    ev_m = (pf == p) & (tf == t)
    tr_m = (pf != p) & (tf != t)
    df_tr = dev_df.iloc[tr_m].reset_index(drop=True)
    y_tr = y[tr_m]
    xd_tr, xd_ev = x_deep[tr_m], x_deep[ev_m]
    xt_tr, xt_ev = x_tab[tr_m], x_tab[ev_m]

    # Stage 1: generate strictly leak-free inner OOF deep scores (LogReg prob + Ridge V&A score)
    ipf, itf = inner_blocked_folds(df_tr, k=3, salt=f"s1-{p}-{t}")
    s1_tr = np.full((len(df_tr), 2), np.nan, dtype=np.float32)
    for ip in range(3):
        for it in range(3):
            iev = (ipf == ip) & (itf == it)
            itr = (ipf != ip) & (itf != it)
            if iev.sum() == 0 or itr.sum() < 20 or len(np.unique(y_tr[itr])) < 2:
                continue
            zd_t, zd_e = _preprocess_fit_transform(xd_tr[itr], xd_tr[iev], max_pca=deep_pca)
            df_it = df_tr.iloc[itr].reset_index(drop=True)
            s1_tr[iev, 0] = _fit_score_prepared("logreg", {"C": 0.01}, zd_t, df_it, y_tr[itr], zd_e)
            s1_tr[iev, 1] = _fit_score_prepared(
                "ridge_va", {"alpha": 1000.0}, zd_t, df_it, y_tr[itr], zd_e
            )

    # Fit Stage 1 on full outer training fold to score ev
    zd_f, zd_ev_f = _preprocess_fit_transform(xd_tr, xd_ev, max_pca=deep_pca)
    s1_ev = np.column_stack(
        [
            _fit_score_prepared("logreg", {"C": 0.01}, zd_f, df_tr, y_tr, zd_ev_f),
            _fit_score_prepared("ridge_va", {"alpha": 1000.0}, zd_f, df_tr, y_tr, zd_ev_f),
        ]
    ).astype(np.float32)

    # Stage 2: fit meta_family on [s1_scores, x_tab] using 2x2 inner CV
    ipf2, itf2 = inner_blocked_folds(df_tr, k=2, salt=f"s2-{p}-{t}")
    inner_cache = {}
    for ip in range(2):
        for it in range(2):
            iev = (ipf2 == ip) & (itf2 == it)
            itr = (ipf2 != ip) & (itf2 != it)
            if iev.sum() == 0 or itr.sum() < 15 or len(np.unique(y_tr[itr])) < 2:
                continue
            zt, ze = _prep_blocks(
                [(s1_tr[itr], None), (xt_tr[itr], tab_pca)],
                [(s1_tr[iev], None), (xt_tr[iev], tab_pca)],
            )
            inner_cache[(ip, it)] = (itr, iev, zt, ze)

    inner_sc = [np.full(len(df_tr), np.nan, dtype=float) for _ in meta_grid]
    for ci, cfg in enumerate(meta_grid):
        for (_ip, _it), (itr, iev, zt, ze) in inner_cache.items():
            inner_sc[ci][iev] = _fit_score_prepared(
                meta_family, cfg, zt, df_tr.iloc[itr].reset_index(drop=True), y_tr[itr], ze
            )

    ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
    best_ci, best_auc = 0, -1.0
    for ci, sc in enumerate(inner_sc):
        pmap = _within_person_auc_map(ppl_tr, y_tr, sc)
        val = float(np.mean(list(pmap.values()))) if pmap else 0.5
        if val > best_auc:
            best_auc = val
            best_ci = ci
    thr = _best_macro_f1_threshold(y_tr, inner_sc[best_ci])
    zt_f, ze_f = _prep_blocks([(s1_tr, None), (xt_tr, tab_pca)], [(s1_ev, None), (xt_ev, tab_pca)])
    sc_ev = _fit_score_prepared(meta_family, meta_grid[best_ci], zt_f, df_tr, y_tr, ze_f)
    return {
        "ev_idx": np.where(ev_m)[0],
        "sc_ev": sc_ev,
        "pred_cal_ev": (sc_ev >= thr).astype(int),
    }


def run_two_stage_fm_fusion(
    dev_df: pd.DataFrame,
    x_deep: np.ndarray,
    deep_pca: int | None,
    x_tab: np.ndarray,
    tab_pca: int | None,
    y: np.ndarray,
    meta_family: str,
    meta_grid: list[dict[str, Any]],
    refs: dict[str, dict[str, float]],
) -> dict[str, Any]:
    n = len(dev_df)
    ppl = dev_df["participant_id"].astype(str).to_numpy()
    folds = [(p, t) for p in range(3) for t in range(3)]
    outs = Parallel(n_jobs=-1)(
        delayed(_stage1_leakfree_two_stage_fold)(
            p, t, dev_df, x_deep, deep_pca, x_tab, tab_pca, y, meta_family, meta_grid
        )
        for p, t in folds
    )
    oof_sc = np.full(n, np.nan, dtype=float)
    oof_cal = np.zeros(n, dtype=int)
    for fo in outs:
        oof_sc[fo["ev_idx"]] = fo["sc_ev"]
        oof_cal[fo["ev_idx"]] = fo["pred_cal_ev"]
    metrics, _ = evaluate_oof(ppl, y, oof_sc, oof_cal, refs=refs)
    return metrics


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def load_dev_bundle(data_dir: Path) -> dict[str, Any]:
    table, aux = load_cached_tables(data_dir)
    dev_df = table.loc[table["split"] == "dev"].reset_index(drop=True)
    y = stress_label(dev_df).to_numpy(int)

    s07_all = build_s07_feature_df(dev_df)
    cols_284, _ = split_post_columns(list(s07_all.columns))
    cols_body59 = [c for c in cols_284 if c.startswith(("ecg_", "sc_", "resp_"))]
    cols_eeg225 = [c for c in cols_284 if c.startswith("eeg_")]

    x_284 = s07_all[cols_284].to_numpy(np.float32)
    x_body59 = s07_all[cols_body59].to_numpy(np.float32)
    x_eeg225 = s07_all[cols_eeg225].to_numpy(np.float32)

    bundle: dict[str, Any] = {
        "full_table": table,
        "dev_df": dev_df,
        "y": y,
        "cols_284": cols_284,
        "cols_body59": cols_body59,
        "cols_eeg225": cols_eeg225,
        "x_284": x_284,
        "x_body59": x_body59,
        "x_eeg225": x_eeg225,
        "fm_vid": {},
        "fm_delta": {},
        "deep_preds": {},
    }

    # Study-09 strict Cold-Start REVE [0, 10) s
    if "reve_extra" in aux:
        re_df = dev_df[["trial_id"]].merge(
            aux["reve_extra"], on="trial_id", how="left", validate="1:1"
        )
        c10 = [c for c in re_df.columns if c.startswith("reve_cs_vid10_")]
        if c10:
            bundle["fm_vid"]["reve_cs10"] = re_df[c10].to_numpy(np.float32)

    # Study-08 5 pretrained EEG FMs
    for name in FM_NAMES:
        p = data_dir / f"fm_{name}.parquet"
        if not p.is_file():
            continue
        df_fm = dev_df[["trial_id"]].merge(
            pd.read_parquet(p), on="trial_id", how="left", validate="1:1"
        )
        cr = [c for c in df_fm.columns if c.startswith(f"{name}_ref_")]
        ce = [c for c in df_fm.columns if c.startswith(f"{name}_early_")]
        cl = [c for c in df_fm.columns if c.startswith(f"{name}_late_")]
        if cr and ce and cl:
            zr = df_fm[cr].to_numpy(np.float32)
            ze = df_fm[ce].to_numpy(np.float32)
            zl = df_fm[cl].to_numpy(np.float32)
            bundle["fm_vid"][name] = np.hstack([ze, zl, zl - ze]).astype(np.float32)
            bundle["fm_delta"][name] = np.hstack([ze - zr, zl - zr, zl - ze]).astype(np.float32)

    # PhysioJEPA frozen embeddings
    p_jepa = data_dir / "jepa_embeddings.parquet"
    if p_jepa.is_file():
        df_j = dev_df[["trial_id"]].merge(
            pd.read_parquet(p_jepa), on="trial_id", how="left", validate="1:1"
        )
        zr = df_j[[c for c in df_j if c.startswith("jepa_z_ref_")]].to_numpy(np.float32)
        ze = df_j[[c for c in df_j if c.startswith("jepa_z_early_")]].to_numpy(np.float32)
        zl = df_j[[c for c in df_j if c.startswith("jepa_z_late_")]].to_numpy(np.float32)
        if zr.shape[1] > 0:
            bundle["fm_vid"]["physio_jepa"] = np.hstack([ze, zl, zl - ze]).astype(np.float32)
            bundle["fm_delta"]["physio_jepa"] = np.hstack(
                [ze - zr, zl - zr, zl - ze]
            ).astype(np.float32)

    # OOF deep predictions from GPU Study 08 & Study 09
    for pq_name in ("jepa_preds.parquet", "study09_lora_mt_preds.parquet"):
        p_pr = data_dir / pq_name
        if not p_pr.is_file():
            continue
        df_p = dev_df[["trial_id"]].merge(
            pd.read_parquet(p_pr), on="trial_id", how="left", validate="1:1"
        )
        for c in df_p.columns:
            if c == "trial_id":
                continue
            bundle["deep_preds"][c] = df_p[c].to_numpy(np.float32)

    return bundle


# ---------------------------------------------------------------------------
# Standard hyperparameter grids (aligned with aurelien_audit.py)
# ---------------------------------------------------------------------------

GRID_RIDGE = [{"alpha": a} for a in (100.0, 500.0, 2000.0, 10000.0)]
GRID_LOGREG = [{"C": c} for c in (1e-4, 1e-3, 1e-2, 1e-1)]
GRID_RF = [
    {"n_estimators": 150, "max_depth": 3, "min_samples_leaf": 30},
    {"n_estimators": 150, "max_depth": 6, "min_samples_leaf": 35},
]
GRID_XGB = [
    {"n_estimators": 110, "max_depth": 2, "learning_rate": 0.03, "reg_lambda": 20.0, "min_child_weight": 30.0},
    {"n_estimators": 130, "max_depth": 3, "learning_rate": 0.03, "reg_lambda": 30.0, "min_child_weight": 30.0},
]
GRID_MLP = [
    {"hidden_layer_sizes": (64, 32), "alpha": 3.0},
    {"hidden_layer_sizes": (32,), "alpha": 10.0},
]


def compute_references(bundle: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, float]], dict[str, np.ndarray]]:
    dev_df, y = bundle["dev_df"], bundle["y"]
    ref_metrics, ref_maps, ref_scores = {}, {}, {}
    for name, arr in (
        ("ridge_va_284", bundle["x_284"]),
        ("ridge_va_body59", bundle["x_body59"]),
        ("ridge_va_eeg225", bundle["x_eeg225"]),
    ):
        m, sc, pmap = run_r4_blocks(dev_df, [(arr, None)], y, "ridge_va", GRID_RIDGE)
        ref_metrics[name] = m
        ref_maps[name] = pmap
        ref_scores[name] = sc
        print(
            f"[REF] {name}: wp_auc={m['within_person_auc']['mean']} "
            f"macro_f1={m['macro_f1_calibrated']['value']}",
            flush=True,
        )
    return ref_metrics, ref_maps, ref_scores


# ---------------------------------------------------------------------------
# Stage 1: Clean [0, 10) s Cold-Start R4 linear & non-linear probes on FMs
# ---------------------------------------------------------------------------


def run_stage_fm_probes(bundle: dict[str, Any]) -> dict[str, Any]:
    dev_df, y = bundle["dev_df"], bundle["y"]
    ref_metrics, ref_maps, _ = compute_references(bundle)
    out: dict[str, Any] = {"references": ref_metrics, "frozen_probes": {}}

    probe_specs = [
        ("reve_cs10", "vid", 64),
        ("reve", "vid", 64),
        ("reve", "delta", 64),
        ("eegpt", "vid", 64),
        ("eegpt", "delta", 64),
        ("cbramod", "vid", 64),
        ("labram", "vid", 64),
        ("sjepa", "vid", 64),
        ("physio_jepa", "vid", 64),
        ("physio_jepa", "delta", 64),
    ]

    for name, kind, pca_k in probe_specs:
        src = bundle["fm_vid"] if kind == "vid" else bundle["fm_delta"]
        if name not in src:
            continue
        x_fm = src[name]
        key = f"{name}_{kind}"
        entry: dict[str, Any] = {"n_raw_dims": int(x_fm.shape[1]), "pca_k": pca_k}
        for fam, grid in (
            ("ridge_va", GRID_RIDGE),
            ("logreg", GRID_LOGREG),
            ("rf", GRID_RF),
            ("xgb", GRID_XGB),
            ("mlp", GRID_MLP),
        ):
            m, _, _ = run_r4_blocks(dev_df, [(x_fm, pca_k)], y, fam, grid, refs=ref_maps)
            entry[fam] = m
            print(
                f"  [FM Probe] {key:18s} | {fam:8s} -> auc={m['within_person_auc']['mean']} "
                f"f1={m['macro_f1_calibrated']['value']} "
                f"vs284={m['paired_gains']['ridge_va_284']['delta']}",
                flush=True,
            )
        out["frozen_probes"][key] = entry
    return out


# ---------------------------------------------------------------------------
# Stage 2: OOF Deep-Output Fusion into Tabular & MLP Classifiers
# ---------------------------------------------------------------------------


def run_stage_oof_score_fusion(
    bundle: dict[str, Any], *, families: tuple[str, ...] = ("ridge_va", "logreg", "mlp")
) -> dict[str, Any]:
    dev_df, y = bundle["dev_df"], bundle["y"]
    ref_metrics, ref_maps, ref_scores = compute_references(bundle)
    dp = bundle["deep_preds"]
    ppl = dev_df["participant_id"].astype(str).to_numpy()
    fam_grids = {
        "ridge_va": GRID_RIDGE,
        "logreg": GRID_LOGREG,
        "rf": GRID_RF,
        "xgb": GRID_XGB,
        "mlp": GRID_MLP,
    }
    include_standalone = "ridge_va" in families

    out: dict[str, Any] = {
        "references": ref_metrics,
        "families": list(families),
        "standalone_gpu_deep_oof": {},
        "gpu_oof_plus_body59": {},
        "gpu_oof_plus_full284": {},
        "gpu_oof_fixed_blend": {},
        "two_stage_fm_score_plus_body59": {},
        "two_stage_fm_score_plus_full284": {},
    }

    gpu_groups: dict[str, list[str]] = {
        "eegnet": ["eegnet_ens_stress", "eegnet_ens_stress_va"],
        "eeg_conformer": ["eeg_conformer_ens_stress", "eeg_conformer_ens_stress_va"],
        "multimodal_conformer_scratch": [
            "multimodal_conformer_scratch_ens_stress",
            "multimodal_conformer_scratch_ens_stress_va",
        ],
        "physio_jepa_frozen": [
            "physio_jepa_frozen_ens_stress",
            "physio_jepa_frozen_ens_stress_va",
        ],
        "physio_jepa_ft": ["physio_jepa_ft_ens_stress", "physio_jepa_ft_ens_stress_va"],
        "reve_mt_frozen_rank": [
            "reve_mt_frozen_rank_ens_stress",
            "reve_mt_frozen_rank_ens_stress_va",
            "reve_mt_frozen_rank_ens_valence",
            "reve_mt_frozen_rank_ens_arousal",
        ],
        "reve_mt_lora_rank": [
            "reve_mt_lora_rank_ens_stress",
            "reve_mt_lora_rank_ens_stress_va",
            "reve_mt_lora_rank_ens_valence",
            "reve_mt_lora_rank_ens_arousal",
        ],
    }

    available_deep_cols: list[str] = []
    for gname, cols in gpu_groups.items():
        present = [c for c in cols if c in dp]
        if not present:
            continue
        available_deep_cols.extend(present)
        if include_standalone:
            for col in present[:2]:
                sc = dp[col].astype(float)
                pf = dev_df["person_fold"].to_numpy(int)
                tf = dev_df["theme_fold"].to_numpy(int)
                pred_cal = np.zeros(len(dev_df), dtype=int)
                for p in range(3):
                    for t in range(3):
                        ev_m = (pf == p) & (tf == t)
                        tr_m = (pf != p) & (tf != t)
                        thr = _best_macro_f1_threshold(y[tr_m], sc[tr_m])
                        pred_cal[ev_m] = (sc[ev_m] >= thr).astype(int)
                m, _ = evaluate_oof(ppl, y, sc, pred_cal, refs=ref_maps)
                out["standalone_gpu_deep_oof"][col] = m
                print(
                    f"  [Standalone GPU] {col:42s} -> auc={m['within_person_auc']['mean']} "
                    f"f1={m['macro_f1_calibrated']['value']}",
                    flush=True,
                )

            sc_primary = dp[present[0]].astype(float)
            blend_entry: dict[str, Any] = {}
            for ref_name in ("ridge_va_body59", "ridge_va_284"):
                sc_ref = ref_scores[ref_name]
                pf = dev_df["person_fold"].to_numpy(int)
                tf = dev_df["theme_fold"].to_numpy(int)
                for w in (0.25, 0.50, 0.75):
                    blended = np.full(len(dev_df), np.nan, dtype=float)
                    pred_cal = np.zeros(len(dev_df), dtype=int)
                    for p in range(3):
                        for t in range(3):
                            ev_m = (pf == p) & (tf == t)
                            tr_m = (pf != p) & (tf != t)
                            mu1, sd1 = float(np.nanmean(sc_primary[tr_m])), max(float(np.nanstd(sc_primary[tr_m])), 1e-6)
                            mu2, sd2 = float(np.nanmean(sc_ref[tr_m])), max(float(np.nanstd(sc_ref[tr_m])), 1e-6)
                            b_tr = w * (sc_primary[tr_m] - mu1) / sd1 + (1.0 - w) * (sc_ref[tr_m] - mu2) / sd2
                            b_ev = w * (sc_primary[ev_m] - mu1) / sd1 + (1.0 - w) * (sc_ref[ev_m] - mu2) / sd2
                            blended[ev_m] = b_ev
                            thr = _best_macro_f1_threshold(y[tr_m], b_tr)
                            pred_cal[ev_m] = (b_ev >= thr).astype(int)
                    mb, _ = evaluate_oof(ppl, y, blended, pred_cal, refs=ref_maps)
                    blend_entry[f"{ref_name}_w{int(w*100)}"] = mb
            out["gpu_oof_fixed_blend"][gname] = blend_entry

        if not include_standalone and gname in ("multimodal_conformer_scratch", "physio_jepa_frozen"):
            continue
        x_sc = np.column_stack([dp[c] for c in present]).astype(np.float32)
        for target_key, x_tab in (
            ("gpu_oof_plus_body59", bundle["x_body59"]),
            ("gpu_oof_plus_full284", bundle["x_284"]),
        ):
            entry_m: dict[str, Any] = {}
            for fam in families:
                m, _, _ = run_r4_blocks(
                    dev_df, [(x_sc, None), (x_tab, None)], y, fam, fam_grids[fam], refs=ref_maps
                )
                entry_m[fam] = m
            out[target_key][gname] = entry_m
            summary_s = " ".join(f"{f}={entry_m[f]['within_person_auc']['mean']}" for f in families)
            print(f"  [{target_key}] {gname:28s} -> {summary_s}", flush=True)

    if available_deep_cols:
        uniq_cols = sorted(set(available_deep_cols))
        x_all_dp = np.column_stack([dp[c] for c in uniq_cols]).astype(np.float32)
        for target_key, x_tab in (
            ("gpu_oof_plus_body59", bundle["x_body59"]),
            ("gpu_oof_plus_full284", bundle["x_284"]),
        ):
            entry_all = {}
            for fam in families:
                m, _, _ = run_r4_blocks(
                    dev_df, [(x_all_dp, None), (x_tab, None)], y, fam, fam_grids[fam], refs=ref_maps
                )
                entry_all[fam] = m
            out[target_key]["all_gpu_deep_ensemble"] = entry_all

    ts_fms = ("reve_cs10", "eegpt", "cbramod", "labram", "physio_jepa") if include_standalone else ("reve_cs10", "eegpt", "physio_jepa")
    for fm_name in ts_fms:
        if fm_name not in bundle["fm_vid"]:
            continue
        x_fm = bundle["fm_vid"][fm_name]
        for target_key, x_tab in (
            ("two_stage_fm_score_plus_body59", bundle["x_body59"]),
            ("two_stage_fm_score_plus_full284", bundle["x_284"]),
        ):
            entry_ts = {}
            for fam in families:
                entry_ts[fam] = run_two_stage_fm_fusion(
                    dev_df, x_fm, 64, x_tab, None, y, fam, fam_grids[fam], ref_maps
                )
            out[target_key][fm_name] = entry_ts
            summary_s = " ".join(f"{f}={entry_ts[f]['within_person_auc']['mean']}" for f in families)
            print(f"  [{target_key}] {fm_name:14s} -> {summary_s}", flush=True)

    return out


# ---------------------------------------------------------------------------
# Stage 3: Representation-Level Linear & Non-Linear Multimodal Fusion
# ---------------------------------------------------------------------------


def run_stage_embedding_fusion(
    bundle: dict[str, Any], *, families: tuple[str, ...] = ("ridge_va", "logreg", "mlp")
) -> dict[str, Any]:
    dev_df, y = bundle["dev_df"], bundle["y"]
    ref_metrics, ref_maps, _ = compute_references(bundle)
    fam_grids = {
        "ridge_va": GRID_RIDGE,
        "logreg": GRID_LOGREG,
        "rf": GRID_RF,
        "xgb": GRID_XGB,
        "mlp": GRID_MLP,
    }
    out: dict[str, Any] = {
        "references": ref_metrics,
        "families": list(families),
        "embed_plus_body59": {},
        "embed_plus_full284": {},
    }

    fm_keys = [k for k in ("reve_cs10", "eegpt", "cbramod", "labram", "physio_jepa") if k in bundle["fm_vid"]]
    for fm_name in fm_keys:
        x_fm = bundle["fm_vid"][fm_name]
        for target_key, x_tab, tab_pca in (
            ("embed_plus_body59", bundle["x_body59"], None),
            ("embed_plus_full284", bundle["x_284"], 64),
        ):
            entry: dict[str, Any] = {}
            for fam in families:
                m, _, _ = run_r4_blocks(
                    dev_df, [(x_fm, 64), (x_tab, tab_pca)], y, fam, fam_grids[fam], refs=ref_maps
                )
                entry[fam] = m
            out[target_key][fm_name] = entry
            summary_s = " ".join(f"{f}={entry[f]['within_person_auc']['mean']}" for f in families)
            print(f"  [{target_key}] {fm_name:14s} -> {summary_s}", flush=True)

    if "reve_cs10" in bundle["fm_vid"] and "eegpt" in bundle["fm_vid"]:
        for target_key, x_tab, tab_pca in (
            ("embed_plus_body59", bundle["x_body59"], None),
            ("embed_plus_full284", bundle["x_284"], 64),
        ):
            entry = {}
            for fam in families:
                m, _, _ = run_r4_blocks(
                    dev_df,
                    [(bundle["fm_vid"]["reve_cs10"], 32), (bundle["fm_vid"]["eegpt"], 32), (x_tab, tab_pca)],
                    y,
                    fam,
                    fam_grids[fam],
                    refs=ref_maps,
                )
                entry[fam] = m
            out[target_key]["reve_cs10_plus_eegpt"] = entry

    return out


# ---------------------------------------------------------------------------
# Stage 4: Handcrafted 7-Emotion Physiological Coupling & Classification Baseline
# ---------------------------------------------------------------------------


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    hsic = float(np.linalg.norm(xc.T @ yc, "fro") ** 2)
    nx = float(np.linalg.norm(xc.T @ xc, "fro"))
    ny = float(np.linalg.norm(yc.T @ yc, "fro"))
    if nx < 1e-12 or ny < 1e-12:
        return 0.0
    return hsic / (nx * ny)


def _impute_standardize_person_centered(
    df: pd.DataFrame, cols: list[str]
) -> np.ndarray:
    arr = df[cols].to_numpy(dtype=np.float64, copy=True)
    meds = np.nanmedian(arr, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    bad = ~np.isfinite(arr)
    if bad.any():
        r, c = np.where(bad)
        arr[r, c] = meds[c]
    # Remove participant baseline mean to eliminate subject-identity coupling
    pids = df["participant_id"].astype(str).to_numpy()
    out = np.empty_like(arr)
    for pid in np.unique(pids):
        m = pids == pid
        out[m] = arr[m] - arr[m].mean(axis=0, keepdims=True)
    sd = out.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (out / sd).astype(np.float32)


def run_stage_emotion_coupling_baseline(bundle: dict[str, Any]) -> dict[str, Any]:
    dev_df = bundle["dev_df"]
    s07_dev = build_s07_feature_df(dev_df)
    cols_284, _ = split_post_columns(list(s07_dev.columns))

    emo_raw = dev_df["self_reported_emotion_1"].astype("string").str.strip().str.lower()
    valid_emo = emo_raw.isin(MAJOR_EMOTIONS)
    sub_df = dev_df.loc[valid_emo].reset_index(drop=True)
    sub_s07 = s07_dev.loc[valid_emo, cols_284].reset_index(drop=True)
    sub_s07["participant_id"] = sub_df["participant_id"].astype(str).to_numpy()
    emo = emo_raw.loc[valid_emo].reset_index(drop=True).to_numpy(str)
    y_stress = stress_label(sub_df).to_numpy(int)

    mod_cols = {
        "eeg": [c for c in cols_284 if c.startswith("eeg_")],
        "ecg": [c for c in cols_284 if c.startswith("ecg_")],
        "eda": [c for c in cols_284 if c.startswith("sc_")],
        "resp": [c for c in cols_284 if c.startswith("resp_")],
    }
    mod_mats = {
        m: _impute_standardize_person_centered(sub_s07, cols) for m, cols in mod_cols.items()
    }
    # Compress EEG to top-16 PCs for CKA/Ridge comparability with peripheral dims
    mod_mats["eeg_pca16"] = PCA(n_components=16, random_state=0).fit_transform(mod_mats["eeg"])

    counts = {e: int((emo == e).sum()) for e in MAJOR_EMOTIONS}
    min_n = min(counts.values())
    n_sub = min(min_n, 500)
    pairs = [
        ("eeg_pca16", "ecg"),
        ("eeg_pca16", "eda"),
        ("eeg_pca16", "resp"),
        ("ecg", "eda"),
        ("ecg", "resp"),
        ("eda", "resp"),
    ]

    # 1. Equal-N unbiased Linear CKA per emotion (20 subsamples) minus trial-permuted null
    rng = np.random.default_rng(42)
    cka_by_emo: dict[str, Any] = {}
    for e in [*MAJOR_EMOTIONS, "stress_pos", "stress_neg"]:
        idx = (
            np.where(y_stress == 1)[0]
            if e == "stress_pos"
            else np.where(y_stress == 0)[0]
            if e == "stress_neg"
            else np.where(emo == e)[0]
        )
        n_pick = min(len(idx), n_sub)
        emo_res = {}
        for m1, m2 in pairs:
            real_vals, null_vals = [], []
            for _ in range(20):
                pick = rng.choice(idx, size=n_pick, replace=False)
                x1, x2 = mod_mats[m1][pick], mod_mats[m2][pick]
                real_vals.append(_linear_cka(x1, x2))
                perm = rng.permutation(n_pick)
                null_vals.append(_linear_cka(x1, x2[perm]))
            excess = np.array(real_vals) - np.array(null_vals)
            emo_res[f"{m1}__{m2}"] = {
                "cka_raw": round(float(np.mean(real_vals)), 4),
                "cka_null": round(float(np.mean(null_vals)), 4),
                "cka_excess": round(float(np.mean(excess)), 4),
                "cka_excess_sd": round(float(np.std(excess)), 4),
            }
        cka_by_emo[e] = emo_res

    # 2. Out-of-fold cross-modal Ridge R^2 on 3x3 person x theme folds, stratified by emotion
    pf = sub_df["person_fold"].to_numpy(int)
    tf = sub_df["theme_fold"].to_numpy(int)
    r2_by_emo: dict[str, dict[str, float]] = {e: {} for e in MAJOR_EMOTIONS}
    for m1, m2 in pairs:
        x1, x2 = mod_mats[m1], mod_mats[m2]
        pred2 = np.zeros_like(x2)
        for p in range(3):
            for t in range(3):
                ev_m = (pf == p) & (tf == t)
                tr_m = (pf != p) & (tf != t)
                reg = Ridge(alpha=500.0).fit(x1[tr_m], x2[tr_m])
                pred2[ev_m] = reg.predict(x1[ev_m])
        for e in MAJOR_EMOTIONS:
            m = emo == e
            ss_res = float(np.sum((x2[m] - pred2[m]) ** 2))
            ss_tot = float(np.sum((x2[m] - x2[m].mean(axis=0, keepdims=True)) ** 2))
            r2_by_emo[e][f"{m1}->{m2}"] = round(1.0 - ss_res / max(ss_tot, 1e-8), 4)

    # 3. 7-class Emotion Classification on dev (strict 3x3 R4 Cold-Start CV)
    x_284_sub = s07_dev.loc[valid_emo, cols_284].to_numpy(np.float32)
    emo_to_id = {e: i for i, e in enumerate(MAJOR_EMOTIONS)}
    y_emo = np.array([emo_to_id[e] for e in emo], dtype=int)
    ppl_sub = sub_df["participant_id"].astype(str).to_numpy()

    clf_7class: dict[str, Any] = {}
    for fam in ("logreg", "rf", "xgb"):
        oof_prob = np.zeros((len(sub_df), len(MAJOR_EMOTIONS)), dtype=float)
        for p in range(3):
            for t in range(3):
                ev_m = (pf == p) & (tf == t)
                tr_m = (pf != p) & (tf != t)
                zt, ze = _preprocess_fit_transform(x_284_sub[tr_m], x_284_sub[ev_m], max_pca=64 if fam == "logreg" else None)
                if fam == "logreg":
                    clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=400, random_state=0).fit(zt, y_emo[tr_m])
                elif fam == "rf":
                    clf = RandomForestClassifier(
                        n_estimators=200, max_depth=5, min_samples_leaf=30,
                        class_weight="balanced_subsample", random_state=0, n_jobs=-1
                    ).fit(zt, y_emo[tr_m])
                else:
                    clf = XGBClassifier(
                        n_estimators=120, max_depth=3, learning_rate=0.04, reg_lambda=20.0,
                        subsample=0.8, colsample_bytree=0.5, min_child_weight=25.0,
                        tree_method="hist", eval_metric="mlogloss", random_state=0, n_jobs=-1
                    ).fit(zt, y_emo[tr_m])
                oof_prob[ev_m] = clf.predict_proba(ze)
        preds = oof_prob.argmax(axis=1)
        ovr_aucs = {}
        for i, e in enumerate(MAJOR_EMOTIONS):
            yi = (y_emo == i).astype(int)
            pmap = _within_person_auc_map(ppl_sub, yi, oof_prob[:, i])
            ovr_aucs[e] = _boot_ci_1d(np.array(list(pmap.values()), dtype=float), draws=800, seed=i)
        clf_7class[fam] = {
            "macro_f1": round(float(f1_score(y_emo, preds, average="macro")), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_emo, preds)), 4),
            "chance_accuracy": round(1.0 / len(MAJOR_EMOTIONS), 4),
            "per_emotion_within_person_ovr_auc": ovr_aucs,
        }
        print(
            f"  [7-class Emotion] {fam:8s} -> macro_f1={clf_7class[fam]['macro_f1']} "
            f"bal_acc={clf_7class[fam]['balanced_accuracy']}",
            flush=True,
        )

    return {
        "n_dev_emotion_trials": int(len(sub_df)),
        "n_dev_emotion_people": int(sub_df["participant_id"].nunique()),
        "counts_by_emotion": counts,
        "equal_n_subsample": int(n_sub),
        "handcrafted_cka_by_emotion": cka_by_emo,
        "handcrafted_oof_crossmodal_r2_by_emotion": r2_by_emo,
        "emotion_7class_r4_handcrafted_284": clf_7class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=(
            "fm_probes_clean",
            "oof_fusion_linear_mlp",
            "oof_fusion_trees",
            "embed_fusion_linear_mlp",
            "embed_fusion_trees",
            "baseline_emotion_coupling",
        ),
        required=True,
    )
    args = parser.parse_args()
    t0 = time.monotonic()
    bundle = load_dev_bundle(args.data)
    if args.stage == "fm_probes_clean":
        res = run_stage_fm_probes(bundle)
    elif args.stage == "oof_fusion_linear_mlp":
        res = run_stage_oof_score_fusion(bundle, families=("ridge_va", "logreg", "mlp"))
    elif args.stage == "oof_fusion_trees":
        res = run_stage_oof_score_fusion(bundle, families=("rf", "xgb"))
    elif args.stage == "embed_fusion_linear_mlp":
        res = run_stage_embedding_fusion(bundle, families=("ridge_va", "logreg", "mlp"))
    elif args.stage == "embed_fusion_trees":
        res = run_stage_embedding_fusion(bundle, families=("rf", "xgb"))
    else:
        res = run_stage_emotion_coupling_baseline(bundle)
    payload = {
        "stage": args.stage,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "dev_n_trials": int(len(bundle["dev_df"])),
        "dev_n_people": int(bundle["dev_df"]["participant_id"].nunique()),
        "results": res,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"deep_fusion_{args.stage}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path} in {payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
