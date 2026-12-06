"""Master Hill-Climb Final Stack, LOFO Ablations, Sanity Controls, and Locked Holdout Verification.

Strictly clean ``[-3, 10) s`` Cold-Start R4 protocol (ZERO ``[10, 12) s`` post-clip
features, ZERO 15-s ``PhysioJEPA``, ZERO transductive person-centering).

Combines all six orthogonal signal families discovered across CPU & H100 GPU rounds:
1. ``fam_peripheral``: Rich 1-s clean ``[0, 10) s`` EDA / HR / Resp features (linear,
   within-person ranking, HistGBR, Nystrom RBF).
2. ``fam_tab_eeg_xmodal``: Clean EEG timecourse + physiological-neural cross-modal
   interactions + prior-centered 7-emotion risk + 284-feature tabular models.
3. ``fam_fm_pretrained``: Frozen EEG Foundation Models using each model's empirically
   optimal representation (full-rank L2-hypersphere ``REVE`` Linear/RBF/5-phase +
   column-standardized ``EEGPT``, ``CBraMod``, ``LaBraM`` multi-task/rank/RF).
4. ``fam_gpu_riemannian``: 7-band 62x62 causal pre-whitened Riemannian Tangent Space
   (Linear & GPU RBF) + 62-channel causal log-bandpower (Linear & GPU RBF).
5. ``fam_gpu_raw_eeg_nn``: Raw-EEG neural architectures strictly on ``[-3, 10) s``
   (``EEGNet``, ``EEGConformer``, ``ShallowFBCSPNetDelta``, ``MultiScaleEEGNet10s``,
   ``MultiScaleEEGConformerDelta``).
6. ``fam_gpu_raw_periph_mm``: Compact raw peripheral 1D CNNs (EDA, EDA+ECG+Resp) and
   compact end-to-end gated ``ShallowFBCSPNet + RawPeriph`` multimodal network.

Protocol discipline:
- ALL model training, hyperparameter selection, family construction, meta-weight
  estimation, ablation analysis, and winner selection happen STRICTLY on ``dev``
  (12,693 trials, 228 IDs, 66 themes) under 3x3 blocked ``person x theme`` CV.
- Runs two negative/sanity controls on ``dev``: (NC1) within-person shuffled training
  labels and (NC2) strictly pre-onset ``[-3, 0) s`` features only.
- Evaluates the SINGLE locked ``dev`` winner ONCE on the untouched ``test_new_both``,
  ``test_new_person``, and ``test_new_video`` splits (refitting CPU/FM models strictly
  on ``dev`` with frozen hyperparameters, zero test peeking).
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import Counter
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

from habs_stress.features import (
    BANDS,
    DRAWS,
    MIN_EACH,
    REGIONS,
    _preprocess_fit_transform,
    build_s07_feature_df,
    load_cached_tables,
    split_post_columns,
    stress_label,
)
from habs_stress.protocol import inner_blocked_folds

MAJOR_EMOTIONS = ("fear", "disgust", "anger", "sadness", "joy", "relaxation", "neutral")
NEG_EMOTIONS = ("fear", "disgust", "anger", "sadness")
POS_EMOTIONS = ("joy", "relaxation")


# ---------------------------------------------------------------------------
# 0. Self-contained evaluation, feature blocks, kernels, and base learners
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


def _tc_matrix(df: pd.DataFrame, sig: str) -> np.ndarray | None:
    cols = [f"tc_{sig}_{k}" for k in range(13)]
    if not all(c in df.columns for c in cols):
        return None
    return df[cols].to_numpy(dtype=np.float64)


def _safe_slope(arr: np.ndarray) -> np.ndarray:
    k = arr.shape[1]
    t = np.arange(k, dtype=np.float64)
    t_c = t - t.mean()
    denom = float(np.sum(t_c**2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(arr, axis=1, keepdims=True)
        diff = np.where(np.isfinite(arr), arr - mu, 0.0)
    return (diff @ t_c) / max(denom, 1e-8)


def build_rich_intraclip_blocks(dev_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build modality-separated strictly ``[-3, 10) s`` feature blocks (zero post-clip)."""
    s07_all = build_s07_feature_df(dev_df)
    cols_284, _ = split_post_columns(list(s07_all.columns))
    cols_body59 = [c for c in cols_284 if c.startswith(("ecg_", "sc_", "resp_"))]
    cols_eeg225 = [c for c in cols_284 if c.startswith("eeg_")]
    cols_eda9 = [c for c in cols_284 if c.startswith("sc_")]
    cols_ecg_hr = [c for c in cols_284 if c.startswith(("ecg_hr_", "ecg_rr_"))]
    cols_resp9 = [c for c in cols_284 if c.startswith("resp_")]

    blocks: dict[str, np.ndarray] = {
        "tab_284": s07_all[cols_284].to_numpy(np.float32),
        "body_59": s07_all[cols_body59].to_numpy(np.float32),
        "eeg_225": s07_all[cols_eeg225].to_numpy(np.float32),
        "eda_9": s07_all[cols_eda9].to_numpy(np.float32),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        sc = _tc_matrix(dev_df, "sc")
        eda_parts = [s07_all[cols_eda9].to_numpy(np.float64)]
        eda_key_rise = np.zeros(len(dev_df), dtype=np.float64)
        if sc is not None:
            sc_pos = np.where(sc > 0, sc, np.nan)
            log_sc = np.log(sc_pos + 0.05)
            ref_raw = np.nanmean(sc_pos[:, :3], axis=1, keepdims=True)
            ref_log = np.nanmean(log_sc[:, :3], axis=1, keepdims=True)
            t0_log = log_sc[:, 2:3]
            vid_raw = sc_pos[:, 3:13]
            vid_log = log_sc[:, 3:13]
            d_raw = vid_raw - ref_raw
            d_log = vid_log - ref_log
            d_t0 = vid_log - t0_log
            early_min = np.nanmin(vid_log[:, :4], axis=1)
            late_max = np.nanmax(vid_log[:, 2:], axis=1)
            phasic_rise = late_max - early_min
            raw_rise = np.nanmax(vid_raw[:, 2:], axis=1) - np.nanmin(vid_raw[:, :4], axis=1)
            rel_ratio = raw_rise / np.maximum(ref_raw[:, 0], 0.05)
            auc_pos = np.nansum(np.maximum(d_log, 0.0), axis=1)
            auc_neg = np.nansum(np.minimum(d_log, 0.0), axis=1)
            slope_all = _safe_slope(vid_log)
            slope_e = _safe_slope(vid_log[:, :5])
            slope_l = _safe_slope(vid_log[:, 5:])
            accel = slope_l - slope_e
            end_minus_start = vid_log[:, -1] - vid_log[:, 0]
            end2_minus_start2 = np.nanmean(vid_log[:, -2:], axis=1) - np.nanmean(vid_log[:, :2], axis=1)
            argmax_s = np.nanargmax(np.where(np.isfinite(d_log), d_log, -1e9), axis=1).astype(float)
            argmax_s[~np.isfinite(d_log).any(axis=1)] = np.nan
            eda_extra = np.column_stack(
                [
                    d_raw,
                    d_log,
                    d_t0[:, [0, 3, 6, 9]],
                    phasic_rise,
                    raw_rise,
                    np.log1p(np.maximum(rel_ratio, 0.0)),
                    auc_pos,
                    auc_neg,
                    slope_all,
                    slope_e,
                    slope_l,
                    accel,
                    end_minus_start,
                    end2_minus_start2,
                    argmax_s,
                    np.nanstd(d_log, axis=1),
                ]
            )
            eda_parts.append(eda_extra)
            eda_key_rise = phasic_rise
        blocks["eda_rich"] = np.hstack(eda_parts).astype(np.float32)

        hr = _tc_matrix(dev_df, "hr")
        ecg_parts = [s07_all[cols_ecg_hr].to_numpy(np.float64)]
        hr_key_trough = np.zeros(len(dev_df), dtype=np.float64)
        if hr is not None:
            ref_hr = np.nanmean(hr[:, :3], axis=1, keepdims=True)
            vid_hr = hr[:, 3:13]
            d_hr = vid_hr - ref_hr
            frac_hr = d_hr / np.maximum(ref_hr, 35.0)
            trough_e = np.nanmin(d_hr[:, :5], axis=1)
            trough_all = np.nanmin(d_hr, axis=1)
            peak_all = np.nanmax(d_hr, axis=1)
            rebound = np.nanmean(d_hr[:, 5:], axis=1) - trough_e
            ecg_extra = np.column_stack(
                [
                    d_hr,
                    frac_hr[:, [1, 3, 5, 7, 9]],
                    trough_e,
                    trough_all,
                    peak_all,
                    peak_all - trough_all,
                    rebound,
                    np.nanmean(d_hr[:, :2], axis=1),
                    np.nanmean(d_hr[:, 2:5], axis=1),
                    np.nanmean(d_hr[:, 5:8], axis=1),
                    np.nanmean(d_hr[:, 8:10], axis=1),
                    _safe_slope(vid_hr),
                    np.nanstd(d_hr, axis=1),
                ]
            )
            ecg_parts.append(ecg_extra)
            hr_key_trough = trough_e
        blocks["ecg_rich"] = np.hstack(ecg_parts).astype(np.float32)

        ra = _tc_matrix(dev_df, "resp_amp")
        rr = _tc_matrix(dev_df, "resp_rate")
        resp_parts = [s07_all[cols_resp9].to_numpy(np.float64)]
        if ra is not None and rr is not None:
            ra_ref = np.nanmean(ra[:, :3], axis=1, keepdims=True)
            rr_ref = np.nanmean(rr[:, :3], axis=1, keepdims=True)
            d_ra = np.log(np.maximum(ra[:, 3:13], 1e-4) / np.maximum(ra_ref, 1e-4))
            d_rr = rr[:, 3:13] - rr_ref
            resp_parts.append(
                np.column_stack(
                    [
                        d_ra,
                        d_rr,
                        np.nanmin(d_ra[:, :5], axis=1),
                        np.nanmean(d_ra[:, 5:], axis=1),
                        _safe_slope(d_ra),
                        _safe_slope(d_rr),
                    ]
                )
            )
        blocks["resp_rich"] = np.hstack(resp_parts).astype(np.float32)
        blocks["body_clean_rich"] = np.hstack(
            [blocks["eda_rich"], blocks["ecg_rich"], blocks["resp_rich"]]
        ).astype(np.float32)

        eeg_tc_cols = []
        eeg_delta_early = np.zeros(len(dev_df), dtype=np.float64)
        eeg_alpha_occ = np.zeros(len(dev_df), dtype=np.float64)
        for r in REGIONS:
            for b in BANDS:
                mat = _tc_matrix(dev_df, f"eeg_{r}_{b}")
                if mat is None:
                    continue
                ref = np.nanmean(mat[:, :3], axis=1, keepdims=True)
                d = mat[:, 3:13] - ref
                u_early = np.nanmean(d[:, :2], axis=1)
                mid = np.nanmean(d[:, 2:5], axis=1)
                late = np.nanmean(d[:, 5:10], axis=1)
                eeg_tc_cols.append(
                    np.column_stack([d, u_early, mid, late, _safe_slope(d), np.nanmax(d, axis=1), np.nanmin(d, axis=1)])
                )
                if r in ("central", "parietal") and b == "delta":
                    eeg_delta_early += 0.5 * np.nan_to_num(u_early, nan=0.0)
                if r == "occipital" and b == "alpha":
                    eeg_alpha_occ = np.nan_to_num(np.nanmean(d, axis=1), nan=0.0)
        blocks["eeg_tc_rich"] = (
            np.hstack([blocks["eeg_225"], *eeg_tc_cols]).astype(np.float32)
            if eeg_tc_cols
            else blocks["eeg_225"]
        )

        def _z_col(v: np.ndarray) -> np.ndarray:
            v = np.nan_to_num(v, nan=0.0)
            s = float(np.std(v))
            return (v - float(np.mean(v))) / max(s, 1e-6)

        z_eda = _z_col(eda_key_rise)
        z_hr = _z_col(hr_key_trough)
        z_del = _z_col(eeg_delta_early)
        z_alp = _z_col(eeg_alpha_occ)
        blocks["xmodal_interact"] = np.column_stack(
            [
                z_eda,
                z_hr,
                z_del,
                z_alp,
                z_eda * z_del,
                z_eda * (-z_alp),
                z_eda * (-z_hr),
                (-z_hr) * z_del,
                (-z_hr) * (-z_alp),
                z_del * (-z_alp),
                z_eda + z_del - z_alp - z_hr,
                np.maximum(z_eda, 0) * np.maximum(z_del, 0),
                np.maximum(z_eda, 0) * np.maximum(-z_alp, 0),
                np.maximum(z_del, 0) * np.maximum(-z_hr, 0),
            ]
        ).astype(np.float32)

    return blocks


def _fit_within_person_rank_linear(
    zt: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    ze: np.ndarray,
    *,
    c_val: float = 0.01,
    max_pairs_per_person: int = 80,
) -> np.ndarray:
    ppl = df_tr["participant_id"].astype(str).to_numpy()
    v = df_tr["rating_valence"].to_numpy(float)
    a = df_tr["rating_arousal"].to_numpy(float)
    rng = np.random.default_rng(0)
    diffs = []
    va_score = a - v
    for pid in np.unique(ppl):
        idx = np.where(ppl == pid)[0]
        if len(idx) < 4:
            continue
        pos = idx[y_tr[idx] == 1]
        neg = idx[y_tr[idx] == 0]
        if len(pos) >= 1 and len(neg) >= 1:
            n_pick = min(max_pairs_per_person, len(pos) * len(neg))
            pi = rng.choice(pos, size=n_pick, replace=(n_pick > len(pos)))
            ni = rng.choice(neg, size=n_pick, replace=(n_pick > len(neg)))
            diffs.append(zt[pi] - zt[ni])
        order = idx[np.argsort(va_score[idx])]
        lo_k = max(1, len(order) // 3)
        lo_idx, hi_idx = order[:lo_k], order[-lo_k:]
        n_va = min(max_pairs_per_person // 2, len(lo_idx) * len(hi_idx))
        hi_p = rng.choice(hi_idx, size=n_va, replace=True)
        lo_p = rng.choice(lo_idx, size=n_va, replace=True)
        keep = (va_score[hi_p] - va_score[lo_p]) >= 3.0
        if keep.any():
            diffs.append(zt[hi_p[keep]] - zt[lo_p[keep]])
    if not diffs:
        return np.zeros(len(ze), dtype=float)
    dx = np.vstack(diffs)
    x_pair = np.vstack([dx, -dx])
    y_pair = np.concatenate([np.ones(len(dx), dtype=int), np.zeros(len(dx), dtype=int)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(C=c_val, fit_intercept=False, max_iter=300, random_state=0).fit(
            x_pair, y_pair
        )
    return (ze @ clf.coef_[0]).astype(float)


def _fit_target_model(
    kind: str,
    params: dict[str, Any],
    zt: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    ze: np.ndarray,
) -> np.ndarray:
    ppl = df_tr["participant_id"]
    if kind == "ridge_va":
        alpha = float(params["alpha"])
        w_a = float(params.get("w_a", 0.5))
        yv = (df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")).to_numpy(float)
        ya = (df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(float)
        xm = zt.mean(axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(zt - xm, full_matrices=False)
        sh = s / (s * s + alpha)
        cv = vt.T @ (sh * (u.T @ (yv - yv.mean())))
        ca = vt.T @ (sh * (u.T @ (ya - ya.mean())))
        pv_t, pa_t = yv.mean() + (zt - xm) @ cv, ya.mean() + (zt - xm) @ ca
        pv_e, pa_e = yv.mean() + (ze - xm) @ cv, ya.mean() + (ze - xm) @ ca
        return (
            w_a * pa_e / max(float(np.std(pa_t)), 1e-6)
            - (1.0 - w_a) * pv_e / max(float(np.std(pv_t)), 1e-6)
        ).astype(float)

    if kind == "ridge_multitask":
        alpha = float(params["alpha"])
        v = df_tr["rating_valence"].to_numpy(float)
        a = df_tr["rating_arousal"].to_numpy(float)
        yv = (df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")).to_numpy(float)
        ya = (df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(float)
        y_bin = y_tr.astype(float)
        y_bin = y_bin - pd.Series(y_bin, index=df_tr.index).groupby(ppl).transform("mean").to_numpy(float)
        y_strict = ((v <= 3) & (a >= 7)).astype(float)
        y_strict = y_strict - pd.Series(y_strict, index=df_tr.index).groupby(ppl).transform("mean").to_numpy(float)
        q_prob = (1.0 / (1.0 + np.exp((v - 4.5) / 1.0))) * (1.0 / (1.0 + np.exp((5.5 - a) / 1.0)))
        y_q = q_prob - pd.Series(q_prob, index=df_tr.index).groupby(ppl).transform("mean").to_numpy(float)
        xm = zt.mean(axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(zt - xm, full_matrices=False)
        sh = s / (s * s + alpha)
        score = np.zeros(len(ze), dtype=float)
        for sign, tgt, w in ((-1.0, yv, 0.22), (+1.0, ya, 0.28), (+1.0, y_bin, 0.20), (+1.0, y_strict, 0.10), (+1.0, y_q, 0.20)):
            coef = vt.T @ (sh * (u.T @ (tgt - tgt.mean())))
            pt = (zt - xm) @ coef
            pe = (ze - xm) @ coef
            score += w * sign * pe / max(float(np.std(pt)), 1e-6)
        return score

    if kind == "rank_linear":
        return _fit_within_person_rank_linear(zt, df_tr, y_tr, ze, c_val=float(params["C"]))

    if kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=150,
            max_depth=int(params.get("max_depth", 4)),
            min_samples_leaf=int(params.get("min_samples_leaf", 30)),
            class_weight="balanced_subsample",
            random_state=0,
            n_jobs=1,
        ).fit(zt, y_tr)
        return clf.predict_proba(ze)[:, 1].astype(float)

    raise ValueError(kind)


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
    sds = np.maximum(np.std(ref_preds, axis=0), 1e-6)
    mus = np.mean(ref_preds, axis=0)
    z = (preds - mus) / sds
    return 0.30 * z[:, 0] + 0.15 * z[:, 1] - 0.28 * z[:, 2] + 0.27 * z[:, 3]


def _dual_kernel_matrix(
    x_a: np.ndarray, x_b: np.ndarray, *, kernel: str = "linear", gamma: float = 0.25
) -> np.ndarray:
    gram = (x_a @ x_b.T).astype(np.float64)
    if kernel == "linear":
        return gram
    na = np.sum(x_a.astype(np.float64) ** 2, axis=1, keepdims=True)
    nb = np.sum(x_b.astype(np.float64) ** 2, axis=1, keepdims=True).T
    sq = np.maximum(na + nb - 2.0 * gram, 0.0)
    return np.exp(-gamma * sq)


def _nystrom_rbf_features(
    x_tr: np.ndarray, x_ev: np.ndarray, *, gamma: float, n_comp: int = 1200, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    n = len(x_tr)
    m = min(n_comp, n)
    rng = np.random.default_rng(seed)
    lm = x_tr[rng.choice(n, size=m, replace=False)]
    k_mm = _dual_kernel_matrix(lm, lm, kernel="rbf", gamma=gamma)
    evals, evecs = sp_eigh(k_mm, driver="evd", check_finite=False)
    keep = evals > 1e-6
    inv_sqrt = (evecs[:, keep] / np.sqrt(evals[keep])[None, :]).astype(np.float64)
    phi_tr = _dual_kernel_matrix(x_tr, lm, kernel="rbf", gamma=gamma) @ inv_sqrt
    phi_ev = _dual_kernel_matrix(x_ev, lm, kernel="rbf", gamma=gamma) @ inv_sqrt
    return phi_tr, phi_ev


def _fit_predict_prior_emotion_risk(
    x_tr: np.ndarray, df_tr: pd.DataFrame, x_ev: np.ndarray, cfg: dict[str, Any]
) -> np.ndarray:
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
    return pa_ev / max(float(np.std(pa_tr)), 1e-6) - pv_ev / max(float(np.std(pv_tr)), 1e-6)


def _fit_reg_simplex_weights(
    z_in: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    *,
    l2_uniform: float = 0.08,
    prior_w: np.ndarray | None = None,
) -> np.ndarray:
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

# ---------------------------------------------------------------------------
# 1. Dual dev-OOF + full-dev->test runners (zero test leakage!)
# ---------------------------------------------------------------------------


def _fit_one_kind(
    model_kind: str, x_tr: np.ndarray, df_tr: pd.DataFrame, x_ev: np.ndarray, cfg: dict[str, Any]
) -> np.ndarray:
    if model_kind in ("ridge_va", "ridge_multitask", "rank_linear", "rf"):
        return _fit_target_model(model_kind, cfg, x_tr, df_tr, stress_label(df_tr).to_numpy(int), x_ev)
    if model_kind == "prior_emotion_risk":
        return _fit_predict_prior_emotion_risk(x_tr, df_tr, x_ev, cfg)
    if model_kind == "hgb_va":
        return _fit_predict_hgb_va(x_tr, df_tr, x_ev, cfg)
    raise ValueError(model_kind)


def run_dev_and_test_model(
    dev_df: pd.DataFrame,
    x_dev: np.ndarray,
    x_test: np.ndarray,
    pca_k: int | None,
    y_dev: np.ndarray,
    model_kind: str,
    grid: list[dict[str, Any]],
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Run nested 3x3 CV on dev AND refit once on full dev to predict x_test."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)

    def _run_outer(p: int, t: int) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int]:
        tr_m = (pf != p) & (tf != t)
        ev_m = (pf == p) & (tf == t)
        df_tr = dev_df.loc[tr_m].reset_index(drop=True)
        y_tr = y_dev[tr_m]
        ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
        ipf, itf = inner_blocked_folds(df_tr, k=3, salt=f"fin-{model_kind}-{p}-{t}")

        best_idx, best_auc = 0, -1.0
        best_in = np.zeros(len(df_tr), dtype=float)
        for ci, cfg in enumerate(grid):
            in_oof = np.full(len(df_tr), np.nan, dtype=float)
            for ip in range(3):
                for it in range(3):
                    im_tr = (ipf != ip) & (itf != it)
                    im_ev = (ipf == ip) & (itf == it)
                    xt, xe = _preprocess_fit_transform(x_dev[tr_m][im_tr], x_dev[tr_m][im_ev], max_pca=pca_k)
                    in_oof[im_ev] = _fit_one_kind(model_kind, xt, df_tr.loc[im_tr], xe, cfg)
            pmap = _wp_auc_map(ppl_tr, y_tr, in_oof)
            auc = float(np.mean(list(pmap.values()))) if pmap else 0.5
            if auc > best_auc:
                best_auc, best_idx, best_in = auc, ci, in_oof

        xt, xe = _preprocess_fit_transform(x_dev[tr_m], x_dev[ev_m], max_pca=pca_k)
        ev_pred = _fit_one_kind(model_kind, xt, df_tr, xe, grid[best_idx])
        mu_s, sd_s = float(np.nanmean(best_in)), max(float(np.nanstd(best_in)), 1e-6)
        return p, t, np.where(ev_m)[0], (best_in - mu_s) / sd_s, (ev_pred - mu_s) / sd_s, best_idx

    jobs = Parallel(n_jobs=4)(delayed(_run_outer)(p, t) for p in range(3) for t in range(3))
    oof = np.full(len(dev_df), np.nan, dtype=float)
    per_fold: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    chosen: list[int] = []
    for p, t, ev_idx, in_sc, ev_sc, ci in jobs:
        oof[ev_idx] = ev_sc
        per_fold[(p, t)] = (in_sc, ev_sc)
        chosen.append(ci)

    # Refit strictly on full dev using modal inner-CV hyperparameter; standardize strictly by dev OOF!
    modal_cfg = grid[Counter(chosen).most_common(1)[0][0]]
    xt_all, xte_all = _preprocess_fit_transform(x_dev, x_test, max_pca=pca_k)
    te_raw = _fit_one_kind(model_kind, xt_all, dev_df, xte_all, modal_cfg)
    # Match exact scale using full-dev training fit SD? Better: compute on dev_oof vs refit on dev_tr
    tr_raw = _fit_one_kind(model_kind, xt_all, dev_df, xt_all, modal_cfg)
    mu_te, sd_te = float(np.nanmean(tr_raw)), max(float(np.nanstd(tr_raw)), 1e-6)
    test_pred = (te_raw - mu_te) / sd_te
    return oof, per_fold, test_pred


def run_dev_and_test_kernel(
    dev_df: pd.DataFrame,
    x_dev: np.ndarray,
    x_test: np.ndarray,
    y_dev: np.ndarray,
    *,
    kernel: str = "linear",
    alphas: tuple[float, ...] = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
    gammas: tuple[float, ...] = (0.08, 0.25),
    standardize_cols: bool = False,
    nystrom_comp: int = 1200,
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Exact Primal Linear / Nystrom RBF on dev 3x3 CV + single full-dev refit for x_test."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    xd = np.nan_to_num(x_dev.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xt_raw = np.nan_to_num(x_test.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def _norm_pair(a_tr: np.ndarray, a_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if standardize_cols:
            mu = a_tr.mean(axis=0, keepdims=True)
            sd = np.maximum(a_tr.std(axis=0, keepdims=True), 1e-4)
            s = math.sqrt(max(1, a_tr.shape[1]))
            return (np.clip((a_tr - mu) / sd, -6.0, 6.0) / s).astype(np.float32), (
                np.clip((a_ev - mu) / sd, -6.0, 6.0) / s
            ).astype(np.float32)
        mu = a_tr.mean(axis=0, keepdims=True)
        c_tr, c_ev = a_tr - mu, a_ev - mu
        rms = max(float(np.sqrt(np.mean(np.sum(c_tr**2, axis=1)))), 1e-4)
        return (c_tr / rms).astype(np.float32), (c_ev / rms).astype(np.float32)

    def _primal_cv(
        f_tr: np.ndarray, f_ev: np.ndarray, y_mt: np.ndarray, y_bin: np.ndarray, ppl_tr: np.ndarray, ipf: np.ndarray, itf: np.ndarray
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        oof_by_a = {a: np.zeros((len(f_tr), 4), dtype=np.float64) for a in alphas}
        for ip in range(3):
            for it in range(3):
                itr = np.where((ipf != ip) & (itf != it))[0]
                iev = np.where((ipf == ip) & (itf == it))[0]
                xs, xe_i = f_tr[itr], f_tr[iev]
                evals, evecs = sp_eigh(xs.T @ xs, driver="evd", check_finite=False)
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
        evals, evecs = sp_eigh(f_tr.T @ f_tr, driver="evd", check_finite=False)
        evals = np.maximum(evals, 0.0)
        w_mat = evecs @ ((evecs.T @ (f_tr.T @ y_mt)) / (evals + best_a)[:, None])
        return best_auc, best_a, best_in, f_ev @ w_mat

    def _run_outer(p: int, t: int) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
        tr_m = (pf != p) & (tf != t)
        ev_m = (pf == p) & (tf == t)
        df_tr = dev_df.loc[tr_m].reset_index(drop=True)
        x_tr, x_ev = _norm_pair(xd[tr_m], xd[ev_m])
        y_mt = _targets_multitask(df_tr)
        y_bin = y_dev[tr_m]
        ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
        ipf, itf = inner_blocked_folds(df_tr, k=3, salt=f"fkrr-{kernel}-{p}-{t}")

        if kernel == "linear":
            _, a_opt, best_in, ev_raw = _primal_cv(
                x_tr.astype(np.float64), x_ev.astype(np.float64), y_mt, y_bin, ppl_tr, ipf, itf
            )
            chosen_hp = (0.0, a_opt)
        else:
            best_auc = -1.0
            best_in = np.zeros((len(df_tr), 4), dtype=np.float64)
            ev_raw = np.zeros((len(x_ev), 4), dtype=np.float64)
            chosen_hp = (gammas[0], alphas[len(alphas) // 2])
            for gi, g in enumerate(gammas):
                phi_tr, phi_ev = _nystrom_rbf_features(
                    x_tr, x_ev, gamma=g, n_comp=nystrom_comp, seed=100 * p + 10 * t + gi
                )
                auc, a_opt, in_o, ev_o = _primal_cv(phi_tr, phi_ev, y_mt, y_bin, ppl_tr, ipf, itf)
                if auc > best_auc:
                    best_auc, best_in, ev_raw, chosen_hp = auc, in_o, ev_o, (g, a_opt)

        in_sc = _combine_mt_preds(best_in, best_in)
        ev_sc = _combine_mt_preds(ev_raw, best_in)
        mu_s, sd_s = float(np.mean(in_sc)), max(float(np.std(in_sc)), 1e-6)
        return p, t, np.where(ev_m)[0], (in_sc - mu_s) / sd_s, (ev_sc - mu_s) / sd_s, chosen_hp

    jobs = Parallel(n_jobs=4)(delayed(_run_outer)(p, t) for p in range(3) for t in range(3))
    oof = np.full(len(dev_df), np.nan, dtype=float)
    per_fold: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    hps: list[tuple[float, float]] = []
    for p, t, ev_idx, in_sc, ev_sc, hp in jobs:
        oof[ev_idx] = ev_sc
        per_fold[(p, t)] = (in_sc, ev_sc)
        hps.append(hp)

    # Full-dev refit for locked test prediction using modal (gamma, alpha)
    g_opt, a_opt = Counter(hps).most_common(1)[0][0]
    x_tr_f, x_te_f = _norm_pair(xd, xt_raw)
    y_mt_all = _targets_multitask(dev_df)
    if kernel == "linear":
        f_tr, f_te = x_tr_f.astype(np.float64), x_te_f.astype(np.float64)
    else:
        f_tr, f_te = _nystrom_rbf_features(x_tr_f, x_te_f, gamma=g_opt, n_comp=nystrom_comp, seed=777)
    evals, evecs = sp_eigh(f_tr.T @ f_tr, driver="evd", check_finite=False)
    evals = np.maximum(evals, 0.0)
    w_mat = evecs @ ((evecs.T @ (f_tr.T @ y_mt_all)) / (evals + a_opt)[:, None])
    tr_raw = f_tr @ w_mat
    te_raw = f_te @ w_mat
    tr_sc = _combine_mt_preds(tr_raw, tr_raw)
    te_sc = _combine_mt_preds(te_raw, tr_raw)
    mu_t, sd_t = float(np.mean(tr_sc)), max(float(np.std(tr_sc)), 1e-6)
    return oof, per_fold, (te_sc - mu_t) / sd_t


# ---------------------------------------------------------------------------
# 2. Family Super-Learners, Stacking, Controls, and Locked Holdout Evaluator
# ---------------------------------------------------------------------------


def build_family_dev_and_test(
    dev_df: pd.DataFrame,
    members: list[str],
    per_fold_store: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]],
    dev_oof_store: dict[str, np.ndarray],
    test_pred_store: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]], np.ndarray]:
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    oof = np.full(len(dev_df), np.nan)
    pf_out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for p in range(3):
        for t in range(3):
            tr_m, ev_m = (pf != p) & (tf != t), (pf == p) & (tf == t)
            tr_acc = np.zeros(int(tr_m.sum()), dtype=float)
            ev_acc = np.zeros(int(ev_m.sum()), dtype=float)
            for m_name in members:
                if m_name in per_fold_store:
                    in_s, ev_s = per_fold_store[m_name][(p, t)]
                else:
                    raw = dev_oof_store[m_name]
                    in_s, ev_s = raw[tr_m], raw[ev_m]
                mu, sd = float(np.nanmean(in_s)), max(float(np.nanstd(in_s)), 1e-6)
                tr_acc += np.nan_to_num((in_s - mu) / sd, nan=0.0)
                ev_acc += np.nan_to_num((ev_s - mu) / sd, nan=0.0)
            tr_acc /= len(members)
            ev_acc /= len(members)
            oof[ev_m] = ev_acc
            pf_out[(p, t)] = (tr_acc, ev_acc)

    # Full-dev z-standardization applied strictly to test predictions (no test stats used!)
    n_te = len(next(iter(test_pred_store.values())))
    te_acc = np.zeros(n_te, dtype=float)
    for m_name in members:
        d_sc = dev_oof_store[m_name]
        mu, sd = float(np.nanmean(d_sc)), max(float(np.nanstd(d_sc)), 1e-6)
        te_acc += np.nan_to_num((test_pred_store[m_name] - mu) / sd, nan=0.0)
    return oof, pf_out, te_acc / len(members)


def eval_meta_dev_and_test(
    dev_df: pd.DataFrame,
    y_dev: np.ndarray,
    members: list[str],
    per_fold_store: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]],
    dev_oof_store: dict[str, np.ndarray],
    test_pred_store: dict[str, np.ndarray],
    refs: dict[str, dict[str, float]],
    *,
    mode: str = "equal",
    l2_uniform: float = 0.10,
    fixed_weights: list[float] | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, float]]:
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    oof = np.full(len(dev_df), np.nan)
    w_folds: list[np.ndarray] = []

    for p in range(3):
        for t in range(3):
            tr_m, ev_m = (pf != p) & (tf != t), (pf == p) & (tf == t)
            df_tr = dev_df.loc[tr_m].reset_index(drop=True)
            z_tr_c, z_ev_c = [], []
            for m_name in members:
                if m_name in per_fold_store:
                    in_s, ev_s = per_fold_store[m_name][(p, t)]
                else:
                    raw = dev_oof_store[m_name]
                    in_s, ev_s = raw[tr_m], raw[ev_m]
                mu, sd = float(np.nanmean(in_s)), max(float(np.nanstd(in_s)), 1e-6)
                z_tr_c.append(np.nan_to_num((in_s - mu) / sd, nan=0.0))
                z_ev_c.append(np.nan_to_num((ev_s - mu) / sd, nan=0.0))
            z_tr, z_ev = np.column_stack(z_tr_c), np.column_stack(z_ev_c)
            if mode == "equal":
                w = np.ones(len(members)) / len(members)
            elif mode == "fixed":
                assert fixed_weights is not None
                w = np.asarray(fixed_weights, dtype=float)
                w = w / w.sum()
            else:
                w = _fit_reg_simplex_weights(z_tr, df_tr, y_dev[tr_m], l2_uniform=l2_uniform)
            w_folds.append(w)
            oof[ev_m] = z_ev @ w

    w_mean = np.mean(w_folds, axis=0)
    w_mean = w_mean / w_mean.sum()
    z_te_c = []
    for m_name in members:
        d_sc = dev_oof_store[m_name]
        mu, sd = float(np.nanmean(d_sc)), max(float(np.nanstd(d_sc)), 1e-6)
        z_te_c.append(np.nan_to_num((test_pred_store[m_name] - mu) / sd, nan=0.0))
    te_score = np.column_stack(z_te_c) @ w_mean

    metrics, pmap = evaluate_score(dev_df, y_dev, oof, refs=refs)
    metrics["weights"] = {m: round(float(w), 4) for m, w in zip(members, w_mean, strict=True)}
    return metrics, oof, te_score, pmap


def evaluate_holdout_split(
    df_split: pd.DataFrame,
    scores: np.ndarray,
    frozen_thr: float,
    ref_maps: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    y_s = stress_label(df_split).to_numpy(int)
    ppl = df_split["participant_id"].astype(str).to_numpy()
    pmap = _wp_auc_map(ppl, y_s, scores)
    valid = np.isfinite(scores)
    preds = (scores[valid] >= frozen_thr).astype(int)
    out: dict[str, Any] = {
        "n_trials": int(len(df_split)),
        "within_person_auc": _boot_ci(np.array(list(pmap.values()), dtype=float)),
        "pooled_auc": round(float(roc_auc_score(y_s[valid], scores[valid])), 4) if valid.any() else None,
        "macro_f1_frozen_thr": round(float(f1_score(y_s[valid], preds, average="macro", zero_division=0)), 4),
        "balanced_accuracy_frozen_thr": round(float(balanced_accuracy_score(y_s[valid], preds)), 4),
    }
    if ref_maps:
        out["paired_gains"] = {rn: _paired_ci(pmap, rm) for rn, rm in ref_maps.items()}
    return out, pmap


# ---------------------------------------------------------------------------
# 3. Negative / Sanity Controls on dev
# ---------------------------------------------------------------------------


def run_sanity_controls(
    dev_df: pd.DataFrame,
    y_dev: np.ndarray,
    blocks_dev: dict[str, np.ndarray],
    reve_cs10_dev: np.ndarray | None,
    pre_only_x: np.ndarray,
) -> dict[str, Any]:
    """NC1 (within-person shuffled training labels) & NC2 (strictly pre-onset [-3, 0) s only)."""
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    controls: dict[str, Any] = {}

    # NC1: Shuffle stress, valence, arousal within each participant ONLY inside training folds
    rng = np.random.default_rng(12345)
    oof_shuf = np.full(len(dev_df), np.nan)
    for p in range(3):
        for t in range(3):
            tr_m, ev_m = (pf != p) & (tf != t), (pf == p) & (tf == t)
            df_tr = dev_df.loc[tr_m].copy().reset_index(drop=True)
            for pid in df_tr["participant_id"].unique():
                pm = np.where(df_tr["participant_id"].to_numpy() == pid)[0]
                perm = rng.permutation(pm)
                df_tr.loc[pm, "rating_valence"] = df_tr.loc[perm, "rating_valence"].to_numpy()
                df_tr.loc[pm, "rating_arousal"] = df_tr.loc[perm, "rating_arousal"].to_numpy()
            xt, xe = _preprocess_fit_transform(blocks_dev["tab_284"][tr_m], blocks_dev["tab_284"][ev_m], max_pca=None)
            s_tab = _fit_target_model("ridge_multitask", {"alpha": 2000.0}, xt, df_tr, stress_label(df_tr).to_numpy(int), xe)
            if reve_cs10_dev is not None:
                xr_t, xr_e = _preprocess_fit_transform(reve_cs10_dev[tr_m], reve_cs10_dev[ev_m], max_pca=128)
                s_rv = _fit_target_model("ridge_multitask", {"alpha": 2000.0}, xr_t, df_tr, stress_label(df_tr).to_numpy(int), xr_e)
                s_tab = 0.5 * (s_tab / max(float(np.std(s_tab)), 1e-6)) + 0.5 * (s_rv / max(float(np.std(s_rv)), 1e-6))
            oof_shuf[ev_m] = s_tab
    m_nc1, _ = evaluate_score(dev_df, y_dev, oof_shuf)
    controls["NC1_within_person_label_shuffle"] = m_nc1

    # NC2: Strictly pre-onset [-3, 0) s features ONLY (tc bins 0..2 + FM ref embeddings)
    oof_pre = np.full(len(dev_df), np.nan)
    for p in range(3):
        for t in range(3):
            tr_m, ev_m = (pf != p) & (tf != t), (pf == p) & (tf == t)
            df_tr = dev_df.loc[tr_m].reset_index(drop=True)
            xt, xe = _preprocess_fit_transform(pre_only_x[tr_m], pre_only_x[ev_m], max_pca=128)
            oof_pre[ev_m] = _fit_target_model(
                "ridge_multitask", {"alpha": 2000.0}, xt, df_tr, stress_label(df_tr).to_numpy(int), xe
            )
    m_nc2, _ = evaluate_score(dev_df, y_dev, oof_pre)
    controls["NC2_pre_onset_m3_0s_only"] = m_nc2
    print(
        f"  [CTRL] NC1_label_shuffle={m_nc1['within_person_auc']['mean']:.4f} {m_nc1['within_person_auc']['ci95']} | "
        f"NC2_pre_onset_only={m_nc2['within_person_auc']['mean']:.4f} {m_nc2['within_person_auc']['ci95']}",
        flush=True,
    )
    return controls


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
    dev_mask = (table["split"] == "dev").to_numpy()
    dev_df = table.loc[dev_mask].reset_index(drop=True)
    test_df = table.loc[~dev_mask].reset_index(drop=True)
    y_dev = stress_label(dev_df).to_numpy(int)

    # Build clean [-3, 10) s blocks separately on dev and test (NO cross-split leakage!)
    blocks_dev = build_rich_intraclip_blocks(dev_df)
    blocks_test = build_rich_intraclip_blocks(test_df)

    # Pre-onset [-3, 0) s ONLY matrix for NC2 sanity control
    pre_tc_cols = [c for c in dev_df.columns if c.startswith("tc_") and c.endswith(("_0", "_1", "_2"))]
    pre_parts: list[np.ndarray] = [dev_df[pre_tc_cols].to_numpy(np.float32)] if pre_tc_cols else []

    # Load ALL 5 Foundation Models (aligned on dev & test)
    fm_l2_dev: dict[str, np.ndarray] = {}
    fm_l2_test: dict[str, np.ndarray] = {}
    fm_std_dev: dict[str, np.ndarray] = {}
    fm_std_test: dict[str, np.ndarray] = {}

    if "reve_extra" in aux:
        re_d = dev_df[["trial_id"]].merge(aux["reve_extra"], on="trial_id", how="left", validate="1:1")
        re_t = test_df[["trial_id"]].merge(aux["reve_extra"], on="trial_id", how="left", validate="1:1")
        for key, pref in (("reve_cs10", "reve_cs_vid10_"), ("reve_ac2_interior46", "reve_ac2_")):
            cols = [c for c in re_d.columns if c.startswith(pref)]
            if cols:
                fm_l2_dev[key] = _l2_rows(re_d[cols].to_numpy(np.float32))
                fm_l2_test[key] = _l2_rows(re_t[cols].to_numpy(np.float32))

    for name in ("reve", "eegpt", "cbramod", "labram"):
        p_fm = args.data / f"fm_{name}.parquet"
        if not p_fm.is_file():
            continue
        raw_fm = pd.read_parquet(p_fm)
        d_fm = dev_df[["trial_id"]].merge(raw_fm, on="trial_id", how="left", validate="1:1")
        t_fm = test_df[["trial_id"]].merge(raw_fm, on="trial_id", how="left", validate="1:1")
        cr = [c for c in d_fm.columns if c.startswith(f"{name}_ref_")]
        ce = [c for c in d_fm.columns if c.startswith(f"{name}_early_")]
        cl = [c for c in d_fm.columns if c.startswith(f"{name}_late_")]
        if not (cr and ce and cl):
            continue
        zr_d, ze_d, zl_d = d_fm[cr].to_numpy(np.float32), d_fm[ce].to_numpy(np.float32), d_fm[cl].to_numpy(np.float32)
        zr_t, ze_t, zl_t = t_fm[cr].to_numpy(np.float32), t_fm[ce].to_numpy(np.float32), t_fm[cl].to_numpy(np.float32)
        if name in ("reve", "eegpt"):
            pre_parts.append(_l2_rows(zr_d))
        if name == "reve":
            fm_l2_dev["reve_p5"] = np.hstack([_l2_rows(ze_d), _l2_rows(zl_d), _l2_rows(zl_d - ze_d), _l2_rows(ze_d - zr_d), _l2_rows(zl_d - zr_d)]).astype(np.float32)
            fm_l2_test["reve_p5"] = np.hstack([_l2_rows(ze_t), _l2_rows(zl_t), _l2_rows(zl_t - ze_t), _l2_rows(ze_t - zr_t), _l2_rows(zl_t - zr_t)]).astype(np.float32)
            fm_std_dev["reve_delta"] = np.hstack([ze_d - zr_d, zl_d - zr_d, zl_d - ze_d]).astype(np.float32)
            fm_std_test["reve_delta"] = np.hstack([ze_t - zr_t, zl_t - zr_t, zl_t - ze_t]).astype(np.float32)
        else:
            # Standard column-z-scored [early, late, late-early] (R1 winning representation!)
            fm_std_dev[f"{name}_vid"] = np.hstack([ze_d, zl_d, zl_d - ze_d]).astype(np.float32)
            fm_std_test[f"{name}_vid"] = np.hstack([ze_t, zl_t, zl_t - ze_t]).astype(np.float32)
            fm_std_dev[f"{name}_delta"] = np.hstack([ze_d - zr_d, zl_d - zr_d, zl_d - ze_d]).astype(np.float32)
            fm_std_test[f"{name}_delta"] = np.hstack([ze_t - zr_t, zl_t - zr_t, zl_t - ze_t]).astype(np.float32)

    pre_only_x = np.hstack(pre_parts).astype(np.float32)

    # Load STRICTLY CLEAN [-3, 10) s GPU OOF + dev-trained test predictions (ZERO 15-s PhysioJEPA!)
    dev_oof_store: dict[str, np.ndarray] = {}
    test_pred_store: dict[str, np.ndarray] = {}
    per_fold_store: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = {}
    base_results: dict[str, Any] = {}

    gpu_loaded: list[str] = []
    for pq_name, cols in (
        ("jepa_preds.parquet", ["eegnet_ens_stress", "eeg_conformer_ens_stress"]),
        (
            "hillclimb_gpu_r1_preds.parquet",
            [
                "fb_riem_tsm_lin_blend",
                "fb_riem_tsm_rbf_blend",
                "fb_logpow62_lin_blend",
                "fb_logpow62_rbf_blend",
                "shallow_fbcsp_delta_v2_blend",
                "eegnet_multiscale_10s_v2_direct",
                "eegnet_multiscale_10s_v2_blend",
                "conformer_fbcsp_delta_v2_blend",
                "raw_eda_cnn_v2_blend",
                "raw_periph_mm_cnn_v2_va",
                "compact_mm_fbcsp_periph_v2_blend",
            ],
        ),
    ):
        p_pr = args.data / pq_name
        if not p_pr.is_file():
            print(f"  [WARN] missing optional parquet: {p_pr}", flush=True)
            continue
        raw_p = pd.read_parquet(p_pr)
        d_p = dev_df[["trial_id"]].merge(raw_p, on="trial_id", how="left", validate="1:1")
        t_p = test_df[["trial_id"]].merge(raw_p, on="trial_id", how="left", validate="1:1")
        for col in cols:
            if col not in d_p.columns:
                continue
            d_arr = d_p[col].to_numpy(float)
            t_arr = t_p[col].to_numpy(float)
            if np.isfinite(d_arr).mean() > 0.90 and np.isfinite(t_arr).mean() > 0.90:
                dev_oof_store[col] = d_arr
                test_pred_store[col] = t_arr
                gpu_loaded.append(col)
    print(f"Loaded {len(gpu_loaded)} clean [-3, 10) s GPU models with full dev+test coverage: {gpu_loaded}", flush=True)

    g_ridge = [{"alpha": a} for a in (100.0, 500.0, 2000.0, 10000.0)]
    g_rank = [{"C": c} for c in (1e-4, 1e-3, 1e-2, 1e-1)]
    g_emo = [{"C": c} for c in (0.005, 0.02, 0.08, 0.3)]
    g_hgb = [{"max_depth": 3, "l2": 30.0, "min_leaf": 60}, {"max_depth": 4, "l2": 50.0, "min_leaf": 80}]
    g_rf = [{"max_depth": 4, "min_samples_leaf": 35}]

    # Reference baselines
    oof_284, pf_284, te_284 = run_dev_and_test_model(dev_df, blocks_dev["tab_284"], blocks_test["tab_284"], None, y_dev, "ridge_va", g_ridge)
    m_284, pmap_284 = evaluate_score(dev_df, y_dev, oof_284)
    oof_b59, pf_b59, te_b59 = run_dev_and_test_model(dev_df, blocks_dev["body_59"], blocks_test["body_59"], None, y_dev, "ridge_va", g_ridge)
    m_b59, pmap_b59 = evaluate_score(dev_df, y_dev, oof_b59)
    dev_oof_store["ridge_va_284"], per_fold_store["ridge_va_284"], test_pred_store["ridge_va_284"] = oof_284, pf_284, te_284
    dev_oof_store["ridge_va_body59"], per_fold_store["ridge_va_body59"], test_pred_store["ridge_va_body59"] = oof_b59, pf_b59, te_b59
    base_results["ridge_va_284"], base_results["ridge_va_body59"] = m_284, m_b59
    refs: dict[str, dict[str, float]] = {"ridge_va_284": pmap_284, "ridge_va_body59": pmap_b59}

    # Benchmark: EEGNet + Body59 (50/50)
    te_eegnet_b59 = None
    oof_eegnet_b59 = None
    if "eegnet_ens_stress" in dev_oof_store:
        m_eb, oof_eegnet_b59, te_eegnet_b59, pmap_eb = eval_meta_dev_and_test(
            dev_df, y_dev, ["eegnet_ens_stress", "ridge_va_body59"], per_fold_store, dev_oof_store, test_pred_store, refs, mode="equal"
        )
        base_results["eegnet_plus_body59"] = m_eb
        refs["eegnet_plus_body59"] = pmap_eb
        print(
            f"[REF] ridge_va_284={m_284['within_person_auc']['mean']:.4f} (sf={m_284['same_fit_within_id_auc']['mean']:.4f}) | "
            f"eegnet+body59={m_eb['within_person_auc']['mean']:.4f}",
            flush=True,
        )

    # Evaluate loaded GPU models on dev
    for col in gpu_loaded:
        m_g, _ = evaluate_score(dev_df, y_dev, dev_oof_store[col], refs=refs)
        base_results[col] = m_g
        print(
            f"  [GPU ] {col:34s} | wp={m_g['within_person_auc']['mean']:.4f} "
            f"sf={m_g['same_fit_within_id_auc']['mean']:.4f} f1={m_g['macro_f1_calibrated']:.4f} "
            f"vs284={m_g['paired_gains']['ridge_va_284']['delta']:+.4f}",
            flush=True,
        )

    def _reg_cpu(name: str, oof: np.ndarray, pf_d: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]], te: np.ndarray) -> None:
        m, _ = evaluate_score(dev_df, y_dev, oof, refs=refs)
        base_results[name] = m
        dev_oof_store[name] = oof
        per_fold_store[name] = pf_d
        test_pred_store[name] = te
        print(
            f"  [BASE] {name:34s} | wp={m['within_person_auc']['mean']:.4f} "
            f"sf={m['same_fit_within_id_auc']['mean']:.4f} f1={m['macro_f1_calibrated']:.4f} "
            f"vs284={m['paired_gains']['ridge_va_284']['delta']:+.4f}",
            flush=True,
        )

    # A. Clean Peripheral, Handcrafted EEG, Cross-Modal, & Tabular Specialists
    tab_specs: list[tuple[str, str, int | None, str, list[dict[str, Any]]]] = [
        ("eda_rich_multitask", "eda_rich", None, "ridge_multitask", g_ridge),
        ("eda_rich_rank", "eda_rich", None, "rank_linear", g_rank),
        ("eda_rich_hgb", "eda_rich", None, "hgb_va", g_hgb),
        ("body_rich_multitask", "body_clean_rich", None, "ridge_multitask", g_ridge),
        ("body_rich_rank", "body_clean_rich", None, "rank_linear", g_rank),
        ("body_rich_hgb", "body_clean_rich", None, "hgb_va", g_hgb),
        ("eeg_tc_rich_multitask", "eeg_tc_rich", None, "ridge_multitask", g_ridge),
        ("xmodal_multitask", "xmodal_interact", None, "ridge_multitask", g_ridge),
        ("xmodal_rank", "xmodal_interact", None, "rank_linear", g_rank),
        ("tab_284_multitask", "tab_284", None, "ridge_multitask", g_ridge),
        ("tab_284_rank", "tab_284", 96, "rank_linear", g_rank),
        ("tab_284_prior_emo_risk", "tab_284", 64, "prior_emotion_risk", g_emo),
    ]
    for name, bkey, pk, kind, grid in tab_specs:
        oof, pf_d, te = run_dev_and_test_model(dev_df, blocks_dev[bkey], blocks_test[bkey], pk, y_dev, kind, grid)
        _reg_cpu(name, oof, pf_d, te)

    for name, bkey in (("body_rich_rbf_krr", "body_clean_rich"), ("xmodal_rbf_krr", "xmodal_interact")):
        oof, pf_d, te = run_dev_and_test_kernel(dev_df, blocks_dev[bkey], blocks_test[bkey], y_dev, kernel="rbf", standardize_cols=True)
        _reg_cpu(name, oof, pf_d, te)

    # B. Best Representation per Pretrained EEG Foundation Model
    for fm_k in ("reve_cs10", "reve_p5", "reve_ac2_interior46"):
        if fm_k in fm_l2_dev:
            oof_l, pf_l, te_l = run_dev_and_test_kernel(dev_df, fm_l2_dev[fm_k], fm_l2_test[fm_k], y_dev, kernel="linear")
            _reg_cpu(f"{fm_k}_lin", oof_l, pf_l, te_l)
            if fm_k in ("reve_cs10", "reve_p5"):
                oof_r, pf_r, te_r = run_dev_and_test_kernel(dev_df, fm_l2_dev[fm_k], fm_l2_test[fm_k], y_dev, kernel="rbf")
                _reg_cpu(f"{fm_k}_rbf", oof_r, pf_r, te_r)

    for fm_k, pk, kind, grid in (
        ("reve_delta", 128, "rank_linear", g_rank),
        ("reve_delta", 64, "rf", g_rf),
        ("eegpt_vid", 96, "ridge_multitask", g_ridge),
        ("eegpt_vid", 96, "rank_linear", g_rank),
        ("eegpt_delta", 64, "rf", g_rf),
        ("cbramod_vid", 96, "ridge_multitask", g_ridge),
        ("cbramod_vid", 96, "rank_linear", g_rank),
        ("labram_vid", 96, "rank_linear", g_rank),
    ):
        if fm_k in fm_std_dev:
            oof, pf_d, te = run_dev_and_test_model(dev_df, fm_std_dev[fm_k], fm_std_test[fm_k], pk, y_dev, kind, grid)
            _reg_cpu(f"{fm_k}_{kind}", oof, pf_d, te)

    # C. Build 6 Clean Orthogonal Signal Families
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
        "fam_fm_pretrained": [
            m
            for m in (
                "reve_cs10_lin",
                "reve_cs10_rbf",
                "reve_p5_lin",
                "reve_p5_rbf",
                "reve_ac2_interior46_lin",
                "reve_delta_rank_linear",
                "reve_delta_rf",
                "eegpt_vid_ridge_multitask",
                "eegpt_vid_rank_linear",
                "eegpt_delta_rf",
                "cbramod_vid_ridge_multitask",
                "cbramod_vid_rank_linear",
                "labram_vid_rank_linear",
            )
            if m in dev_oof_store
        ],
        "fam_gpu_riemannian": [
            m
            for m in (
                "fb_riem_tsm_lin_blend",
                "fb_riem_tsm_rbf_blend",
                "fb_logpow62_lin_blend",
                "fb_logpow62_rbf_blend",
            )
            if m in dev_oof_store
        ],
        "fam_gpu_raw_eeg_nn": [
            m
            for m in (
                "eegnet_ens_stress",
                "eeg_conformer_ens_stress",
                "shallow_fbcsp_delta_v2_blend",
                "eegnet_multiscale_10s_v2_direct",
                "conformer_fbcsp_delta_v2_blend",
            )
            if m in dev_oof_store
        ],
        "fam_gpu_raw_periph_mm": [
            m
            for m in (
                "raw_eda_cnn_v2_blend",
                "raw_periph_mm_cnn_v2_va",
                "compact_mm_fbcsp_periph_v2_blend",
            )
            if m in dev_oof_store
        ],
    }
    active_families: list[str] = []
    for fname, members in family_defs.items():
        valid_m = [m for m in members if m in dev_oof_store]
        if not valid_m:
            continue
        f_oof, f_pf, f_te = build_family_dev_and_test(dev_df, valid_m, per_fold_store, dev_oof_store, test_pred_store)
        _reg_cpu(fname, f_oof, f_pf, f_te)
        active_families.append(fname)

    # Pairwise within-person correlation across orthogonal families on dev
    fam_corr: dict[str, dict[str, float]] = {}
    for fa in active_families:
        fam_corr[fa] = {}
        for fb in active_families:
            va, vb = dev_oof_store[fa], dev_oof_store[fb]
            ok = np.isfinite(va) & np.isfinite(vb)
            fam_corr[fa][fb] = round(float(np.corrcoef(va[ok], vb[ok])[0, 1]), 4)

    # D. Master Meta-Ensembles on dev (STRICTLY dev-only selection!)
    top_spec_members = [
        m
        for m in (
            "eegnet_ens_stress",
            "eeg_conformer_ens_stress",
            "shallow_fbcsp_delta_v2_blend",
            "eegnet_multiscale_10s_v2_direct",
            "conformer_fbcsp_delta_v2_blend",
            "fb_riem_tsm_lin_blend",
            "fb_riem_tsm_rbf_blend",
            "fb_logpow62_lin_blend",
            "fb_logpow62_rbf_blend",
            "raw_eda_cnn_v2_blend",
            "raw_periph_mm_cnn_v2_va",
            "compact_mm_fbcsp_periph_v2_blend",
            "reve_cs10_lin",
            "reve_cs10_rbf",
            "reve_p5_lin",
            "reve_p5_rbf",
            "reve_delta_rank_linear",
            "eegpt_vid_ridge_multitask",
            "eegpt_vid_rank_linear",
            "cbramod_vid_ridge_multitask",
            "eda_rich_multitask",
            "eda_rich_rank",
            "body_rich_multitask",
            "body_rich_rank",
            "body_rich_rbf_krr",
            "xmodal_multitask",
            "xmodal_rank",
            "tab_284_rank",
            "tab_284_prior_emo_risk",
        )
        if m in dev_oof_store
    ]

    candidate_specs: dict[str, tuple[list[str], str, float, list[float] | None]] = {
        "master_all_families_equal_z": (active_families, "equal", 0.0, None),
        "master_all_families_reg_simplex": (active_families, "simplex", 0.12, None),
        "master_brain_body_50_50": (
            active_families,
            "fixed",
            0.0,
            [
                0.28 if f == "fam_peripheral"
                else 0.14 if f == "fam_gpu_raw_periph_mm"
                else 0.14 if f == "fam_tab_eeg_xmodal"
                else 0.18 if f == "fam_fm_pretrained"
                else 0.10 if f == "fam_gpu_riemannian"
                else 0.16
                for f in active_families
            ],
        ),
        "master_5fam_no_raw_periph_equal_z": (
            [f for f in active_families if f != "fam_gpu_raw_periph_mm"],
            "equal",
            0.0,
            None,
        ),
        "master_top_specialists_equal_z": (top_spec_members, "equal", 0.0, None),
        "master_top_specialists_reg_simplex": (top_spec_members, "simplex", 0.12, None),
    }

    meta_results: dict[str, Any] = {}
    meta_oofs: dict[str, np.ndarray] = {}
    meta_tests: dict[str, np.ndarray] = {}
    meta_pmaps: dict[str, dict[str, float]] = {}

    for cname, (mems, mode, l2_u, fw) in candidate_specs.items():
        if not mems:
            continue
        met, m_oof, m_te, m_pm = eval_meta_dev_and_test(
            dev_df, y_dev, mems, per_fold_store, dev_oof_store, test_pred_store, refs,
            mode=mode, l2_uniform=l2_u, fixed_weights=fw,
        )
        meta_results[cname] = met
        meta_oofs[cname] = m_oof
        meta_tests[cname] = m_te
        meta_pmaps[cname] = m_pm
        print(
            f"  [META] {cname:36s} | wp={met['within_person_auc']['mean']:.4f} {met['within_person_auc']['ci95']} "
            f"| sf={met['same_fit_within_id_auc']['mean']:.4f} | f1={met['macro_f1_calibrated']:.4f} "
            f"| vs284={met['paired_gains']['ridge_va_284']['delta']:+.4f}",
            flush=True,
        )

    # E. Leave-One-Family-Out (LOFO) Ablation on dev (relative to master_all_families_equal_z)
    lofo_results: dict[str, Any] = {}
    full_pm = meta_pmaps["master_all_families_equal_z"]
    for drop_f in active_families:
        kept = [f for f in active_families if f != drop_f]
        met_l, _, _, pm_l = eval_meta_dev_and_test(
            dev_df, y_dev, kept, per_fold_store, dev_oof_store, test_pred_store,
            {**refs, "full_6fam_equal_z": full_pm}, mode="equal"
        )
        lofo_results[f"drop_{drop_f}"] = met_l
        print(
            f"  [LOFO] drop {drop_f:26s} | wp={met_l['within_person_auc']['mean']:.4f} "
            f"| delta_vs_full={met_l['paired_gains']['full_6fam_equal_z']['delta']:+.4f} "
            f"{met_l['paired_gains']['full_6fam_equal_z']['ci95']}",
            flush=True,
        )

    # F. Sanity / Negative Controls on dev
    controls = run_sanity_controls(dev_df, y_dev, blocks_dev, fm_l2_dev.get("reve_cs10"), pre_only_x)

    # G. ONE SINGLE LOCKED OUT-OF-SAMPLE HOLDOUT VERIFICATION (NEVER USED FOR SELECTION!)
    winner_name = max(
        meta_results.keys(),
        key=lambda k: (
            meta_results[k]["within_person_auc"]["mean"],
            meta_results[k]["same_fit_within_id_auc"]["mean"],
        ),
    )
    winner_dev_oof = meta_oofs[winner_name]
    winner_test_pred = meta_tests[winner_name]
    thr_284 = _best_f1_thr(y_dev, oof_284)
    thr_win = _best_f1_thr(y_dev, winner_dev_oof)
    thr_eb = _best_f1_thr(y_dev, oof_eegnet_b59) if oof_eegnet_b59 is not None else 0.0

    print(f"\n=== LOCKED FINAL HOLDOUT VERIFICATION (dev winner = {winner_name}) ===", flush=True)
    holdout_results: dict[str, Any] = {
        "locked_dev_winner": winner_name,
        "winner_dev_within_person_auc": meta_results[winner_name]["within_person_auc"],
        "winner_dev_same_fit_auc": meta_results[winner_name]["same_fit_within_id_auc"],
        "frozen_dev_thresholds": {"ridge_va_284": round(thr_284, 4), "locked_winner": round(thr_win, 4)},
        "splits": {},
    }
    for sp_name in ("test_new_both", "test_new_person", "test_new_video"):
        m_sp = (test_df["split"] == sp_name).to_numpy()
        df_sp = test_df.loc[m_sp].reset_index(drop=True)
        res_284, pm_284 = evaluate_holdout_split(df_sp, te_284[m_sp], thr_284)
        sp_refs = {"ridge_va_284": pm_284}
        sp_entry: dict[str, Any] = {"ridge_va_284": res_284}
        if te_eegnet_b59 is not None:
            res_eb, pm_eb = evaluate_holdout_split(df_sp, te_eegnet_b59[m_sp], thr_eb, ref_maps=sp_refs)
            sp_entry["eegnet_plus_body59"] = res_eb
            sp_refs["eegnet_plus_body59"] = pm_eb
        res_win, _ = evaluate_holdout_split(df_sp, winner_test_pred[m_sp], thr_win, ref_maps=sp_refs)
        sp_entry["locked_winner"] = res_win
        holdout_results["splits"][sp_name] = sp_entry
        print(
            f"  [{sp_name:15s}] ridge284={res_284['within_person_auc']['mean']:.4f} {res_284['within_person_auc']['ci95']} | "
            f"winner={res_win['within_person_auc']['mean']:.4f} {res_win['within_person_auc']['ci95']} "
            f"(F1={res_win['macro_f1_frozen_thr']:.4f}, vs284={res_win['paired_gains']['ridge_va_284']['delta']:+.4f} "
            f"{res_win['paired_gains']['ridge_va_284']['ci95']})",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "study": "study12_hillclimb_master_final_clean_10s",
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "dev_n_trials": int(len(dev_df)),
        "dev_n_people": int(dev_df["participant_id"].nunique()),
        "window_policy": "strict_causal_[-3,10)s_only_zero_15s_physiojepa",
        "loaded_gpu_models": gpu_loaded,
        "family_definitions": {k: [m for m in v if m in dev_oof_store] for k, v in family_defs.items()},
        "family_correlation_dev": fam_corr,
        "base_models_dev": base_results,
        "meta_ensembles_dev": meta_results,
        "lofo_ablations_dev": lofo_results,
        "sanity_controls_dev": controls,
        "locked_holdout_verification": holdout_results,
    }
    out_path = args.out / "hillclimb_final_stack.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
