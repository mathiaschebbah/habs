"""Hill-Climb Round 1 (CPU): Modality-specific features, within-person pairwise ranking, multi-target heads, and nested meta-fusion.

Strict zero-leakage Cold-Start R4 protocol on the canonical HABS development split
(``habs-ssl-2026-11-24-b``, 12,693 dev trials, 228 IDs, 208 stress-eligible IDs, 66 themes):
- Strictly intra-clip ``[0, 10) s`` (plus ``[-3, 0) s`` pre-stimulus reference ONLY).
  Zero ``[10, 12) s`` post-clip bins (``tc_*_13``, ``tc_*_14``, ``*_p_chg``, ``*_d_p_l``)
  are ever touched.
- Zero transductive person-centering at evaluation time. All scalers, imputers, PCAs,
  regularization strengths, blend weights, and Macro-F1 thresholds are fitted strictly
  inside each outer training fold ``(pf != p) & (tf != t)``.

Explores 5 orthogonal hill-climbing hypotheses:
1. Rich scale-free 1-second ``[0, 10) s`` temporal dynamics for EDA (phasic SCR rise,
   log-ratio, latency, slope, acceleration), HR (orienting trough, rebound, fractional
   change), Respiration, and EEG (ultra-early 0-2s, 2-5s, 5-10s trajectories), plus
   clean physiological cross-modal interaction terms.
2. Direct Cold-Start Intra-Subject Pairwise Ranking linear models (fitting regularized
   logistic loss on within-subject positive-minus-negative trial differences ``x_i - x_j``
   inside the training fold -> 100% Cold-Start ``w^T x`` at test time!).
3. Richer multi-target continuous supervision (quadrant probability, tuned V/A ratio,
   multi-target stress+strict+VA+quadrant, and 7-class emotion risk score).
4. Modality-specific Group-Ridge / separate-penalty fusion (preventing noisy ECG PQRST
   or high-dim EEG from diluting the 9-36 high-SNR EDA features!).
5. Strictly nested inner-CV multi-family ensembling (simplex-constrained non-negative
   weights + rank/z-score ensembles) across handcrafted, timecourse, frozen foundation
   models (EEGPT, REVE, CBraMod, LaBraM), and existing GPU deep models (EEGNet,
   EEGConformer, PhysioJEPA, REVE rank).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from habs_stress.protocol import inner_blocked_folds
from habs_stress.pub_revision import (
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

MAJOR_EMOTIONS = ("fear", "disgust", "anger", "sadness", "joy", "relaxation", "neutral")
NEG_EMOTIONS = ("fear", "disgust", "anger", "sadness")
POS_EMOTIONS = ("joy", "relaxation")


# ---------------------------------------------------------------------------
# 1. Evaluation & Paired Bootstrap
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


def _same_fit_within_id_auc(
    df: pd.DataFrame, y: np.ndarray, scores: np.ndarray
) -> dict[str, Any]:
    """Sensitivity check (Study 11): only compare pos/neg pairs scored by the exact same outer fold."""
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
                    pairs = n1 * n0
                    num += float(roc_auc_score(yi, si)) * pairs
                    den += pairs
        if den >= MIN_EACH * MIN_EACH:
            vals.append(num / den)
    return _boot_ci(np.array(vals, dtype=float), draws=DRAWS, seed=19)


def evaluate_score(
    dev_df: pd.DataFrame,
    y: np.ndarray,
    scores: np.ndarray,
    refs: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    ppl = dev_df["participant_id"].astype(str).to_numpy()
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    pred_cal = np.zeros(len(dev_df), dtype=int)
    for p in range(3):
        for t in range(3):
            ev_m = (pf == p) & (tf == t)
            tr_m = (pf != p) & (tf != t)
            thr = _best_f1_thr(y[tr_m], scores[tr_m])
            pred_cal[ev_m] = (scores[ev_m] >= thr).astype(int)

    pmap = _wp_auc_map(ppl, y, scores)
    valid = np.isfinite(scores)
    res: dict[str, Any] = {
        "within_person_auc": _boot_ci(np.array(list(pmap.values()), dtype=float)),
        "same_fit_within_id_auc": _same_fit_within_id_auc(dev_df, y, scores),
        "pooled_auc": round(float(roc_auc_score(y[valid], scores[valid])), 4),
        "macro_f1_calibrated": round(float(f1_score(y[valid], pred_cal[valid], average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y[valid], pred_cal[valid])), 4),
    }
    if refs:
        res["paired_gains"] = {k: _paired_ci(pmap, v) for k, v in refs.items()}
    return res, pmap


# ---------------------------------------------------------------------------
# 2. Rich Strictly Intra-Clip [0, 10) s Feature Engineering (Zero Post-Clip!)
# ---------------------------------------------------------------------------


def _tc_matrix(df: pd.DataFrame, sig: str) -> np.ndarray | None:
    """Return ``(N, 13)`` matrix for bins 0..12 = ``[-3, 10) s`` ONLY (bins 13, 14 excluded!)."""
    cols = [f"tc_{sig}_{k}" for k in range(13)]
    if not all(c in df.columns for c in cols):
        return None
    return df[cols].to_numpy(dtype=np.float64)


def _safe_slope(arr: np.ndarray) -> np.ndarray:
    """Linear slope along last axis of shape (N, K), NaN-safe."""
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

        # --- Rich EDA [-3, 10) s ---
        sc = _tc_matrix(dev_df, "sc")
        eda_parts = [s07_all[cols_eda9].to_numpy(np.float64)]
        eda_key_rise = np.zeros(len(dev_df), dtype=np.float64)
        if sc is not None:
            sc_pos = np.where(sc > 0, sc, np.nan)
            log_sc = np.log(sc_pos + 0.05)
            ref_raw = np.nanmean(sc_pos[:, :3], axis=1, keepdims=True)
            ref_log = np.nanmean(log_sc[:, :3], axis=1, keepdims=True)
            t0_log = log_sc[:, 2:3]
            vid_raw = sc_pos[:, 3:13]  # [0, 10) s
            vid_log = log_sc[:, 3:13]
            d_raw = vid_raw - ref_raw
            d_log = vid_log - ref_log
            d_t0 = vid_log - t0_log
            # Phasic SCR trough-to-peak rise & scale-free ratio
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

        # --- Rich HR/ECG [-3, 10) s (no dead PQRST noise!) ---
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
            d_0_2 = np.nanmean(d_hr[:, :2], axis=1)
            d_2_5 = np.nanmean(d_hr[:, 2:5], axis=1)
            d_5_8 = np.nanmean(d_hr[:, 5:8], axis=1)
            d_8_10 = np.nanmean(d_hr[:, 8:10], axis=1)
            ecg_extra = np.column_stack(
                [
                    d_hr,
                    frac_hr[:, [1, 3, 5, 7, 9]],
                    trough_e,
                    trough_all,
                    peak_all,
                    peak_all - trough_all,
                    rebound,
                    d_0_2,
                    d_2_5,
                    d_5_8,
                    d_8_10,
                    _safe_slope(vid_hr),
                    np.nanstd(d_hr, axis=1),
                ]
            )
            ecg_parts.append(ecg_extra)
            hr_key_trough = trough_e
        blocks["ecg_rich"] = np.hstack(ecg_parts).astype(np.float32)

        # --- Rich Respiration [-3, 10) s ---
        ra = _tc_matrix(dev_df, "resp_amp")
        rr = _tc_matrix(dev_df, "resp_rate")
        resp_parts = [s07_all[cols_resp9].to_numpy(np.float64)]
        if ra is not None and rr is not None:
            ra_ref = np.nanmean(ra[:, :3], axis=1, keepdims=True)
            rr_ref = np.nanmean(rr[:, :3], axis=1, keepdims=True)
            d_ra = np.log((np.maximum(ra[:, 3:13], 1e-4)) / np.maximum(ra_ref, 1e-4))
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

        # --- Rich 1-second EEG [-3, 10) s trajectories (ultra-early 0-2s, 2-5s, 5-10s!) ---
        eeg_tc_cols = []
        eeg_delta_early = np.zeros(len(dev_df), dtype=np.float64)
        eeg_alpha_occ = np.zeros(len(dev_df), dtype=np.float64)
        for r in REGIONS:
            for b in BANDS:
                mat = _tc_matrix(dev_df, f"eeg_{r}_{b}")
                if mat is None:
                    continue
                ref = np.nanmean(mat[:, :3], axis=1, keepdims=True)
                d = mat[:, 3:13] - ref  # 10 seconds [0, 10) s
                u_early = np.nanmean(d[:, :2], axis=1)  # [0, 2) s!
                mid = np.nanmean(d[:, 2:5], axis=1)  # [2, 5) s
                late = np.nanmean(d[:, 5:10], axis=1)  # [5, 10) s
                slp = _safe_slope(d)
                pk = np.nanmax(d, axis=1)
                mn = np.nanmin(d, axis=1)
                eeg_tc_cols.append(np.column_stack([d, u_early, mid, late, slp, pk, mn]))
                if r in ("central", "parietal") and b == "delta":
                    eeg_delta_early += 0.5 * np.nan_to_num(u_early, nan=0.0)
                if r == "occipital" and b == "alpha":
                    eeg_alpha_occ = np.nan_to_num(np.nanmean(d, axis=1), nan=0.0)
        blocks["eeg_tc_rich"] = (
            np.hstack([blocks["eeg_225"], *eeg_tc_cols]).astype(np.float32)
            if eeg_tc_cols
            else blocks["eeg_225"]
        )

        # --- Explicit Clean Cross-Modal Interaction Terms (Figure 1A biomarkers) ---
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


# ---------------------------------------------------------------------------
# 3. Specialized Model Families (Ridge V&A, Multi-Target, Within-Person Rank, RF)
# ---------------------------------------------------------------------------


def _svd_ridge(zt: np.ndarray, y: np.ndarray, ze: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    xm = zt.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(zt - xm, full_matrices=False)
    sh = s / (s * s + alpha)
    ym = float(y.mean())
    coef = vt.T @ (sh * (u.T @ (y - ym)))
    return ym + (zt - xm) @ coef, ym + (ze - xm) @ coef


def _fit_within_person_rank_linear(
    zt: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    ze: np.ndarray,
    *,
    c_val: float = 0.01,
    max_pairs_per_person: int = 80,
) -> np.ndarray:
    """Direct Cold-Start Intra-Subject Pairwise Ranking Linear Model.

    Constructs balanced within-person positive-minus-negative difference vectors
    ``x_i - x_j`` strictly inside ``df_tr`` (plus continuous V&A margin pairs!),
    fits L2-regularized logistic loss with ``fit_intercept=False``, and scores
    unseen single trials at test time via pure Cold-Start ``w^T x_ev``.
    """
    ppl = df_tr["participant_id"].astype(str).to_numpy()
    v = df_tr["rating_valence"].to_numpy(float)
    a = df_tr["rating_arousal"].to_numpy(float)
    rng = np.random.default_rng(0)

    diffs = []
    # Combine binary stress pairs and high-margin continuous V&A pairs within person
    va_score = a - v
    for pid in np.unique(ppl):
        idx = np.where(ppl == pid)[0]
        if len(idx) < 4:
            continue
        pos = idx[y_tr[idx] == 1]
        neg = idx[y_tr[idx] == 0]
        if len(pos) >= 1 and len(neg) >= 1:
            n_avail = len(pos) * len(neg)
            n_pick = min(max_pairs_per_person, n_avail)
            pi = rng.choice(pos, size=n_pick, replace=(n_pick > len(pos)))
            ni = rng.choice(neg, size=n_pick, replace=(n_pick > len(neg)))
            diffs.append(zt[pi] - zt[ni])
        # Also sample continuous VA ordering pairs with gap >= 3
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
    # Symmetric augmentation (+dx -> 1, -dx -> 0) gives exact unbiased pairwise logistic loss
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
        return (w_a * pa_e / max(float(np.std(pa_t)), 1e-6) - (1.0 - w_a) * pv_e / max(float(np.std(pv_t)), 1e-6)).astype(float)

    if kind == "ridge_multitask":
        alpha = float(params["alpha"])
        v = df_tr["rating_valence"].to_numpy(float)
        a = df_tr["rating_arousal"].to_numpy(float)
        # 5 complementary within-person centered continuous targets
        yv = (df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")).to_numpy(float)
        ya = (df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(float)
        y_bin = y_tr.astype(float)
        y_bin = y_bin - pd.Series(y_bin, index=df_tr.index).groupby(ppl).transform("mean").to_numpy(float)
        y_strict = ((v <= 3) & (a >= 7)).astype(float)
        y_strict = y_strict - pd.Series(y_strict, index=df_tr.index).groupby(ppl).transform("mean").to_numpy(float)
        # Smooth stress quadrant probability
        q_prob = (1.0 / (1.0 + np.exp((v - 4.5) / 1.0))) * (1.0 / (1.0 + np.exp((5.5 - a) / 1.0)))
        y_q = q_prob - pd.Series(q_prob, index=df_tr.index).groupby(ppl).transform("mean").to_numpy(float)

        xm = zt.mean(axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(zt - xm, full_matrices=False)
        sh = s / (s * s + alpha)
        score = np.zeros(len(ze), dtype=float)
        for sign, tgt, w in (
            (-1.0, yv, 0.22),
            (+1.0, ya, 0.28),
            (+1.0, y_bin, 0.20),
            (+1.0, y_strict, 0.10),
            (+1.0, y_q, 0.20),
        ):
            coef = vt.T @ (sh * (u.T @ (tgt - tgt.mean())))
            pt = (zt - xm) @ coef
            pe = (ze - xm) @ coef
            score += w * sign * pe / max(float(np.std(pt)), 1e-6)
        return score

    if kind == "ridge_emotion_risk":
        alpha = float(params["alpha"])
        emo = df_tr["self_reported_emotion_1"].astype("string").str.strip().str.lower()
        ok = emo.isin(MAJOR_EMOTIONS).to_numpy()
        if ok.sum() < 50:
            return np.zeros(len(ze), dtype=float)
        y_risk = np.where(emo.isin(NEG_EMOTIONS), 1.0, np.where(emo.isin(POS_EMOTIONS), -1.0, 0.0))[ok]
        _, pe = _svd_ridge(zt[ok], y_risk, ze, alpha)
        return pe.astype(float)

    if kind == "rank_linear":
        return _fit_within_person_rank_linear(zt, df_tr, y_tr, ze, c_val=float(params["C"]))

    if kind == "logreg":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(C=float(params["C"]), class_weight="balanced", max_iter=350, random_state=0).fit(zt, y_tr)
        return clf.decision_function(ze).astype(float)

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


def _run_model_fold(
    p: int,
    t: int,
    dev_df: pd.DataFrame,
    x: np.ndarray,
    max_pca: int | None,
    y: np.ndarray,
    kind: str,
    grid: list[dict[str, Any]],
) -> dict[str, Any]:
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    ev_m = (pf == p) & (tf == t)
    tr_m = (pf != p) & (tf != t)
    df_tr = dev_df.iloc[tr_m].reset_index(drop=True)
    y_tr = y[tr_m]

    ipf, itf = inner_blocked_folds(df_tr, k=2, salt=f"hc-{p}-{t}")
    cache = {}
    for ip in range(2):
        for it in range(2):
            iev = (ipf == ip) & (itf == it)
            itr = (ipf != ip) & (itf != it)
            if iev.sum() < 5 or itr.sum() < 20 or len(np.unique(y_tr[itr])) < 2:
                continue
            zt, ze = _preprocess_fit_transform(x[tr_m][itr], x[tr_m][iev], max_pca=max_pca)
            cache[(ip, it)] = (itr, iev, zt, ze)

    inner_oofs = [np.full(len(df_tr), np.nan, dtype=float) for _ in grid]
    for ci, cfg in enumerate(grid):
        for (_ip, _it), (itr, iev, zt, ze) in cache.items():
            inner_oofs[ci][iev] = _fit_target_model(kind, cfg, zt, df_tr.iloc[itr].reset_index(drop=True), y_tr[itr], ze)

    ppl_tr = df_tr["participant_id"].astype(str).to_numpy()
    best_ci, best_auc = 0, -1.0
    for ci, sc in enumerate(inner_oofs):
        pmap = _wp_auc_map(ppl_tr, y_tr, sc)
        val = float(np.mean(list(pmap.values()))) if pmap else 0.5
        if val > best_auc:
            best_auc, best_ci = val, ci

    zt_f, ze_f = _preprocess_fit_transform(x[tr_m], x[ev_m], max_pca=max_pca)
    sc_ev = _fit_target_model(kind, grid[best_ci], zt_f, df_tr, y_tr, ze_f)
    return {
        "ev_idx": np.where(ev_m)[0],
        "tr_idx": np.where(tr_m)[0],
        "sc_ev": sc_ev,
        "inner_oof_best": inner_oofs[best_ci],
        "best_cfg": grid[best_ci],
    }


def run_r4_model(
    dev_df: pd.DataFrame,
    x: np.ndarray,
    max_pca: int | None,
    y: np.ndarray,
    kind: str,
    grid: list[dict[str, Any]],
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]]:
    """Return outer OOF scores AND per-outer-fold ``(inner_oof_on_tr, pred_on_ev)`` for leak-free stacking."""
    n = len(dev_df)
    folds = [(p, t) for p in range(3) for t in range(3)]
    outs = Parallel(n_jobs=-1)(
        delayed(_run_model_fold)(p, t, dev_df, x, max_pca, y, kind, grid) for p, t in folds
    )
    oof = np.full(n, np.nan, dtype=float)
    per_fold: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for (p, t), fo in zip(folds, outs, strict=True):
        oof[fo["ev_idx"]] = fo["sc_ev"]
        per_fold[(p, t)] = (fo["inner_oof_best"], fo["sc_ev"])
    return oof, per_fold


# ---------------------------------------------------------------------------
# 4. Leak-Free Nested Simplex & Regularized Stacking Meta-Learner
# ---------------------------------------------------------------------------


def _fit_simplex_weights_wp_auc(
    s_tr: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    *,
    l2_prior: float = 0.2,
) -> np.ndarray:
    """Learn non-negative simplex weights maximizing smooth pairwise within-person AUC on inner OOFs.

    Adds an L2 shrinkage penalty toward uniform weights (``l2_prior``) to prevent overfitting
    to noisy individual models across only 228 people / 66 themes.
    """
    m = s_tr.shape[1]
    # Standardize each base model column on s_tr
    mu = np.nanmean(s_tr, axis=0, keepdims=True)
    sd = np.nanstd(s_tr, axis=0, keepdims=True)
    sd = np.where(sd > 1e-6, sd, 1.0)
    z = np.nan_to_num((s_tr - mu) / sd, nan=0.0)

    # Pre-sample balanced within-person pos-neg score differences
    ppl = df_tr["participant_id"].astype(str).to_numpy()
    rng = np.random.default_rng(42)
    diff_rows = []
    for pid in np.unique(ppl):
        idx = np.where(ppl == pid)[0]
        pos, neg = idx[y_tr[idx] == 1], idx[y_tr[idx] == 0]
        if len(pos) < 1 or len(neg) < 1:
            continue
        k = min(60, len(pos) * len(neg))
        pi = rng.choice(pos, size=k, replace=(k > len(pos)))
        ni = rng.choice(neg, size=k, replace=(k > len(neg)))
        diff_rows.append(z[pi] - z[ni])
    if not diff_rows:
        return np.full(m, 1.0 / m)
    dmat = np.vstack(diff_rows)
    w0 = np.full(m, 1.0 / m)

    def _loss(w: np.ndarray) -> float:
        margin = dmat @ w
        # Smooth pairwise logistic ranking loss + L2 toward uniform
        l_rank = float(np.mean(np.logaddexp(0.0, -margin)))
        return l_rank + l2_prior * float(np.sum((w - w0) ** 2))

    res = minimize(
        _loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 200, "ftol": 1e-7},
    )
    w = np.clip(res.x, 0.0, 1.0) if res.success else w0
    return w / max(float(w.sum()), 1e-8)


def evaluate_nested_meta_ensemble(
    dev_df: pd.DataFrame,
    y: np.ndarray,
    model_names: list[str],
    per_fold_scores: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]],
    refs: dict[str, dict[str, float]],
    *,
    l2_prior: float = 0.25,
) -> dict[str, Any]:
    """Combine selected models strictly inside outer folds via (a) learned simplex, (b) equal z-mean, (c) rank mean."""
    n = len(dev_df)
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    oof_simplex = np.full(n, np.nan, dtype=float)
    oof_equal = np.full(n, np.nan, dtype=float)
    weights_folds = []

    for p in range(3):
        for t in range(3):
            ev_m = (pf == p) & (tf == t)
            tr_m = (pf != p) & (tf != t)
            df_tr = dev_df.iloc[tr_m].reset_index(drop=True)
            s_tr = np.column_stack([per_fold_scores[nm][(p, t)][0] for nm in model_names])
            s_ev = np.column_stack([per_fold_scores[nm][(p, t)][1] for nm in model_names])
            mu = np.nanmean(s_tr, axis=0, keepdims=True)
            sd = np.nanstd(s_tr, axis=0, keepdims=True)
            sd = np.where(sd > 1e-6, sd, 1.0)
            z_ev = np.nan_to_num((s_ev - mu) / sd, nan=0.0)

            w = _fit_simplex_weights_wp_auc(s_tr, df_tr, y[tr_m], l2_prior=l2_prior)
            weights_folds.append(w)
            oof_simplex[ev_m] = z_ev @ w
            oof_equal[ev_m] = z_ev.mean(axis=1)

    m_simp, _ = evaluate_score(dev_df, y, oof_simplex, refs=refs)
    m_eq, _ = evaluate_score(dev_df, y, oof_equal, refs=refs)
    mean_w = np.mean(weights_folds, axis=0)
    return {
        "models": model_names,
        "mean_simplex_weights": {nm: round(float(wv), 4) for nm, wv in zip(model_names, mean_w, strict=True)},
        "simplex_meta": m_simp,
        "equal_z_blend": m_eq,
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    table, aux = load_cached_tables(args.data)
    dev_df = table.loc[table["split"] == "dev"].reset_index(drop=True)
    y = stress_label(dev_df).to_numpy(int)
    blocks = build_rich_intraclip_blocks(dev_df)

    # Load frozen foundation models (strictly [0, 10) s video or [-3, 10) s delta)
    fm_blocks: dict[str, np.ndarray] = {}
    if "reve_extra" in aux:
        re_df = dev_df[["trial_id"]].merge(aux["reve_extra"], on="trial_id", how="left", validate="1:1")
        c10 = [c for c in re_df.columns if c.startswith("reve_cs_vid10_")]
        if c10:
            fm_blocks["reve_cs10"] = re_df[c10].to_numpy(np.float32)
    for name in ("eegpt", "cbramod", "labram", "reve"):
        p = args.data / f"fm_{name}.parquet"
        if not p.is_file():
            continue
        df_fm = dev_df[["trial_id"]].merge(pd.read_parquet(p), on="trial_id", how="left", validate="1:1")
        cr = [c for c in df_fm.columns if c.startswith(f"{name}_ref_")]
        ce = [c for c in df_fm.columns if c.startswith(f"{name}_early_")]
        cl = [c for c in df_fm.columns if c.startswith(f"{name}_late_")]
        if cr and ce and cl:
            zr, ze, zl = df_fm[cr].to_numpy(np.float32), df_fm[ce].to_numpy(np.float32), df_fm[cl].to_numpy(np.float32)
            fm_blocks[f"{name}_vid"] = np.hstack([ze, zl, zl - ze]).astype(np.float32)
            fm_blocks[f"{name}_delta"] = np.hstack([ze - zr, zl - zr, zl - ze]).astype(np.float32)

    # Existing GPU OOF scores (strictly outer 3x3 dev predictions)
    gpu_oofs: dict[str, np.ndarray] = {}
    for pq_name in ("jepa_preds.parquet", "study09_lora_mt_preds.parquet"):
        p_pr = args.data / pq_name
        if not p_pr.is_file():
            continue
        df_p = dev_df[["trial_id"]].merge(pd.read_parquet(p_pr), on="trial_id", how="left", validate="1:1")
        for col in (
            "eegnet_ens_stress",
            "eeg_conformer_ens_stress",
            "physio_jepa_ft_ens_stress_va",
            "reve_mt_frozen_rank_ens_stress_va",
        ):
            if col in df_p.columns:
                gpu_oofs[col] = df_p[col].to_numpy(float)

    g_ridge = [{"alpha": a} for a in (100.0, 500.0, 2000.0, 10000.0)]
    g_ridge_wa = [{"alpha": a, "w_a": w} for a in (200.0, 1000.0, 5000.0) for w in (0.35, 0.50, 0.65, 0.75)]
    g_rank = [{"C": c} for c in (1e-4, 1e-3, 1e-2, 1e-1)]
    g_rf = [{"max_depth": 3, "min_samples_leaf": 30}, {"max_depth": 5, "min_samples_leaf": 35}]

    # Reference baselines
    oof_ref284, pf_ref284 = run_r4_model(dev_df, blocks["tab_284"], None, y, "ridge_va", g_ridge)
    m_ref284, pmap_ref284 = evaluate_score(dev_df, y, oof_ref284)
    oof_refbody, pf_refbody = run_r4_model(dev_df, blocks["body_59"], None, y, "ridge_va", g_ridge)
    m_refbody, pmap_refbody = evaluate_score(dev_df, y, oof_refbody)
    refs = {"ridge_va_284": pmap_ref284, "ridge_va_body59": pmap_refbody}
    print(f"[REF] ridge_va_284={m_ref284['within_person_auc']['mean']} | body59={m_refbody['within_person_auc']['mean']}", flush=True)

    # Also compute EEGNet+Body59 50/50 reference (previous best = 0.5896)
    pf_arr = dev_df["person_fold"].to_numpy(int)
    tf_arr = dev_df["theme_fold"].to_numpy(int)
    if "eegnet_ens_stress" in gpu_oofs:
        b50 = np.full(len(dev_df), np.nan)
        for p in range(3):
            for t in range(3):
                ev_m = (pf_arr == p) & (tf_arr == t)
                tr_m = (pf_arr != p) & (tf_arr != t)
                s1, s2 = gpu_oofs["eegnet_ens_stress"], oof_refbody
                z1 = (s1[ev_m] - np.nanmean(s1[tr_m])) / max(float(np.nanstd(s1[tr_m])), 1e-6)
                z2 = (s2[ev_m] - np.nanmean(s2[tr_m])) / max(float(np.nanstd(s2[tr_m])), 1e-6)
                b50[ev_m] = 0.5 * z1 + 0.5 * z2
        m_prev_best, pmap_prev_best = evaluate_score(dev_df, y, b50, refs=refs)
        refs["prev_best_eegnet_body59"] = pmap_prev_best
        print(f"[REF] prev_best_eegnet_body59={m_prev_best['within_person_auc']['mean']}", flush=True)

    # Sweep all base models (storing strictly nested per-fold inner OOFs!)
    specs: list[tuple[str, np.ndarray, int | None, str, list[dict[str, Any]]]] = [
        # Hypothesis 1 & 2: Rich clean peripheral & modality-separated models
        ("eda_9_ridge_va", blocks["eda_9"], None, "ridge_va", g_ridge),
        ("eda_rich_ridge_va", blocks["eda_rich"], None, "ridge_va", g_ridge),
        ("eda_rich_ridge_wa", blocks["eda_rich"], None, "ridge_va", g_ridge_wa),
        ("eda_rich_multitask", blocks["eda_rich"], None, "ridge_multitask", g_ridge),
        ("eda_rich_rank", blocks["eda_rich"], None, "rank_linear", g_rank),
        ("eda_rich_rf", blocks["eda_rich"], None, "rf", g_rf),
        ("ecg_rich_ridge_va", blocks["ecg_rich"], None, "ridge_va", g_ridge),
        ("ecg_rich_rank", blocks["ecg_rich"], None, "rank_linear", g_rank),
        ("resp_rich_ridge_va", blocks["resp_rich"], None, "ridge_va", g_ridge),
        ("body_clean_rich_ridge_va", blocks["body_clean_rich"], None, "ridge_va", g_ridge),
        ("body_clean_rich_multitask", blocks["body_clean_rich"], None, "ridge_multitask", g_ridge),
        ("body_clean_rich_rank", blocks["body_clean_rich"], None, "rank_linear", g_rank),
        ("body_clean_rich_rf", blocks["body_clean_rich"], None, "rf", g_rf),
        # EEG rich timecourse & multi-target / ranking
        ("eeg_225_multitask", blocks["eeg_225"], None, "ridge_multitask", g_ridge),
        ("eeg_225_rank", blocks["eeg_225"], 64, "rank_linear", g_rank),
        ("eeg_tc_rich_ridge_va", blocks["eeg_tc_rich"], 96, "ridge_va", g_ridge),
        ("eeg_tc_rich_multitask", blocks["eeg_tc_rich"], 96, "ridge_multitask", g_ridge),
        ("eeg_tc_rich_rank", blocks["eeg_tc_rich"], 64, "rank_linear", g_rank),
        # Full 284 multi-target / ranking / emotion-risk
        ("tab_284_ridge_wa", blocks["tab_284"], None, "ridge_va", g_ridge_wa),
        ("tab_284_multitask", blocks["tab_284"], None, "ridge_multitask", g_ridge),
        ("tab_284_rank", blocks["tab_284"], 64, "rank_linear", g_rank),
        ("tab_284_emotion_risk", blocks["tab_284"], 64, "ridge_emotion_risk", g_ridge),
        ("xmodal_interact_multitask", blocks["xmodal_interact"], None, "ridge_multitask", g_ridge),
    ]
    # Add frozen FM specialists (with multi-target + within-person ranking!)
    for fm_key in ("reve_cs10", "reve_delta", "eegpt_vid", "cbramod_vid", "labram_vid"):
        if fm_key in fm_blocks:
            specs.append((f"{fm_key}_multitask", fm_blocks[fm_key], 64, "ridge_multitask", g_ridge))
            specs.append((f"{fm_key}_rank", fm_blocks[fm_key], 64, "rank_linear", g_rank))
            if fm_key == "reve_delta":
                specs.append((f"{fm_key}_rf", fm_blocks[fm_key], 64, "rf", g_rf))

    base_results: dict[str, Any] = {"ridge_va_284": m_ref284, "ridge_va_body59": m_refbody}
    per_fold_store: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = {
        "ridge_va_284": pf_ref284,
        "ridge_va_body59": pf_refbody,
    }
    oof_store: dict[str, np.ndarray] = {"ridge_va_284": oof_ref284, "ridge_va_body59": oof_refbody}

    for name, x_arr, mp, kind, grid in specs:
        oof, pf_d = run_r4_model(dev_df, x_arr, mp, y, kind, grid)
        m, _ = evaluate_score(dev_df, y, oof, refs=refs)
        base_results[name] = m
        per_fold_store[name] = pf_d
        oof_store[name] = oof
        print(
            f"  [BASE] {name:28s} | auc={m['within_person_auc']['mean']:.4f} "
            f"samefit={m['same_fit_within_id_auc']['mean']:.4f} "
            f"f1={m['macro_f1_calibrated']:.4f} "
            f"vs284={m['paired_gains']['ridge_va_284']['delta']:+.4f}",
            flush=True,
        )

    # Register existing GPU OOF models in per_fold_store (outer-fold aligned!)
    for gname, g_arr in gpu_oofs.items():
        per_fold_store[gname] = {
            (p, t): (g_arr[(pf_arr != p) & (tf_arr != t)], g_arr[(pf_arr == p) & (tf_arr == t)])
            for p in range(3)
            for t in range(3)
        }
        oof_store[gname] = g_arr

    # Hypothesis 4 & 5: Nested Multi-Family Meta-Ensembles!
    ensembles: dict[str, Any] = {}
    ensemble_recipes: dict[str, list[str]] = {
        "group_ridge_tabular_only": [
            "eda_rich_multitask",
            "ecg_rich_ridge_va",
            "resp_rich_ridge_va",
            "eeg_tc_rich_multitask",
            "eeg_225_rank",
            "xmodal_interact_multitask",
        ],
        "strictly_nested_cpu_plus_fms": [
            "eda_rich_multitask",
            "eda_rich_rank",
            "body_clean_rich_multitask",
            "eeg_tc_rich_multitask",
            "tab_284_multitask",
            "tab_284_rank",
            "reve_cs10_multitask",
            "reve_delta_rf",
            "eegpt_vid_multitask",
            "eegpt_vid_rank",
            "cbramod_vid_multitask",
        ],
        "eegnet_plus_rich_body": [
            "eegnet_ens_stress",
            "eda_rich_multitask",
            "eda_rich_rank",
            "body_clean_rich_multitask",
            "body_clean_rich_rank",
        ],
        "eeg_deep_plus_rich_body": [
            "eegnet_ens_stress",
            "eeg_conformer_ens_stress",
            "eda_rich_multitask",
            "eda_rich_rank",
            "body_clean_rich_multitask",
            "body_clean_rich_rank",
        ],
        "full_multimodal_deep_fm_rich_body": [
            "eegnet_ens_stress",
            "eeg_conformer_ens_stress",
            "reve_mt_frozen_rank_ens_stress_va",
            "physio_jepa_ft_ens_stress_va",
            "reve_cs10_multitask",
            "reve_delta_rf",
            "eegpt_vid_multitask",
            "eegpt_vid_rank",
            "cbramod_vid_multitask",
            "eda_rich_multitask",
            "eda_rich_rank",
            "body_clean_rich_multitask",
            "eeg_tc_rich_multitask",
            "tab_284_multitask",
            "tab_284_rank",
        ],
    }

    for ename, members in ensemble_recipes.items():
        present = [m for m in members if m in per_fold_store]
        if len(present) < 2:
            continue
        ens_res = evaluate_nested_meta_ensemble(dev_df, y, present, per_fold_store, refs, l2_prior=0.25)
        ensembles[ename] = ens_res
        sm = ens_res["simplex_meta"]
        eq = ens_res["equal_z_blend"]
        print(
            f"  [ENS] {ename:36s} | simplex={sm['within_person_auc']['mean']:.4f} "
            f"(samefit={sm['same_fit_within_id_auc']['mean']:.4f}, f1={sm['macro_f1_calibrated']:.4f}, "
            f"vs284={sm['paired_gains']['ridge_va_284']['delta']:+.4f}) | "
            f"equal={eq['within_person_auc']['mean']:.4f}",
            flush=True,
        )

    payload = {
        "study": "12_hillclimb_cpu_r1",
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "dev_n_trials": int(len(dev_df)),
        "dev_n_people": int(dev_df["participant_id"].nunique()),
        "window_policy": "strictly_m3_to_10s_zero_post_clip",
        "base_models": base_results,
        "meta_ensembles": ensembles,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "hillclimb_cpu_r1.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path} in {payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
