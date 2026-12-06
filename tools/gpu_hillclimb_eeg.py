"""HABS H100 GPU Hill-Climb Round 1: Strictly Causal [-3, 10) s Cold-Start R4 Models.

Trains and evaluates six complementary neural & geometric signal families strictly
on ``dev`` (``habs-ssl-2026-11-24-b``, 12,693 trials, 228 IDs, 66 themes) under
3x3 blocked ``person x theme`` outer CV and strict person-and-theme-disjoint
inner validation, discarding all post-clip ``[10, 12) s`` samples immediately:

1. ``FB_Riemannian_Causal_TSM``: 7-band 62x62 SPD covariance with per-trial
   causal Riemannian whitening ``C_ref^{-1/2} C_phase C_ref^{-1/2}`` and exact
   matrix logarithm tangent-space mapping (dual kernel Ridge V&A, GPU within-ID
   ranking linear head, and 62-channel causal log-bandpower rank head).
2. ``EEGNet_Delta_Rank`` (4 seeds): Compact depthwise-separable CNN over
   ``[-3, 10) s`` with causal baseline-referenced mean + log-variance deltas,
   EEG augmentations, and person-grouped intra-subject pairwise ranking + V&A.
3. ``ShallowFBCSPNet_Delta_Rank`` (4 seeds): Multi-scale filter-bank spatial
   CNN with quadratic log-variance oscillatory pooling (``x^2 -> pool -> log``)
   and causal baseline-referenced deltas.
4. ``MultiScale_EEGConformer_Delta_Rank`` (3 seeds): Dual linear + log-power
   convolutional patch stem + 2-layer Pre-Norm Transformer + causal ref deltas.
5. ``Raw_EDA_CNN_Rank`` & ``Raw_Periph_MM_CNN_Rank`` (4 seeds): Ultra-compact
   modality-separated raw peripheral 1D CNNs (EDA 16 Hz, ECG 128 Hz, Resp 16 Hz).
6. ``Compact_MM_EEGNet_Periph_Rank`` (3 seeds): Compact end-to-end gated
   multimodal fusion of ``EEGNet_Delta`` + raw peripheral CNNs with modality
   dropout and auxiliary unimodal supervision.

Predictions for held-out ``test_*`` splits are averaged across the 9 dev-trained
outer models and persisted ONLY to private Azure blob storage
(``features/hillclimb_gpu_r1_preds.parquet``) for final locked verification;
ZERO test metrics are computed or printed during hill-climbing.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from decoding import ssl_eval
from decoding.ssl_data import load_dataset_multimodal
from decoding.ssl_models import count_parameters
from decoding.study09_lora import (
    _internal_person_theme_val_split,
    intra_subject_ranking_loss,
    sample_person_grouped_batches,
)
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from habs_stress.protocol import inner_blocked_folds
from habs_stress.pub_revision import stress_label

EEG_FS = 128
RIEM_BANDS: tuple[tuple[str, float, float], ...] = (
    ("broad", 0.5, 45.0),
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("lbeta", 13.0, 20.0),
    ("hbeta", 20.0, 30.0),
    ("gamma", 30.0, 45.0),
)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _same_fit_within_id_auc(
    dev_df: pd.DataFrame, scores: np.ndarray, *, min_each: int = 2
) -> dict[str, Any]:
    """Study-11 sensitivity metric: per-person AUC strictly inside each (p, t) fit."""
    y = stress_label(dev_df).to_numpy(int)
    pids = dev_df["participant_id"].to_numpy()
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    per_person_cells: dict[str, list[float]] = {}
    for p in range(3):
        for t in range(3):
            m = (pf == p) & (tf == t) & np.isfinite(scores)
            for pid in np.unique(pids[m]):
                pm = m & (pids == pid)
                yp = y[pm]
                if (yp == 1).sum() >= min_each and (yp == 0).sum() >= min_each:
                    auc = float(roc_auc_score(yp, scores[pm]))
                    per_person_cells.setdefault(str(pid), []).append(auc)
    if not per_person_cells:
        return {"mean_auc": float("nan"), "ci95": [float("nan"), float("nan")], "n_people": 0}
    vals = np.array([float(np.mean(v)) for v in per_person_cells.values()], dtype=np.float64)
    rng = np.random.default_rng(42)
    boots = rng.choice(vals, size=(2000, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean_auc": round(float(vals.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_people": int(len(vals)),
    }


def _evaluate_score(
    dev_df: pd.DataFrame,
    scores: np.ndarray,
    ref_pp: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    y = stress_label(dev_df).to_numpy(int)
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    res = ssl_eval.evaluate_stress(dev_df, pd.Series(scores, index=dev_df.index), return_per_person=True)
    pp = res.pop("_per_person")
    pred_cal = np.zeros(len(dev_df), dtype=int)
    for p in range(3):
        for t in range(3):
            ev_m = (pf == p) & (tf == t)
            tr_m = (pf != p) & (tf != t)
            thr = _best_macro_f1_threshold(y[tr_m], scores[tr_m])
            pred_cal[ev_m] = (scores[ev_m] >= thr).astype(int)
    valid = np.isfinite(scores)
    res["within_id_auc"] = res["stress"]["auc"]
    res["same_fit"] = _same_fit_within_id_auc(dev_df, scores)
    res["macro_f1_calibrated"] = round(
        float(f1_score(y[valid], pred_cal[valid], average="macro", zero_division=0)), 4
    )
    res["balanced_accuracy"] = round(float(balanced_accuracy_score(y[valid], pred_cal[valid])), 4)
    res["pooled_auc"] = round(float(roc_auc_score(y[valid], scores[valid])), 4)
    if ref_pp is not None:
        res["paired_vs_ref"] = ssl_eval.paired_gain_ci(pp, ref_pp)
    return res, pp


def _within_id_auc_subset(y: np.ndarray, scores: np.ndarray, p_codes: np.ndarray) -> float:
    aucs: list[float] = []
    for p in np.unique(p_codes):
        m = p_codes == p
        yp = y[m]
        if (yp == 1).sum() >= 2 and (yp == 0).sum() >= 2:
            aucs.append(float(roc_auc_score(yp, scores[m])))
    return float(np.mean(aucs)) if aucs else 0.5


def _make_targets(df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, ...]:
    sub = df.iloc[idx]
    ys = stress_label(sub).to_numpy(np.float32)
    ppl = sub["participant_id"]
    vr = sub["rating_valence"].to_numpy(np.float32)
    ar = sub["rating_arousal"].to_numpy(np.float32)
    yv = (sub["rating_valence"] - sub["rating_valence"].groupby(ppl).transform("mean")).to_numpy(np.float32)
    ya = (sub["rating_arousal"] - sub["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(np.float32)
    yv = yv / max(float(np.std(yv)), 1e-4)
    ya = ya / max(float(np.std(ya)), 1e-4)
    # Continuous within-person stress axis (higher arousal, lower valence)
    y_rank = (ar - vr).astype(np.float32)
    pc = ppl.astype("category").cat.codes.to_numpy(np.int64)
    return ys, yv, ya, y_rank, pc


# ---------------------------------------------------------------------------
# 1. Filter-Bank Causal Pre-Whitened Riemannian Tangent Space Mapping
# ---------------------------------------------------------------------------


def _cosine_band_mask(n_samples: int, fs: float, lo: float, hi: float, device: torch.device) -> torch.Tensor:
    freqs = torch.fft.rfftfreq(n_samples, d=1.0 / fs, device=device)
    tw = max(0.35, min(1.5, 0.15 * (hi - lo)))
    mask = torch.zeros_like(freqs)
    inside = (freqs >= lo) & (freqs <= hi)
    mask[inside] = 1.0
    if lo > 0.5:
        lo_ramp = (freqs >= max(0.0, lo - tw)) & (freqs < lo)
        mask[lo_ramp] = 0.5 * (1.0 + torch.cos(math.pi * (lo - freqs[lo_ramp]) / tw))
    hi_ramp = (freqs > hi) & (freqs <= hi + tw)
    mask[hi_ramp] = 0.5 * (1.0 + torch.cos(math.pi * (freqs[hi_ramp] - hi) / tw))
    return mask


def _shrink_cov(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Compute trace-scaled Ledoit-style shrinkage covariance ``(B, C, C)``."""
    x_c = x - x.mean(dim=-1, keepdim=True)
    cov = torch.bmm(x_c, x_c.transpose(1, 2)) / max(1, x.shape[-1] - 1)
    c_dim = cov.shape[-1]
    tr = cov.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(c_dim)
    eye = torch.eye(c_dim, device=cov.device, dtype=cov.dtype).unsqueeze(0)
    return (1.0 - lam) * cov + (lam * tr.clamp(min=1e-4)).view(-1, 1, 1) * eye + 1e-4 * eye


def _spd_inv_sqrt(cov: torch.Tensor) -> torch.Tensor:
    evals, evecs = torch.linalg.eigh(cov)
    inv_s = evals.clamp(min=1e-5).rsqrt()
    return torch.bmm(evecs * inv_s.unsqueeze(1), evecs.transpose(1, 2))


def _spd_logm(mat: torch.Tensor) -> torch.Tensor:
    sym = 0.5 * (mat + mat.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(sym)
    log_e = evals.clamp(min=1e-5).log()
    return torch.bmm(evecs * log_e.unsqueeze(1), evecs.transpose(1, 2))


def extract_causal_riemannian_features(
    eeg_13s: np.ndarray, device: torch.device, batch_size: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal pre-whitened Riemannian tangent vectors + 62-ch log-power deltas.

    Strictly separates ``ref = [-3, 0) s`` (384 samples) and ``clip = [0, 10) s``
    (1,280 samples) BEFORE FFT bandpass filtering so zero post-onset energy can
    bleed backwards into the pre-stimulus reference.
    """
    n_trials, n_ch, _, _ = eeg_13s.shape
    tri_r, tri_c = torch.triu_indices(n_ch, n_ch, device=device)
    tri_w = torch.where(tri_r == tri_c, 1.0, math.sqrt(2.0)).to(device=device, dtype=torch.float32)
    n_tri = int(tri_r.numel())
    n_bands = len(RIEM_BANDS)

    # 3 whitened phases (early/ref, late/ref, late/early) x 7 bands
    tsm_out = np.zeros((n_trials, n_bands * 3, n_tri), dtype=np.float16)
    # 62-ch log-power deltas (early-ref, late-ref, late-early, clip-ref) x 7 bands
    pow_out = np.zeros((n_trials, n_bands * 4 * n_ch), dtype=np.float32)

    ref_masks = [_cosine_band_mask(3 * EEG_FS, EEG_FS, lo, hi, device) for _, lo, hi in RIEM_BANDS]
    clip_masks = [_cosine_band_mask(10 * EEG_FS, EEG_FS, lo, hi, device) for _, lo, hi in RIEM_BANDS]

    with torch.inference_mode():
        for s in range(0, n_trials, batch_size):
            e = min(n_trials, s + batch_size)
            raw = torch.from_numpy(eeg_13s[s:e]).to(device=device, dtype=torch.float32)
            x_ref = raw[:, :, :3, :].reshape(e - s, n_ch, 3 * EEG_FS)
            x_clip = raw[:, :, 3:13, :].reshape(e - s, n_ch, 10 * EEG_FS)
            f_ref = torch.fft.rfft(x_ref, dim=-1)
            f_clip = torch.fft.rfft(x_clip, dim=-1)

            pow_chunks: list[torch.Tensor] = []
            for b_idx in range(n_bands):
                xr = torch.fft.irfft(f_ref * ref_masks[b_idx], n=3 * EEG_FS, dim=-1)
                xc = torch.fft.irfft(f_clip * clip_masks[b_idx], n=10 * EEG_FS, dim=-1)
                xe = xc[:, :, : 5 * EEG_FS]
                xl = xc[:, :, 5 * EEG_FS :]

                # 62-ch causal log-power deltas (guard blanked ref windows)
                ref_ok = xr.var(dim=-1, unbiased=False).mean(dim=-1) > 1e-4
                pr = xr.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                pe = xe.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                pl = xl.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                pc = xc.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                rmask = ref_ok.float().unsqueeze(-1)
                pow_chunks.extend([(pe - pr) * rmask, (pl - pr) * rmask, (pl - pe) * rmask, (pc - pr) * rmask])

                # Causal Riemannian whitening on SPD(62)
                c_ref = _shrink_cov(xr, lam=0.12)
                c_early = _shrink_cov(xe, lam=0.06)
                c_late = _shrink_cov(xl, lam=0.06)

                inv_ref = _spd_inv_sqrt(c_ref)
                inv_early = _spd_inv_sqrt(c_early)
                w_er = torch.bmm(torch.bmm(inv_ref, c_early), inv_ref)
                w_lr = torch.bmm(torch.bmm(inv_ref, c_late), inv_ref)
                w_le = torch.bmm(torch.bmm(inv_early, c_late), inv_early)

                for ph_idx, w_mat in enumerate((w_er, w_lr, w_le)):
                    lm = _spd_logm(w_mat)
                    vec = (lm[:, tri_r, tri_c] * tri_w) * rmask
                    tsm_out[s:e, b_idx * 3 + ph_idx] = vec.clamp(-8.0, 8.0).to(torch.float16).cpu().numpy()

            pow_out[s:e] = torch.cat(pow_chunks, dim=-1).clamp(-8.0, 8.0).cpu().numpy()

    return tsm_out.reshape(n_trials, -1), pow_out


def _gpu_dual_ridge_cv(
    x_tr: torch.Tensor,
    y_s: np.ndarray,
    y_v: np.ndarray,
    y_a: np.ndarray,
    df_tr: pd.DataFrame,
    x_ev: torch.Tensor,
    x_test: torch.Tensor,
    alphas: tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0),
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """Exact dual kernel Ridge on GPU with strict inner 3x3 person x theme CV."""
    device = x_tr.device
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
    z_tr = ((x_tr - mu) / sd).clamp(-6.0, 6.0)
    z_ev = ((x_ev - mu) / sd).clamp(-6.0, 6.0)
    z_te = ((x_test - mu) / sd).clamp(-6.0, 6.0)

    k_tr = z_tr @ z_tr.T
    ipf, itf = inner_blocked_folds(df_tr, k=3, salt="riem-inner")
    y_mat = torch.from_numpy(np.column_stack([y_s - y_s.mean(), y_v, y_a])).to(device=device, dtype=torch.float32)

    # Inner blocked 3x3 CV to pick alpha by within-ID AUC of V&A score
    oof_in = {a: np.zeros((len(df_tr), 3), dtype=np.float32) for a in alphas}
    for p in range(3):
        for t in range(3):
            tr_i = np.where((ipf != p) & (itf != t))[0]
            ev_i = np.where((ipf == p) & (itf == t))[0]
            tr_t = torch.from_numpy(tr_i).to(device)
            ev_t = torch.from_numpy(ev_i).to(device)
            k_sub = k_tr.index_select(0, tr_t).index_select(1, tr_t)
            k_cross = k_tr.index_select(0, ev_t).index_select(1, tr_t)
            evals, evecs = torch.linalg.eigh(k_sub)
            evals = evals.clamp(min=0.0)
            uy = evecs.T @ y_mat.index_select(0, tr_t)
            ku = k_cross @ evecs
            for a in alphas:
                preds = ku @ (uy / (evals + a).unsqueeze(1))
                oof_in[a][ev_i] = preds.cpu().numpy()

    y_bin = y_s.astype(int)
    pc = df_tr["participant_id"].astype("category").cat.codes.to_numpy(np.int64)
    best_a, best_auc = alphas[len(alphas) // 2], -1.0
    for a in alphas:
        pv, pa = oof_in[a][:, 1], oof_in[a][:, 2]
        sc = pa / max(float(np.std(pa)), 1e-6) - pv / max(float(np.std(pv)), 1e-6)
        auc = _within_id_auc_subset(y_bin, sc, pc)
        if auc > best_auc:
            best_auc = auc
            best_a = a

    # Refit on full outer train fold at best_a
    evals, evecs = torch.linalg.eigh(k_tr)
    evals = evals.clamp(min=0.0)
    coef = evecs @ ((evecs.T @ y_mat) / (evals + best_a).unsqueeze(1))

    def _pred(z_q: torch.Tensor) -> dict[str, np.ndarray]:
        out = ((z_q @ z_tr.T) @ coef).cpu().numpy()
        return {"direct": out[:, 0], "v": out[:, 1], "a": out[:, 2]}

    ev_d = _pred(z_ev)
    te_d = _pred(z_te)
    # Standardize V & A using inner OOF SDs strictly from train fold
    sd_v = max(float(np.std(oof_in[best_a][:, 1])), 1e-6)
    sd_a = max(float(np.std(oof_in[best_a][:, 2])), 1e-6)
    sd_d = max(float(np.std(oof_in[best_a][:, 0])), 1e-6)
    for d_out in (ev_d, te_d):
        d_out["va"] = d_out["a"] / sd_a - d_out["v"] / sd_v
        d_out["blend"] = 0.5 * (d_out["direct"] / sd_d) + 0.5 * (d_out["va"] / math.sqrt(2.0))
    return ev_d, te_d, float(best_a)


def _gpu_rank_linear_on_features(
    x_tr: torch.Tensor,
    df_tr: pd.DataFrame,
    x_ev: torch.Tensor,
    x_test: torch.Tensor,
    *,
    max_rank: int = 512,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Train an L2-regularized within-ID ranking + multitask linear head on GPU."""
    _set_seed(seed)
    device = x_tr.device
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
    z_tr = ((x_tr - mu) / sd).clamp(-6.0, 6.0)
    z_ev = ((x_ev - mu) / sd).clamp(-6.0, 6.0)
    z_te = ((x_test - mu) / sd).clamp(-6.0, 6.0)

    # Exact dual SVD compression when D > max_rank (strictly fit on train fold!)
    if z_tr.shape[1] > max_rank:
        k_tr = z_tr @ z_tr.T
        evals, evecs = torch.linalg.eigh(k_tr)
        k_keep = min(max_rank, int((evals > 1e-3).sum().item()))
        top_e = evals[-k_keep:].clamp(min=1e-4)
        top_u = evecs[:, -k_keep:]
        # Right singular basis V = Z^T U S^{-1}
        basis = (z_tr.T @ top_u) * top_e.rsqrt().unsqueeze(0)
        f_tr = top_u * top_e.sqrt().unsqueeze(0)
        f_ev = z_ev @ basis
        f_te = z_te @ basis
    else:
        f_tr, f_ev, f_te = z_tr, z_ev, z_te

    # Re-scale projected components gently by global RMS so WD is isotropic
    scale = f_tr.pow(2).mean().sqrt().clamp(min=1e-4)
    f_tr, f_ev, f_te = f_tr / scale, f_ev / scale, f_te / scale

    tr_local = np.arange(len(df_tr))
    tr_sub, val_sub = _internal_person_theme_val_split(df_tr, tr_local, seed)
    ys_tr, yv_tr, ya_tr, yr_tr, pc_tr = _make_targets(df_tr, tr_sub)
    ys_va, _, _, _, pc_va = _make_targets(df_tr, val_sub)

    best_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    d_in = f_tr.shape[1]
    pos_rate = float(np.clip(ys_tr.mean(), 0.05, 0.95))
    pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device)

    for wd in (0.15, 0.5, 1.5, 4.0):
        head = nn.Linear(d_in, 3).to(device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=wd)
        rng = np.random.default_rng(seed + int(wd * 100))
        for _ in range(18):
            head.train()
            for bi in sample_person_grouped_batches(
                tr_sub, pc_tr, rng, people_per_batch=16, trials_per_person=10
            ):
                xb = f_tr[tr_sub[bi]]
                ts = torch.from_numpy(ys_tr[bi]).to(device)
                tv = torch.from_numpy(yv_tr[bi]).to(device)
                ta = torch.from_numpy(ya_tr[bi]).to(device)
                tr_rk = torch.from_numpy(yr_tr[bi]).to(device)
                tp = torch.from_numpy(pc_tr[bi]).to(device)
                opt.zero_grad(set_to_none=True)
                out = head(F.dropout(xb, p=0.25, training=True))
                s_log, v_p, a_p = out[:, 0], out[:, 1], out[:, 2]
                loss = (
                    0.65 * intra_subject_ranking_loss(s_log, ts, tp, min_gap=0.5)
                    + 0.35 * F.binary_cross_entropy_with_logits(s_log, ts, pos_weight=pos_w)
                    + 0.45 * F.smooth_l1_loss(v_p, tv)
                    + 0.45 * F.smooth_l1_loss(a_p, ta)
                    + 0.25 * intra_subject_ranking_loss(a_p - v_p, tr_rk, tp, min_gap=2.0)
                )
                loss.backward()
                opt.step()
            head.eval()
            with torch.inference_mode():
                vo = head(f_tr[val_sub]).cpu().numpy()
            auc_d = _within_id_auc_subset(ys_va.astype(int), vo[:, 0], pc_va)
            va_sc = vo[:, 2] / max(float(np.std(vo[:, 2])), 1e-6) - vo[:, 1] / max(float(np.std(vo[:, 1])), 1e-6)
            auc_va = _within_id_auc_subset(ys_va.astype(int), va_sc, pc_va)
            score = 0.5 * (auc_d + auc_va)
            if score > best_auc:
                best_auc = score
                best_state = copy.deepcopy(head.state_dict())

    head = nn.Linear(d_in, 3).to(device)
    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        vo = head(f_tr[val_sub]).cpu().numpy()
        eo = head(f_ev).cpu().numpy()
        to = head(f_te).cpu().numpy()
    sd_v = max(float(np.std(vo[:, 1])), 1e-6)
    sd_a = max(float(np.std(vo[:, 2])), 1e-6)
    sd_d = max(float(np.std(vo[:, 0])), 1e-6)

    def _pack(arr: np.ndarray) -> dict[str, np.ndarray]:
        va = arr[:, 2] / sd_a - arr[:, 1] / sd_v
        return {
            "direct": arr[:, 0],
            "v": arr[:, 1],
            "a": arr[:, 2],
            "va": va,
            "blend": 0.5 * (arr[:, 0] / sd_d) + 0.5 * (va / math.sqrt(2.0)),
        }

    return _pack(eo), _pack(to)


# ---------------------------------------------------------------------------
# 2. Neural Architectures (Strictly Causal [-3, 10) s)
# ---------------------------------------------------------------------------


def _augment_eeg_13s(x: torch.Tensor) -> torch.Tensor:
    """Light, label-preserving EEG augmentations during training on ``(B, 62, 1664)``."""
    bsz, n_ch, _ = x.shape
    # Multiplicative channel gain jitter (1 +/- 0.10)
    gain = 1.0 + 0.10 * torch.randn((bsz, n_ch, 1), device=x.device, dtype=x.dtype)
    x = x * gain
    # Random channel dropout (p=0.10)
    ch_keep = (torch.rand((bsz, n_ch, 1), device=x.device) > 0.10).to(x.dtype) / 0.90
    x = x * ch_keep
    # Small additive sensor noise
    x = x + 0.05 * torch.randn_like(x)
    # Small temporal shift inside the clip [3*128:] only (keeps onset causal)
    shift = int(torch.randint(-8, 9, (1,)).item())
    if shift != 0:
        clip = torch.roll(x[:, :, 3 * EEG_FS :], shifts=shift, dims=-1)
        x = torch.cat([x[:, :, : 3 * EEG_FS], clip], dim=-1)
    return x


def _augment_periph_13s(
    ecg: torch.Tensor, eda: torch.Tensor, resp: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ecg = ecg * (1.0 + 0.08 * torch.randn((ecg.shape[0], ecg.shape[1], 1), device=ecg.device)) + 0.03 * torch.randn_like(ecg)
    eda = eda * (1.0 + 0.08 * torch.randn((eda.shape[0], eda.shape[1], 1), device=eda.device)) + 0.02 * torch.randn_like(eda)
    resp = resp * (1.0 + 0.08 * torch.randn((resp.shape[0], resp.shape[1], 1), device=resp.device)) + 0.03 * torch.randn_like(resp)
    return ecg, eda, resp


def _causal_phase_pool_mean_logvar(h: torch.Tensor) -> torch.Tensor:
    """Pool ``(B, C, T)`` spanning 13 s ``[-3, 10)`` into causal ref/early/late deltas."""
    t_len = h.shape[-1]
    i_ref = max(1, round(t_len * 3.0 / 13.0))
    i_mid = max(i_ref + 1, round(t_len * 8.0 / 13.0))
    hr, he, hl = h[:, :, :i_ref], h[:, :, i_ref:i_mid], h[:, :, i_mid:]
    mr, me, ml = hr.mean(dim=-1), he.mean(dim=-1), hl.mean(dim=-1)
    vr = hr.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
    ve = he.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
    vl = hl.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
    return torch.cat([me - mr, ml - mr, ml - me, me, ml, ve - vr, vl - vr, vl - ve], dim=-1)


class EEGNetDelta(nn.Module):
    """Upgraded EEGNet over ``[-3, 10) s`` with causal baseline-referenced mean + log-var pooling."""

    def __init__(
        self,
        n_chans: int = 62,
        f1: int = 12,
        d_mult: int = 2,
        f2: int = 24,
        kernel_length: int = 63,
        dropout: float = 0.40,
    ) -> None:
        super().__init__()
        self.n_chans = n_chans
        self.f1 = f1
        self.temp_conv = nn.Conv1d(1, f1, kernel_length, padding=kernel_length // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(f1)
        self.block1_post = nn.Sequential(
            nn.Conv1d(f1 * n_chans, f1 * d_mult, 1, groups=f1, bias=False),
            nn.BatchNorm1d(f1 * d_mult),
            nn.ELU(),
            nn.AvgPool1d(4),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(f1 * d_mult, f1 * d_mult, 15, padding=7, groups=f1 * d_mult, bias=False),
            nn.Conv1d(f1 * d_mult, f2, 1, bias=False),
            nn.BatchNorm1d(f2),
            nn.ELU(),
            nn.AvgPool1d(8),
            nn.Dropout(dropout),
        )
        self.embed_dim = f2 * 8
        self.norm = nn.LayerNorm(self.embed_dim)
        self.drop = nn.Dropout(0.30)
        self.head = nn.Linear(self.embed_dim, 3)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_ch, t_len = x.shape
        h = self.temp_conv(x.reshape(bsz * n_ch, 1, t_len))
        h = h.reshape(bsz, n_ch, self.f1, t_len).permute(0, 2, 1, 3).contiguous()
        h = self.bn1(h).reshape(bsz, self.f1 * n_ch, t_len)
        h = self.block1_post(h)
        h = self.block2(h)
        return self.norm(_causal_phase_pool_mean_logvar(h))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encode(x)
        out = self.head(self.drop(z))
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "embed": z}


class ShallowFBCSPNetDelta(nn.Module):
    """Multi-scale filter-bank spatial CNN with quadratic log-variance oscillatory pooling."""

    def __init__(self, n_chans: int = 62, n_per_scale: int = 10, dropout: float = 0.45) -> None:
        super().__init__()
        self.n_chans = n_chans
        self.n_per_scale = n_per_scale
        self.t_fast = nn.Conv1d(1, n_per_scale, 13, padding=6, bias=False)
        self.t_mid = nn.Conv1d(1, n_per_scale, 25, padding=12, bias=False)
        self.t_slow = nn.Conv1d(1, n_per_scale, 51, padding=25, bias=False)
        n_filt = n_per_scale * 3
        self.n_filt = n_filt
        self.spatial = nn.Conv1d(n_filt * n_chans, n_filt, 1, groups=n_filt, bias=False)
        self.bn = nn.BatchNorm1d(n_filt)
        self.pool = nn.AvgPool1d(32, stride=16)
        self.drop = nn.Dropout(dropout)
        self.embed_dim = n_filt * 5
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, 3)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_ch, t_len = x.shape
        x_flat = x.reshape(bsz * n_ch, 1, t_len)
        tf = torch.cat([self.t_fast(x_flat), self.t_mid(x_flat), self.t_slow(x_flat)], dim=1)
        tf = tf.reshape(bsz, n_ch, self.n_filt, t_len).permute(0, 2, 1, 3).reshape(bsz, self.n_filt * n_ch, t_len)
        s = self.bn(self.spatial(tf))
        # Exact oscillatory log-bandpower (Schirrmeister et al. 2017)
        lp = torch.log(self.pool(s.pow(2)).clamp(min=1e-5))
        lp = self.drop(lp)
        l_len = lp.shape[-1]
        i_ref = max(1, round(l_len * 3.0 / 13.0))
        i_mid = max(i_ref + 1, round(l_len * 8.0 / 13.0))
        mr = lp[:, :, :i_ref].mean(dim=-1)
        me = lp[:, :, i_ref:i_mid].mean(dim=-1)
        ml = lp[:, :, i_mid:].mean(dim=-1)
        sd_c = lp[:, :, i_ref:].std(dim=-1, unbiased=False)
        mx_l = lp[:, :, i_mid:].amax(dim=-1)
        return self.norm(torch.cat([me - mr, ml - mr, ml - me, sd_c, mx_l - mr], dim=-1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encode(x)
        out = self.head(self.drop(z))
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "embed": z}


class MultiScaleEEGConformerDelta(nn.Module):
    """Dual linear + log-power patch stem + 2-layer Pre-Norm Transformer over ``[-3, 10) s``."""

    def __init__(self, n_chans: int = 62, d_model: int = 64, dropout: float = 0.30) -> None:
        super().__init__()
        self.n_chans = n_chans
        self.n_lin = 24
        self.n_pow = 24
        self.t_lin = nn.Conv1d(1, self.n_lin, 25, padding=12, bias=False)
        self.s_lin = nn.Sequential(
            nn.Conv1d(self.n_lin * n_chans, self.n_lin, 1, groups=self.n_lin, bias=False),
            nn.BatchNorm1d(self.n_lin),
            nn.ELU(),
            nn.AvgPool1d(32, stride=16),
        )
        self.t_pow = nn.Conv1d(1, self.n_pow, 31, padding=15, bias=False)
        self.s_pow = nn.Conv1d(self.n_pow * n_chans, self.n_pow, 1, groups=self.n_pow, bias=False)
        self.bn_pow = nn.BatchNorm1d(self.n_pow)
        self.pool_pow = nn.AvgPool1d(32, stride=16)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.n_lin + self.n_pow, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, 128, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.attn_w = nn.Linear(d_model, 1)
        self.embed_dim = d_model * 5
        self.head_norm = nn.LayerNorm(self.embed_dim)
        self.drop = nn.Dropout(0.35)
        self.head = nn.Linear(self.embed_dim, 3)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_ch, t_len = x.shape
        xf = x.reshape(bsz * n_ch, 1, t_len)
        hl = self.t_lin(xf).reshape(bsz, n_ch, self.n_lin, t_len).permute(0, 2, 1, 3).reshape(bsz, self.n_lin * n_ch, t_len)
        hl = self.s_lin(hl)
        hp = self.t_pow(xf).reshape(bsz, n_ch, self.n_pow, t_len).permute(0, 2, 1, 3).reshape(bsz, self.n_pow * n_ch, t_len)
        hp = torch.log(self.pool_pow(self.bn_pow(self.s_pow(hp)).pow(2)).clamp(min=1e-5))
        tokens = torch.cat([hl, hp], dim=1).transpose(1, 2)  # (B, L, 48)
        h = self.proj(tokens)
        seq_len = h.shape[1]
        h = h + self.pos_emb[:, :seq_len, :]
        seq = self.norm(self.encoder(h))
        i_ref = max(1, round(seq_len * 3.0 / 13.0))
        i_mid = max(i_ref + 1, round(seq_len * 8.0 / 13.0))
        mr = seq[:, :i_ref, :].mean(dim=1)
        me = seq[:, i_ref:i_mid, :].mean(dim=1)
        ml = seq[:, i_mid:, :].mean(dim=1)
        clip = seq[:, i_ref:, :]
        w = torch.softmax(self.attn_w(clip), dim=1)
        att = (w * clip).sum(dim=1)
        return self.head_norm(torch.cat([me - mr, ml - mr, ml - me, att - mr, ml], dim=-1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encode(x)
        out = self.head(self.drop(z))
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "embed": z}


class CompactPeriphEncoder(nn.Module):
    """Ultra-compact (<3.5k params) 1D CNN for one raw peripheral modality over ``[-3, 10) s``."""

    def __init__(self, in_ch: int = 2, hidden: int = 16, kernel: int = 9, pool1: int = 4, dropout: float = 0.35) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.AvgPool1d(pool1),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, 1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.AvgPool1d(2),
            nn.Dropout(dropout),
        )
        self.embed_dim = hidden * 8
        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(_causal_phase_pool_mean_logvar(self.net(x)))


class RawEdaNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = CompactPeriphEncoder(in_ch=2, hidden=16, kernel=7, pool1=2, dropout=0.35)
        self.drop = nn.Dropout(0.30)
        self.head = nn.Linear(self.enc.embed_dim, 3)

    def forward(self, eda: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.enc(eda)
        out = self.head(self.drop(z))
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "embed": z}


class RawPeriphGatedNet(nn.Module):
    """Modality-separated compact raw EDA + ECG + Resp CNNs with gated residual fusion."""

    def __init__(self, d_proj: int = 32, mod_drop: float = 0.20) -> None:
        super().__init__()
        self.mod_drop = mod_drop
        self.eda_enc = CompactPeriphEncoder(2, hidden=16, kernel=7, pool1=2, dropout=0.35)
        self.ecg_enc = CompactPeriphEncoder(2, hidden=16, kernel=17, pool1=8, dropout=0.35)
        self.resp_enc = CompactPeriphEncoder(2, hidden=12, kernel=7, pool1=2, dropout=0.35)
        self.projs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.eda_enc.embed_dim, d_proj), nn.LayerNorm(d_proj), nn.GELU()),
                nn.Sequential(nn.Linear(self.ecg_enc.embed_dim, d_proj), nn.LayerNorm(d_proj), nn.GELU()),
                nn.Sequential(nn.Linear(self.resp_enc.embed_dim, d_proj), nn.LayerNorm(d_proj), nn.GELU()),
            ]
        )
        self.aux_heads = nn.ModuleList([nn.Linear(d_proj, 3) for _ in range(3)])
        self.gate = nn.Linear(d_proj, 1)
        self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(d_proj * 3, 3))

    def forward(
        self, ecg: torch.Tensor, eda: torch.Tensor, resp: torch.Tensor, valid3: torch.Tensor
    ) -> dict[str, Any]:
        zs = [self.projs[0](self.eda_enc(eda)), self.projs[1](self.ecg_enc(ecg)), self.projs[2](self.resp_enc(resp))]
        # valid3 is (B, 3) ordered (ecg, eda, resp) -> reorder to (eda, ecg, resp)
        vm = torch.stack([valid3[:, 1], valid3[:, 0], valid3[:, 2]], dim=1).float()
        if self.training and self.mod_drop > 0:
            keep = (torch.rand_like(vm) > self.mod_drop).float()
            # Always keep at least one valid modality
            all_off = (keep * vm).sum(dim=1, keepdim=True) < 0.5
            keep = torch.where(all_off, torch.ones_like(keep), keep)
            vm = vm * keep
        stack = torch.stack(zs, dim=1) * vm.unsqueeze(-1)
        g_logits = self.gate(stack).squeeze(-1) - (1.0 - vm) * 1e4
        w = torch.softmax(g_logits, dim=1).unsqueeze(-1)
        fused = torch.cat([(w * stack).sum(dim=1), zs[0] * vm[:, 0:1], (zs[1] * vm[:, 1:2] + zs[2] * vm[:, 2:3]) * 0.5], dim=-1)
        out = self.head(fused)
        aux = [self.aux_heads[i](zs[i]) for i in range(3)]
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "aux": aux, "vm": vm}


class CompactMultimodalGatedNet(nn.Module):
    """Compact end-to-end gated EEGNetDelta + RawPeriph CNN with modality dropout & aux heads."""

    def __init__(self, d_proj: int = 48, mod_drop: float = 0.25) -> None:
        super().__init__()
        self.mod_drop = mod_drop
        self.eeg_enc = EEGNetDelta(f1=10, d_mult=2, f2=20, dropout=0.40)
        self.eda_enc = CompactPeriphEncoder(2, hidden=14, kernel=7, pool1=2, dropout=0.35)
        self.ecg_enc = CompactPeriphEncoder(2, hidden=14, kernel=17, pool1=8, dropout=0.35)
        self.resp_enc = CompactPeriphEncoder(2, hidden=12, kernel=7, pool1=2, dropout=0.35)
        dims = [self.eeg_enc.embed_dim, self.eda_enc.embed_dim, self.ecg_enc.embed_dim, self.resp_enc.embed_dim]
        self.projs = nn.ModuleList(
            [nn.Sequential(nn.Dropout(0.25), nn.Linear(d, d_proj), nn.LayerNorm(d_proj), nn.GELU()) for d in dims]
        )
        self.aux_heads = nn.ModuleList([nn.Linear(d_proj, 3) for _ in range(4)])
        self.gate = nn.Linear(d_proj, 1)
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d_proj * 2, 3))

    def forward(
        self,
        eeg: torch.Tensor,
        ecg: torch.Tensor,
        eda: torch.Tensor,
        resp: torch.Tensor,
        valid4: torch.Tensor,
    ) -> dict[str, Any]:
        zs = [
            self.projs[0](self.eeg_enc.encode(eeg)),
            self.projs[1](self.eda_enc(eda)),
            self.projs[2](self.ecg_enc(ecg)),
            self.projs[3](self.resp_enc(resp)),
        ]
        # valid4 is (eeg, ecg, eda, resp) -> reorder to (eeg, eda, ecg, resp)
        vm = torch.stack([valid4[:, 0], valid4[:, 2], valid4[:, 1], valid4[:, 3]], dim=1).float()
        if self.training and self.mod_drop > 0:
            keep = (torch.rand_like(vm) > self.mod_drop).float()
            all_off = (keep * vm).sum(dim=1, keepdim=True) < 0.5
            keep = torch.where(all_off, torch.ones_like(keep), keep)
            vm = vm * keep
        stack = torch.stack(zs, dim=1) * vm.unsqueeze(-1)
        g_logits = self.gate(stack).squeeze(-1) - (1.0 - vm) * 1e4
        w = torch.softmax(g_logits, dim=1).unsqueeze(-1)
        pooled_w = (w * stack).sum(dim=1)
        pooled_m = stack.sum(dim=1) / vm.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = self.head(torch.cat([pooled_w, pooled_m], dim=-1))
        aux = [self.aux_heads[i](zs[i]) for i in range(4)]
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "aux": aux, "vm": vm}


# ---------------------------------------------------------------------------
# 3. Unified Person-Grouped Ranking + Multi-Task Trainer (3x3 Outer CV)
# ---------------------------------------------------------------------------


def _compute_loss(
    out: dict[str, Any],
    ts: torch.Tensor,
    tv: torch.Tensor,
    ta: torch.Tensor,
    tr_rk: torch.Tensor,
    tp: torch.Tensor,
    pos_w: torch.Tensor,
) -> torch.Tensor:
    s_log = out["stress"].float()
    v_p = out["valence"].float()
    a_p = out["arousal"].float()
    loss = (
        0.60 * intra_subject_ranking_loss(s_log, ts, tp, min_gap=0.5)
        + 0.40 * F.binary_cross_entropy_with_logits(s_log, ts, pos_weight=pos_w)
        + 0.45 * F.smooth_l1_loss(v_p, tv)
        + 0.45 * F.smooth_l1_loss(a_p, ta)
        + 0.25 * intra_subject_ranking_loss(a_p - v_p, tr_rk, tp, min_gap=2.0)
    )
    if "aux" in out:
        aux_loss = s_log.sum() * 0.0
        for a_out in out["aux"]:
            as_l, av_p, aa_p = a_out[:, 0].float(), a_out[:, 1].float(), a_out[:, 2].float()
            aux_loss = aux_loss + (
                0.5 * intra_subject_ranking_loss(as_l, ts, tp, min_gap=0.5)
                + 0.3 * F.binary_cross_entropy_with_logits(as_l, ts, pos_weight=pos_w)
                + 0.3 * F.smooth_l1_loss(av_p, tv)
                + 0.3 * F.smooth_l1_loss(aa_p, ta)
            )
        loss = loss + 0.35 * (aux_loss / len(out["aux"]))
    return loss


def train_cv_neural_model(
    name: str,
    model_fn: Any,
    mode: str,
    dev_df: pd.DataFrame,
    tensors_dev: dict[str, torch.Tensor],
    tensors_test: dict[str, torch.Tensor],
    device: torch.device,
    *,
    seeds: tuple[int, ...] = (0, 1, 2, 3),
    epochs: int = 24,
    lr: float = 1.5e-3,
    wd: float = 4e-2,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Train a neural model across all 9 outer folds x multi-seeds with top-3 epoch averaging."""
    t0 = time.monotonic()
    n_dev = len(dev_df)
    n_test = len(tensors_test["valid"])
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)

    oof = {k: np.zeros(n_dev, dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    test_acc = {k: np.zeros(n_test, dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    n_params = 0

    def _forward_batch(model: nn.Module, src: dict[str, torch.Tensor], idx_t: torch.Tensor, train: bool) -> dict[str, Any]:
        if mode == "eeg":
            x = src["eeg"].index_select(0, idx_t).float()
            if train:
                x = _augment_eeg_13s(x)
            return model(x)
        if mode == "eda":
            x = src["eda"].index_select(0, idx_t).float()
            if train:
                x = x * (1.0 + 0.08 * torch.randn((x.shape[0], x.shape[1], 1), device=device)) + 0.02 * torch.randn_like(x)
            return model(x)
        if mode == "periph":
            ecg = src["ecg"].index_select(0, idx_t).float()
            eda = src["eda"].index_select(0, idx_t).float()
            resp = src["resp"].index_select(0, idx_t).float()
            v3 = src["valid"].index_select(0, idx_t)[:, 1:]
            if train:
                ecg, eda, resp = _augment_periph_13s(ecg, eda, resp)
            return model(ecg, eda, resp, v3)
        if mode == "mm":
            eeg = src["eeg"].index_select(0, idx_t).float()
            ecg = src["ecg"].index_select(0, idx_t).float()
            eda = src["eda"].index_select(0, idx_t).float()
            resp = src["resp"].index_select(0, idx_t).float()
            v4 = src["valid"].index_select(0, idx_t)
            if train:
                eeg = _augment_eeg_13s(eeg)
                ecg, eda, resp = _augment_periph_13s(ecg, eda, resp)
            return model(eeg, ecg, eda, resp, v4)
        raise ValueError(mode)

    def _predict_indices(model: nn.Module, src: dict[str, torch.Tensor], indices: np.ndarray, bsz: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        ps, pv, pa = [], [], []
        with torch.inference_mode():
            for s in range(0, len(indices), bsz):
                idx_t = torch.from_numpy(indices[s : s + bsz]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = _forward_batch(model, src, idx_t, train=False)
                ps.append(out["stress"].float().cpu().numpy())
                pv.append(out["valence"].float().cpu().numpy())
                pa.append(out["arousal"].float().cpu().numpy())
        return np.concatenate(ps), np.concatenate(pv), np.concatenate(pa)

    all_test_idx = np.arange(n_test)

    for p in range(3):
        for t in range(3):
            tr_idx = np.where((pf != p) & (tf != t))[0]
            ev_idx = np.where((pf == p) & (tf == t))[0]
            fold_ev = {k: np.zeros(len(ev_idx), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
            fold_te = {k: np.zeros(n_test, dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}

            for seed in seeds:
                s_key = 1000 * seed + 10 * p + t
                _set_seed(s_key)
                tr_sub, val_sub = _internal_person_theme_val_split(dev_df, tr_idx, s_key)
                ys_tr, yv_tr, ya_tr, yr_tr, pc_tr = _make_targets(dev_df, tr_sub)
                ys_va, _, _, _, pc_va = _make_targets(dev_df, val_sub)

                model = model_fn().to(device)
                if n_params == 0:
                    n_params = count_parameters(model)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
                pos_rate = float(np.clip(ys_tr.mean(), 0.05, 0.95))
                pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device)

                rng = np.random.default_rng(s_key)
                top_states: list[tuple[float, dict[str, torch.Tensor]]] = []

                for ep in range(epochs):
                    model.train()
                    batches = sample_person_grouped_batches(
                        tr_sub, pc_tr, rng, people_per_batch=16, trials_per_person=10
                    )
                    for bi in batches:
                        idx_t = torch.from_numpy(tr_sub[bi]).to(device)
                        ts = torch.from_numpy(ys_tr[bi]).to(device)
                        tv = torch.from_numpy(yv_tr[bi]).to(device)
                        ta = torch.from_numpy(ya_tr[bi]).to(device)
                        tr_rk = torch.from_numpy(yr_tr[bi]).to(device)
                        tp = torch.from_numpy(pc_tr[bi]).to(device)
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = _forward_batch(model, tensors_dev, idx_t, train=True)
                            loss = _compute_loss(out, ts, tv, ta, tr_rk, tp, pos_w)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    if ep >= 3:
                        vs, vv, va = _predict_indices(model, tensors_dev, val_sub)
                        auc_d = _within_id_auc_subset(ys_va.astype(int), vs, pc_va)
                        va_sc = va / max(float(np.std(va)), 1e-6) - vv / max(float(np.std(vv)), 1e-6)
                        auc_va = _within_id_auc_subset(ys_va.astype(int), va_sc, pc_va)
                        val_metric = 0.5 * (auc_d + auc_va)
                        if len(top_states) < 3 or val_metric > top_states[-1][0]:
                            st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            top_states.append((val_metric, st))
                            top_states.sort(key=lambda item: item[0], reverse=True)
                            top_states = top_states[:3]

                # Average predictions of top-3 checkpoints (SWA-style variance reduction)
                sd_ev_s = np.zeros(len(ev_idx), dtype=np.float32)
                sd_ev_v = np.zeros(len(ev_idx), dtype=np.float32)
                sd_ev_a = np.zeros(len(ev_idx), dtype=np.float32)
                sd_te_s = np.zeros(n_test, dtype=np.float32)
                sd_te_v = np.zeros(n_test, dtype=np.float32)
                sd_te_a = np.zeros(n_test, dtype=np.float32)
                val_s_acc = np.zeros(len(val_sub), dtype=np.float32)
                val_v_acc = np.zeros(len(val_sub), dtype=np.float32)
                val_a_acc = np.zeros(len(val_sub), dtype=np.float32)

                for _, st in top_states:
                    model.load_state_dict({k: v.to(device) for k, v in st.items()})
                    vs, vv, va = _predict_indices(model, tensors_dev, val_sub)
                    es, ev_v, ev_a = _predict_indices(model, tensors_dev, ev_idx)
                    ts_p, tv_p, ta_p = _predict_indices(model, tensors_test, all_test_idx)
                    val_s_acc += vs / len(top_states)
                    val_v_acc += vv / len(top_states)
                    val_a_acc += va / len(top_states)
                    sd_ev_s += es / len(top_states)
                    sd_ev_v += ev_v / len(top_states)
                    sd_ev_a += ev_a / len(top_states)
                    sd_te_s += ts_p / len(top_states)
                    sd_te_v += tv_p / len(top_states)
                    sd_te_a += ta_p / len(top_states)

                # Standardize strictly using internal val stats before averaging across seeds
                ms_d, s_d = float(np.mean(val_s_acc)), max(float(np.std(val_s_acc)), 1e-6)
                ms_v, s_v = float(np.mean(val_v_acc)), max(float(np.std(val_v_acc)), 1e-6)
                ms_a, s_a = float(np.mean(val_a_acc)), max(float(np.std(val_a_acc)), 1e-6)

                for target, arr_s, arr_v, arr_a in (
                    (fold_ev, sd_ev_s, sd_ev_v, sd_ev_a),
                    (fold_te, sd_te_s, sd_te_v, sd_te_a),
                ):
                    z_d = (arr_s - ms_d) / s_d
                    z_v = (arr_v - ms_v) / s_v
                    z_a = (arr_a - ms_a) / s_a
                    z_va = (z_a - z_v) / math.sqrt(2.0)
                    target["direct"] += z_d / len(seeds)
                    target["v"] += z_v / len(seeds)
                    target["a"] += z_a / len(seeds)
                    target["va"] += z_va / len(seeds)
                    target["blend"] += (0.5 * z_d + 0.5 * z_va) / len(seeds)

                del model, opt, top_states

            for k in oof:
                oof[k][ev_idx] = fold_ev[k]
                test_acc[k] += fold_te[k] / 9.0

    elapsed = round(time.monotonic() - t0, 1)
    print(f"  [{name}] done in {elapsed}s | params={n_params}", flush=True)
    return oof, test_acc, {"params": int(n_params), "seconds": elapsed, "n_seeds": len(seeds)}


def process(data_dir: Path, out_dir: Path) -> None:
    t_all = time.monotonic()
    device = torch.device("cuda")
    pub = out_dir / "public"
    feat_dir = out_dir / "features"
    pub.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    grid = pd.read_parquet(Path(__file__).parent / "grid.parquet").reset_index(drop=True)
    dev_mask = (grid["split"] == "dev").to_numpy()
    dev_idx = np.where(dev_mask)[0]
    test_idx = np.where(~dev_mask)[0]
    dev_df = grid.iloc[dev_idx].reset_index(drop=True)
    print(
        f"GPU Hill-Climb R1 on {torch.cuda.get_device_name(0)}: "
        f"{len(grid)} total ({len(dev_idx)} dev, {len(test_idx)} held-out uninspected)",
        flush=True,
    )

    t0 = time.monotonic()
    data = load_dataset_multimodal(grid, data_dir, eeg_norm="pre_rms", workers=20)
    load_s = round(time.monotonic() - t0, 1)
    # STRICT CAUSAL SLICE: discard [10, 12) s (bins 13..14) immediately!
    eeg_13 = data["eeg"][:, :, :13, :].copy()
    ecg_13 = data["ecg"][:, :, :13, :].copy()
    eda_13 = data["eda"][:, :, :13, :].copy()
    resp_13 = data["resp"][:, :, :13, :].copy()
    valid_13 = data["valid"][:, :, :13].any(axis=2)  # (N, 4) modality present
    del data
    gc.collect()
    print(f"Loaded & sliced [-3, 10) s in {load_s}s | eeg={eeg_13.shape}", flush=True)

    results: dict[str, Any] = {
        "study": "study12_gpu_hillclimb_r1",
        "window_policy": "strict_causal_[-3,10)s_only",
        "protocol": "cold_start_R4_3x3_person_x_theme",
        "n_dev_trials": int(len(dev_df)),
        "load_seconds": load_s,
        "models": {},
    }
    pred_cols: dict[str, np.ndarray] = {}

    def _register(
        m_name: str,
        oof_d: dict[str, np.ndarray],
        test_d: dict[str, np.ndarray],
        meta: dict[str, Any],
        ref_pp: dict[str, float] | None = None,
    ) -> dict[str, float]:
        res_dir, pp_dir = _evaluate_score(dev_df, oof_d["direct"], ref_pp=ref_pp)
        res_va, pp_va = _evaluate_score(dev_df, oof_d["va"], ref_pp=ref_pp)
        res_bl, pp_bl = _evaluate_score(dev_df, oof_d["blend"], ref_pp=ref_pp)
        res_aff = ssl_eval.evaluate_valence_arousal(
            dev_df, pd.Series(oof_d["v"], index=dev_df.index), pd.Series(oof_d["a"], index=dev_df.index)
        )
        results["models"][m_name] = {
            **meta,
            "direct": res_dir,
            "va": res_va,
            "blend": res_bl,
            "affect": res_aff,
        }
        print(
            f"  ==> {m_name:34s} | dir={res_dir['within_id_auc']:.4f} "
            f"va={res_va['within_id_auc']:.4f} blend={res_bl['within_id_auc']:.4f} "
            f"(same_fit={res_bl['same_fit']['mean_auc']:.4f}, F1={res_bl['macro_f1_calibrated']:.4f})",
            flush=True,
        )
        # Store aligned full-grid predictions (dev OOF + dev-trained test preds)
        for suffix in ("direct", "va", "blend", "v", "a"):
            full = np.full(len(grid), np.nan, dtype=np.float32)
            full[dev_idx] = oof_d[suffix]
            full[test_idx] = test_d[suffix]
            pred_cols[f"{m_name}_{suffix}"] = full
        return pp_bl

    # ------------------------------------------------------------------
    # Family 1: Filter-Bank Causal Pre-Whitened Riemannian Tangent Space
    # ------------------------------------------------------------------
    t_r = time.monotonic()
    print("\n--- Family 1: Filter-Bank Causal Pre-Whitened Riemannian TSM ---", flush=True)
    tsm_all, pow_all = extract_causal_riemannian_features(eeg_13, device)
    print(
        f"Extracted Riemannian TSM {tsm_all.shape} + LogPow62 {pow_all.shape} in {time.monotonic() - t_r:.1f}s",
        flush=True,
    )

    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    tsm_dev = torch.from_numpy(tsm_all[dev_idx].astype(np.float32)).to(device)
    tsm_te = torch.from_numpy(tsm_all[test_idx].astype(np.float32)).to(device)
    pow_dev = torch.from_numpy(pow_all[dev_idx].astype(np.float32)).to(device)
    pow_te = torch.from_numpy(pow_all[test_idx].astype(np.float32)).to(device)
    del tsm_all, pow_all
    gc.collect()

    oof_r_ridge = {k: np.zeros(len(dev_df), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    te_r_ridge = {k: np.zeros(len(test_idx), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    oof_r_rank = {k: np.zeros(len(dev_df), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    te_r_rank = {k: np.zeros(len(test_idx), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    oof_p_ridge = {k: np.zeros(len(dev_df), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    te_p_ridge = {k: np.zeros(len(test_idx), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    oof_p_rank = {k: np.zeros(len(dev_df), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    te_p_rank = {k: np.zeros(len(test_idx), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}

    alphas_tsm: list[float] = []
    alphas_pow: list[float] = []
    for p in range(3):
        for t in range(3):
            tr_i = np.where((pf != p) & (tf != t))[0]
            ev_i = np.where((pf == p) & (tf == t))[0]
            tr_t = torch.from_numpy(tr_i).to(device)
            ev_t = torch.from_numpy(ev_i).to(device)
            df_tr = dev_df.iloc[tr_i].reset_index(drop=True)
            ys_tr, yv_tr, ya_tr, _, _ = _make_targets(dev_df, tr_i)

            ev_d, te_d, a_t = _gpu_dual_ridge_cv(
                tsm_dev.index_select(0, tr_t), ys_tr, yv_tr, ya_tr, df_tr, tsm_dev.index_select(0, ev_t), tsm_te
            )
            alphas_tsm.append(a_t)
            for k in oof_r_ridge:
                oof_r_ridge[k][ev_i] = ev_d[k]
                te_r_ridge[k] += te_d[k] / 9.0

            ev_rk, te_rk = _gpu_rank_linear_on_features(
                tsm_dev.index_select(0, tr_t), df_tr, tsm_dev.index_select(0, ev_t), tsm_te, max_rank=512, seed=10 * p + t
            )
            for k in oof_r_rank:
                oof_r_rank[k][ev_i] = ev_rk[k]
                te_r_rank[k] += te_rk[k] / 9.0

            ev_pd, te_pd, a_p = _gpu_dual_ridge_cv(
                pow_dev.index_select(0, tr_t),
                ys_tr,
                yv_tr,
                ya_tr,
                df_tr,
                pow_dev.index_select(0, ev_t),
                pow_te,
                alphas=(10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
            )
            alphas_pow.append(a_p)
            for k in oof_p_ridge:
                oof_p_ridge[k][ev_i] = ev_pd[k]
                te_p_ridge[k] += te_pd[k] / 9.0

            ev_prk, te_prk = _gpu_rank_linear_on_features(
                pow_dev.index_select(0, tr_t), df_tr, pow_dev.index_select(0, ev_t), pow_te, max_rank=384, seed=100 + 10 * p + t
            )
            for k in oof_p_rank:
                oof_p_rank[k][ev_i] = ev_prk[k]
                te_p_rank[k] += te_prk[k] / 9.0

    r_sec = round(time.monotonic() - t_r, 1)
    ref_pp = _register("fb_riem_tsm_ridge", oof_r_ridge, te_r_ridge, {"seconds": r_sec, "alphas": alphas_tsm})
    _register("fb_riem_tsm_rank", oof_r_rank, te_r_rank, {"seconds": r_sec}, ref_pp=ref_pp)
    _register("fb_logpow62_ridge", oof_p_ridge, te_p_ridge, {"seconds": r_sec, "alphas": alphas_pow}, ref_pp=ref_pp)
    _register("fb_logpow62_rank", oof_p_rank, te_p_rank, {"seconds": r_sec}, ref_pp=ref_pp)

    del tsm_dev, tsm_te, pow_dev, pow_te
    torch.cuda.empty_cache()

    # Stage 13-s raw arrays directly in H100 HBM3 (float16 -> ~4.5 GB total!)
    tensors_dev = {
        "eeg": torch.from_numpy(eeg_13[dev_idx].reshape(len(dev_idx), 62, -1)).to(device),
        "ecg": torch.from_numpy(ecg_13[dev_idx].reshape(len(dev_idx), 2, -1)).to(device),
        "eda": torch.from_numpy(eda_13[dev_idx].reshape(len(dev_idx), 2, -1)).to(device),
        "resp": torch.from_numpy(resp_13[dev_idx].reshape(len(dev_idx), 2, -1)).to(device),
        "valid": torch.from_numpy(valid_13[dev_idx]).to(device),
    }
    tensors_test = {
        "eeg": torch.from_numpy(eeg_13[test_idx].reshape(len(test_idx), 62, -1)).to(device),
        "ecg": torch.from_numpy(ecg_13[test_idx].reshape(len(test_idx), 2, -1)).to(device),
        "eda": torch.from_numpy(eda_13[test_idx].reshape(len(test_idx), 2, -1)).to(device),
        "resp": torch.from_numpy(resp_13[test_idx].reshape(len(test_idx), 2, -1)).to(device),
        "valid": torch.from_numpy(valid_13[test_idx]).to(device),
    }
    del eeg_13, ecg_13, eda_13, resp_13, valid_13
    gc.collect()

    # ------------------------------------------------------------------
    # Families 2-6: Neural Architectures (Strictly Causal [-3, 10) s)
    # ------------------------------------------------------------------
    neural_specs = [
        ("eegnet_delta_rank", lambda: EEGNetDelta(), "eeg", (0, 1, 2, 3), 24, 1.8e-3, 4e-2),
        ("shallow_fbcsp_delta_rank", lambda: ShallowFBCSPNetDelta(), "eeg", (0, 1, 2, 3), 24, 1.5e-3, 5e-2),
        ("conformer_delta_rank", lambda: MultiScaleEEGConformerDelta(), "eeg", (0, 1, 2), 22, 1.0e-3, 5e-2),
        ("raw_eda_cnn_rank", lambda: RawEdaNet(), "eda", (0, 1, 2, 3), 24, 2.0e-3, 5e-2),
        ("raw_periph_mm_cnn_rank", lambda: RawPeriphGatedNet(), "periph", (0, 1, 2, 3), 24, 1.8e-3, 5e-2),
        ("compact_mm_eegnet_periph_rank", lambda: CompactMultimodalGatedNet(), "mm", (0, 1, 2), 24, 1.5e-3, 5e-2),
    ]
    all_oof_blends: dict[str, np.ndarray] = {
        "fb_riem_tsm_ridge": oof_r_ridge["blend"],
        "fb_riem_tsm_rank": oof_r_rank["blend"],
        "fb_logpow62_ridge": oof_p_ridge["blend"],
        "fb_logpow62_rank": oof_p_rank["blend"],
    }
    for m_name, fn, mode, seeds, epochs, lr, wd in neural_specs:
        print(f"\n--- Training {m_name} ({mode}, {len(seeds)} seeds x 9 folds) ---", flush=True)
        oof_d, te_d, meta = train_cv_neural_model(
            m_name, fn, mode, dev_df, tensors_dev, tensors_test, device, seeds=seeds, epochs=epochs, lr=lr, wd=wd
        )
        _register(m_name, oof_d, te_d, meta, ref_pp=ref_pp)
        all_oof_blends[m_name] = oof_d["blend"]
        torch.cuda.empty_cache()

    # Quick fold-internal equal-weight z-ensembles across GPU families on dev
    def _fold_z_avg(keys: list[str]) -> np.ndarray:
        out = np.zeros(len(dev_df), dtype=np.float32)
        for p in range(3):
            for t in range(3):
                tr_m = (pf != p) & (tf != t)
                ev_m = (pf == p) & (tf == t)
                acc = np.zeros(int(ev_m.sum()), dtype=np.float32)
                for k in keys:
                    arr = all_oof_blends[k]
                    mu = float(np.mean(arr[tr_m]))
                    sd = max(float(np.std(arr[tr_m])), 1e-6)
                    acc += (arr[ev_m] - mu) / sd
                out[ev_m] = acc / len(keys)
        return out

    combos = {
        "gpu_eeg_only_ensemble": [
            "fb_riem_tsm_ridge",
            "fb_riem_tsm_rank",
            "fb_logpow62_ridge",
            "eegnet_delta_rank",
            "shallow_fbcsp_delta_rank",
            "conformer_delta_rank",
        ],
        "gpu_all_multimodal_ensemble": [
            "fb_riem_tsm_ridge",
            "fb_riem_tsm_rank",
            "fb_logpow62_ridge",
            "eegnet_delta_rank",
            "shallow_fbcsp_delta_rank",
            "conformer_delta_rank",
            "raw_eda_cnn_rank",
            "raw_periph_mm_cnn_rank",
            "compact_mm_eegnet_periph_rank",
        ],
    }
    results["gpu_ensembles"] = {}
    for cname, keys in combos.items():
        sc = _fold_z_avg(keys)
        res_c, _ = _evaluate_score(dev_df, sc, ref_pp=ref_pp)
        results["gpu_ensembles"][cname] = {"members": keys, **res_c}
        print(
            f"  *** ENSEMBLE {cname:30s} | within_id_auc={res_c['within_id_auc']:.4f} "
            f"(same_fit={res_c['same_fit']['mean_auc']:.4f}, F1={res_c['macro_f1_calibrated']:.4f})",
            flush=True,
        )

    # Persist private full-grid predictions parquet for downstream CPU stacking & locked final test
    pred_df = pd.DataFrame({"trial_id": grid["trial_id"], "split": grid["split"], **pred_cols})
    pred_path = feat_dir / "hillclimb_gpu_r1_preds.parquet"
    pred_df.to_parquet(pred_path, index=False)

    results["total_seconds"] = round(time.monotonic() - t_all, 1)
    out_json = pub / "gpu_hillclimb_eeg.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} & {pred_path} ({len(pred_df)} rows x {len(pred_df.columns)} cols) in {results['total_seconds']}s", flush=True)
