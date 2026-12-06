"""HABS H100 GPU Hill-Climb Round 1 (Fast V2, ~22 min): Strictly Causal [-3, 10) s Cold-Start R4 Models.

Trains and evaluates six complementary neural & geometric signal families strictly
on ``dev`` (``habs-ssl-2026-11-24-b``, 12,693 trials, 228 IDs, 66 themes) under
3x3 blocked ``person x theme`` outer CV and strict person-and-theme-disjoint
inner validation, discarding all post-clip ``[10, 12) s`` samples immediately:

1. ``FB_Riemannian_Causal_TSM`` & ``FB_LogPow62`` (Linear + exact GPU RBF Kernel Ridge):
   7-band 62x62 SPD covariance with per-trial causal Riemannian whitening
   ``C_ref^{-1/2} C_phase C_ref^{-1/2}`` and exact matrix logarithm tangent-space
   mapping + 62-channel causal log-bandpower deltas (~2 min total on H100).
2. ``ShallowFBCSPNetDelta`` (3 seeds): Multi-scale filter-bank spatial CNN with
   quadratic log-variance oscillatory pooling (``x^2 -> pool -> log``) and causal
   baseline-referenced deltas.
3. ``MultiScaleEEGNet10s`` (3 seeds): Ultra-compact multi-scale EEGNet over
   pre-RMS-normalized ``[0, 10) s`` EEG with clean ``[early, late, std, late-early]``
   pooling and balanced BCE + V&A + within-person ranking loss.
4. ``MultiScaleEEGConformerDelta`` (2 seeds): Dual linear + log-power patch stem
   + 2-layer Pre-Norm Transformer + causal ref deltas.
5. ``RawEdaNet`` & ``RawPeriphGatedNet`` (3 seeds): Ultra-compact modality-separated
   raw peripheral 1D CNNs (EDA 16 Hz, ECG 128 Hz, Resp 16 Hz).
6. ``CompactMMFBCSPNet`` (2 seeds): Compact end-to-end gated multimodal fusion of
   ``ShallowFBCSPNetDelta`` + raw peripheral CNNs with modality dropout & auxiliary
   unimodal supervision.

Predictions for held-out ``test_*`` splits are averaged across the 9 dev-trained
outer models and persisted ONLY to private Azure blob storage
(``features/hillclimb_gpu_r1_preds.parquet``) for final locked verification;
ZERO test metrics are computed or printed during hill-climbing.
"""

from __future__ import annotations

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


def _same_fit_within_id_auc(dev_df: pd.DataFrame, scores: np.ndarray) -> dict[str, Any]:
    """Study-11 sensitivity metric: weighted pair AUC strictly inside each (p, t) fit."""
    y = stress_label(dev_df).to_numpy(int)
    pids = dev_df["participant_id"].astype(str).to_numpy()
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    vals: list[float] = []
    for pid in np.unique(pids):
        pm = (pids == pid) & np.isfinite(scores)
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
    if not vals:
        return {"mean_auc": float("nan"), "ci95": [float("nan"), float("nan")], "n_people": 0}
    arr = np.array(vals, dtype=np.float64)
    rng = np.random.default_rng(42)
    boots = rng.choice(arr, size=(2000, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean_auc": round(float(arr.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_people": int(len(arr)),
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
    y_rank = (ar - vr).astype(np.float32)
    pc = ppl.astype("category").cat.codes.to_numpy(np.int64)
    return ys, yv, ya, y_rank, pc


# ---------------------------------------------------------------------------
# 1. Filter-Bank Causal Pre-Whitened Riemannian TSM + GPU Linear & RBF KRR
# ---------------------------------------------------------------------------


def _cosine_band_mask(n_samples: int, fs: float, lo: float, hi: float, device: torch.device) -> torch.Tensor:
    freqs = torch.fft.rfftfreq(n_samples, d=1.0 / fs, device=device)
    tw = max(0.35, min(1.5, 0.15 * (hi - lo)))
    mask = torch.zeros_like(freqs)
    mask[(freqs >= lo) & (freqs <= hi)] = 1.0
    if lo > 0.5:
        lo_ramp = (freqs >= max(0.0, lo - tw)) & (freqs < lo)
        mask[lo_ramp] = 0.5 * (1.0 + torch.cos(math.pi * (lo - freqs[lo_ramp]) / tw))
    hi_ramp = (freqs > hi) & (freqs <= hi + tw)
    mask[hi_ramp] = 0.5 * (1.0 + torch.cos(math.pi * (freqs[hi_ramp] - hi) / tw))
    return mask


def _shrink_cov(x: torch.Tensor, lam: float) -> torch.Tensor:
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
    """Compute causal pre-whitened Riemannian tangent vectors + 62-ch log-power deltas."""
    n_trials, n_ch, _, _ = eeg_13s.shape
    tri_r, tri_c = torch.triu_indices(n_ch, n_ch, device=device)
    tri_w = torch.where(tri_r == tri_c, 1.0, math.sqrt(2.0)).to(device=device, dtype=torch.float32)
    n_tri = int(tri_r.numel())
    n_bands = len(RIEM_BANDS)

    tsm_out = np.zeros((n_trials, n_bands * 3, n_tri), dtype=np.float16)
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

                ref_ok = xr.var(dim=-1, unbiased=False).mean(dim=-1) > 1e-4
                rmask = ref_ok.float().unsqueeze(-1)
                pr = xr.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                pe = xe.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                pl = xl.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                pc = xc.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
                pow_chunks.extend([(pe - pr) * rmask, (pl - pr) * rmask, (pl - pe) * rmask, (pc - pr) * rmask])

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


def _gpu_dual_krr_cv(
    x_tr: torch.Tensor,
    y_s: np.ndarray,
    y_v: np.ndarray,
    y_a: np.ndarray,
    df_tr: pd.DataFrame,
    x_ev: torch.Tensor,
    x_test: torch.Tensor,
    *,
    kernel: str = "linear",
    alphas: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
    gammas: tuple[float, ...] = (0.05, 0.15, 0.40),
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Exact GPU Dual Linear or RBF Kernel Multi-Task Ridge via float64 Cholesky (invincible to degenerate eigenvalues)."""
    device = x_tr.device
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
    z_tr = ((x_tr - mu) / sd).clamp(-6.0, 6.0)
    z_ev = ((x_ev - mu) / sd).clamp(-6.0, 6.0)
    z_te = ((x_test - mu) / sd).clamp(-6.0, 6.0)
    rms = z_tr.pow(2).sum(dim=1).mean().sqrt().clamp(min=1e-4)
    z_tr, z_ev, z_te = z_tr / rms, z_ev / rms, z_te / rms

    def _kmat(a: torch.Tensor, b: torch.Tensor, g: float) -> torch.Tensor:
        gram = (a @ b.T).double()
        if kernel == "linear":
            return gram
        na = a.pow(2).sum(dim=1, keepdim=True).double()
        nb = b.pow(2).sum(dim=1, keepdim=True).T.double()
        return torch.exp(-g * (na + nb - 2.0 * gram).clamp(min=0.0))

    ipf, itf = inner_blocked_folds(df_tr, k=3, salt=f"gkrr-{kernel}")
    y_mat = torch.from_numpy(np.column_stack([y_s - y_s.mean(), y_v, y_a])).to(device=device, dtype=torch.float64)
    y_bin = y_s.astype(int)
    pc = df_tr["participant_id"].astype("category").cat.codes.to_numpy(np.int64)

    g_grid = (0.0,) if kernel == "linear" else gammas
    best_cfg = (g_grid[0], alphas[len(alphas) // 2])
    best_auc = -1.0
    best_in = np.zeros((len(df_tr), 3), dtype=np.float32)

    for g in g_grid:
        k_tr = _kmat(z_tr, z_tr, g)
        oof_in = {a: np.zeros((len(df_tr), 3), dtype=np.float32) for a in alphas}
        for p in range(3):
            for t in range(3):
                tr_t = torch.from_numpy(np.where((ipf != p) & (itf != t))[0]).to(device)
                ev_i = np.where((ipf == p) & (itf == t))[0]
                ev_t = torch.from_numpy(ev_i).to(device)
                k_sub = k_tr.index_select(0, tr_t).index_select(1, tr_t)
                k_cross = k_tr.index_select(0, ev_t).index_select(1, tr_t)
                y_sub = y_mat.index_select(0, tr_t)
                eye_sub = torch.eye(k_sub.shape[0], device=device, dtype=torch.float64)
                for a in alphas:
                    chol = torch.linalg.cholesky(k_sub + float(a) * eye_sub)
                    coef_sub = torch.cholesky_solve(y_sub, chol)
                    oof_in[a][ev_i] = (k_cross @ coef_sub).float().cpu().numpy()
        for a in alphas:
            pv, pa = oof_in[a][:, 1], oof_in[a][:, 2]
            sc = pa / max(float(np.std(pa)), 1e-6) - pv / max(float(np.std(pv)), 1e-6)
            auc = _within_id_auc_subset(y_bin, sc, pc)
            if auc > best_auc:
                best_auc, best_cfg, best_in = auc, (g, a), oof_in[a]

    g_opt, a_opt = best_cfg
    k_full = _kmat(z_tr, z_tr, g_opt)
    eye_full = torch.eye(k_full.shape[0], device=device, dtype=torch.float64)
    chol_full = torch.linalg.cholesky(k_full + float(a_opt) * eye_full)
    coef = torch.cholesky_solve(y_mat, chol_full)

    ev_raw = (_kmat(z_ev, z_tr, g_opt) @ coef).float().cpu().numpy()
    te_raw = (_kmat(z_te, z_tr, g_opt) @ coef).float().cpu().numpy()

    # Standardize strictly using inner OOF train stats (zero fold offset!)
    mu_d, sd_d = float(np.mean(best_in[:, 0])), max(float(np.std(best_in[:, 0])), 1e-6)
    mu_v, sd_v = float(np.mean(best_in[:, 1])), max(float(np.std(best_in[:, 1])), 1e-6)
    mu_a, sd_a = float(np.mean(best_in[:, 2])), max(float(np.std(best_in[:, 2])), 1e-6)

    def _pack(arr: np.ndarray) -> dict[str, np.ndarray]:
        zd = (arr[:, 0] - mu_d) / sd_d
        zv = (arr[:, 1] - mu_v) / sd_v
        za = (arr[:, 2] - mu_a) / sd_a
        zva = (za - zv) / math.sqrt(2.0)
        return {"direct": zd, "v": zv, "a": za, "va": zva, "blend": 0.45 * zd + 0.55 * zva}

    return _pack(ev_raw), _pack(te_raw)


# ---------------------------------------------------------------------------
# 2. Fast, High-SNR Neural Architectures (Strictly Causal [-3, 10) s)
# ---------------------------------------------------------------------------


def _augment_eeg_light(x: torch.Tensor, *, has_ref: bool = True) -> torch.Tensor:
    bsz, n_ch, _ = x.shape
    x = x * (1.0 + 0.06 * torch.randn((bsz, n_ch, 1), device=x.device, dtype=x.dtype))
    ch_keep = (torch.rand((bsz, n_ch, 1), device=x.device) > 0.05).to(x.dtype) / 0.95
    x = x * ch_keep + 0.03 * torch.randn_like(x)
    shift = int(torch.randint(-6, 7, (1,)).item())
    if shift != 0:
        if has_ref:
            clip = torch.roll(x[:, :, 3 * EEG_FS :], shifts=shift, dims=-1)
            x = torch.cat([x[:, :, : 3 * EEG_FS], clip], dim=-1)
        else:
            x = torch.roll(x, shifts=shift, dims=-1)
    return x


def _augment_periph_light(
    ecg: torch.Tensor, eda: torch.Tensor, resp: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ecg = ecg * (1.0 + 0.06 * torch.randn((ecg.shape[0], ecg.shape[1], 1), device=ecg.device)) + 0.02 * torch.randn_like(ecg)
    eda = eda * (1.0 + 0.06 * torch.randn((eda.shape[0], eda.shape[1], 1), device=eda.device)) + 0.015 * torch.randn_like(eda)
    resp = resp * (1.0 + 0.06 * torch.randn((resp.shape[0], resp.shape[1], 1), device=resp.device)) + 0.02 * torch.randn_like(resp)
    return ecg, eda, resp


def _causal_phase_pool_mean_logvar(h: torch.Tensor) -> torch.Tensor:
    t_len = h.shape[-1]
    i_ref = max(1, round(t_len * 3.0 / 13.0))
    i_mid = max(i_ref + 1, round(t_len * 8.0 / 13.0))
    hr, he, hl = h[:, :, :i_ref], h[:, :, i_ref:i_mid], h[:, :, i_mid:]
    mr, me, ml = hr.mean(dim=-1), he.mean(dim=-1), hl.mean(dim=-1)
    vr = hr.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
    ve = he.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
    vl = hl.var(dim=-1, unbiased=False).clamp(min=1e-5).log()
    return torch.cat([me - mr, ml - mr, ml - me, me, ml, ve - vr, vl - vr, vl - ve], dim=-1)


class ShallowFBCSPNetDelta(nn.Module):
    """Multi-scale filter-bank spatial CNN with quadratic log-variance oscillatory pooling."""

    def __init__(self, n_chans: int = 62, n_per_scale: int = 10, dropout: float = 0.42) -> None:
        super().__init__()
        self.n_chans = n_chans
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
        xf = x.reshape(bsz * n_ch, 1, t_len)
        tf = torch.cat([self.t_fast(xf), self.t_mid(xf), self.t_slow(xf)], dim=1)
        tf = tf.reshape(bsz, n_ch, self.n_filt, t_len).permute(0, 2, 1, 3).reshape(bsz, self.n_filt * n_ch, t_len)
        s = self.bn(self.spatial(tf))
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
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}


class MultiScaleEEGNet10s(nn.Module):
    """Compact multi-scale EEGNet over pre-RMS-normalized ``[0, 10) s`` EEG (no noisy ref subtraction)."""

    def __init__(self, n_chans: int = 62, f1_half: int = 5, d_mult: int = 2, f2: int = 20, dropout: float = 0.35) -> None:
        super().__init__()
        self.f1 = f1_half * 2
        self.t_short = nn.Conv1d(1, f1_half, 31, padding=15, bias=False)
        self.t_long = nn.Conv1d(1, f1_half, 63, padding=31, bias=False)
        self.bn1 = nn.BatchNorm2d(self.f1)
        self.block1 = nn.Sequential(
            nn.Conv1d(self.f1 * n_chans, self.f1 * d_mult, 1, groups=self.f1, bias=False),
            nn.BatchNorm1d(self.f1 * d_mult),
            nn.ELU(),
            nn.AvgPool1d(4),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(self.f1 * d_mult, self.f1 * d_mult, 15, padding=7, groups=self.f1 * d_mult, bias=False),
            nn.Conv1d(self.f1 * d_mult, f2, 1, bias=False),
            nn.BatchNorm1d(f2),
            nn.ELU(),
            nn.AvgPool1d(8),
            nn.Dropout(dropout),
        )
        self.embed_dim = f2 * 4
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, n_ch, t_len = x.shape
        xf = x.reshape(bsz * n_ch, 1, t_len)
        h = torch.cat([self.t_short(xf), self.t_long(xf)], dim=1)
        h = h.reshape(bsz, n_ch, self.f1, t_len).permute(0, 2, 1, 3).contiguous()
        h = self.bn1(h).reshape(bsz, self.f1 * n_ch, t_len)
        h = self.block2(self.block1(h))
        mid = max(1, h.shape[-1] // 2)
        me = h[:, :, :mid].mean(dim=-1)
        ml = h[:, :, mid:].mean(dim=-1)
        sd = h.std(dim=-1, unbiased=False)
        z = self.norm(torch.cat([me, ml, ml - me, sd], dim=-1))
        out = self.head(z)
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}


class MultiScaleEEGConformerDelta(nn.Module):
    """Dual linear + log-power patch stem + 2-layer Pre-Norm Transformer over ``[-3, 10) s``."""

    def __init__(self, n_chans: int = 62, d_model: int = 64, dropout: float = 0.30) -> None:
        super().__init__()
        self.n_lin = 20
        self.n_pow = 20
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
            d_model=d_model, nhead=4, dim_feedforward=d_model * 3, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.attn_w = nn.Linear(d_model, 1)
        self.head_norm = nn.LayerNorm(d_model * 5)
        self.drop = nn.Dropout(0.35)
        self.head = nn.Linear(d_model * 5, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, n_ch, t_len = x.shape
        xf = x.reshape(bsz * n_ch, 1, t_len)
        hl = self.t_lin(xf).reshape(bsz, n_ch, self.n_lin, t_len).permute(0, 2, 1, 3).reshape(bsz, self.n_lin * n_ch, t_len)
        hl = self.s_lin(hl)
        hp = self.t_pow(xf).reshape(bsz, n_ch, self.n_pow, t_len).permute(0, 2, 1, 3).reshape(bsz, self.n_pow * n_ch, t_len)
        hp = torch.log(self.pool_pow(self.bn_pow(self.s_pow(hp)).pow(2)).clamp(min=1e-5))
        h = self.proj(torch.cat([hl, hp], dim=1).transpose(1, 2))
        seq_len = h.shape[1]
        seq = self.norm(self.encoder(h + self.pos_emb[:, :seq_len, :]))
        i_ref = max(1, round(seq_len * 3.0 / 13.0))
        i_mid = max(i_ref + 1, round(seq_len * 8.0 / 13.0))
        mr, me, ml = seq[:, :i_ref, :].mean(dim=1), seq[:, i_ref:i_mid, :].mean(dim=1), seq[:, i_mid:, :].mean(dim=1)
        clip = seq[:, i_ref:, :]
        att = (torch.softmax(self.attn_w(clip), dim=1) * clip).sum(dim=1)
        z = self.head_norm(torch.cat([me - mr, ml - mr, ml - me, att - mr, ml], dim=-1))
        out = self.head(self.drop(z))
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}


class CompactPeriphEncoder(nn.Module):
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
        self.enc = CompactPeriphEncoder(2, hidden=16, kernel=7, pool1=2, dropout=0.35)
        self.drop = nn.Dropout(0.30)
        self.head = nn.Linear(self.enc.embed_dim, 3)

    def forward(self, eda: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.head(self.drop(self.enc(eda)))
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}


class RawPeriphGatedNet(nn.Module):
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
        vm = torch.stack([valid3[:, 1], valid3[:, 0], valid3[:, 2]], dim=1).float()
        if self.training and self.mod_drop > 0:
            keep = (torch.rand_like(vm) > self.mod_drop).float()
            keep = torch.where((keep * vm).sum(dim=1, keepdim=True) < 0.5, torch.ones_like(keep), keep)
            vm = vm * keep
        stack = torch.stack(zs, dim=1) * vm.unsqueeze(-1)
        w = torch.softmax(self.gate(stack).squeeze(-1) - (1.0 - vm) * 1e4, dim=1).unsqueeze(-1)
        fused = torch.cat([(w * stack).sum(dim=1), zs[0] * vm[:, 0:1], (zs[1] * vm[:, 1:2] + zs[2] * vm[:, 2:3]) * 0.5], dim=-1)
        out = self.head(fused)
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "aux": [self.aux_heads[i](zs[i]) for i in range(3)]}


class CompactMMFBCSPNet(nn.Module):
    """Compact end-to-end gated ShallowFBCSPNetDelta + RawPeriph CNN with modality dropout & aux heads."""

    def __init__(self, d_proj: int = 40, mod_drop: float = 0.25) -> None:
        super().__init__()
        self.mod_drop = mod_drop
        self.eeg_enc = ShallowFBCSPNetDelta(n_per_scale=8, dropout=0.40)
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
        self, eeg: torch.Tensor, ecg: torch.Tensor, eda: torch.Tensor, resp: torch.Tensor, valid4: torch.Tensor
    ) -> dict[str, Any]:
        zs = [
            self.projs[0](self.eeg_enc.encode(eeg)),
            self.projs[1](self.eda_enc(eda)),
            self.projs[2](self.ecg_enc(ecg)),
            self.projs[3](self.resp_enc(resp)),
        ]
        vm = torch.stack([valid4[:, 0], valid4[:, 2], valid4[:, 1], valid4[:, 3]], dim=1).float()
        if self.training and self.mod_drop > 0:
            keep = (torch.rand_like(vm) > self.mod_drop).float()
            keep = torch.where((keep * vm).sum(dim=1, keepdim=True) < 0.5, torch.ones_like(keep), keep)
            vm = vm * keep
        stack = torch.stack(zs, dim=1) * vm.unsqueeze(-1)
        w = torch.softmax(self.gate(stack).squeeze(-1) - (1.0 - vm) * 1e4, dim=1).unsqueeze(-1)
        pooled_w = (w * stack).sum(dim=1)
        pooled_m = stack.sum(dim=1) / vm.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = self.head(torch.cat([pooled_w, pooled_m], dim=-1))
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "aux": [self.aux_heads[i](zs[i]) for i in range(4)]}


# ---------------------------------------------------------------------------
# 3. Fast Person-Grouped Multi-Task + Ranking Trainer (~3-4 min / model on H100)
# ---------------------------------------------------------------------------


def _compute_loss(
    out: dict[str, Any],
    ts: torch.Tensor,
    tv: torch.Tensor,
    ta: torch.Tensor,
    tr_rk: torch.Tensor,
    tp: torch.Tensor,
    pos_w: torch.Tensor,
    rank_w: float = 0.30,
) -> torch.Tensor:
    s_log = out["stress"].float()
    v_p = out["valence"].float()
    a_p = out["arousal"].float()
    loss = (
        rank_w * intra_subject_ranking_loss(s_log, ts, tp, min_gap=0.5)
        + (1.0 - rank_w) * F.binary_cross_entropy_with_logits(s_log, ts, pos_weight=pos_w)
        + 0.50 * F.smooth_l1_loss(v_p, tv)
        + 0.50 * F.smooth_l1_loss(a_p, ta)
        + 0.15 * intra_subject_ranking_loss(a_p - v_p, tr_rk, tp, min_gap=2.0)
    )
    if "aux" in out:
        aux_loss = s_log.sum() * 0.0
        for a_out in out["aux"]:
            as_l, av_p, aa_p = a_out[:, 0].float(), a_out[:, 1].float(), a_out[:, 2].float()
            aux_loss = aux_loss + (
                0.35 * intra_subject_ranking_loss(as_l, ts, tp, min_gap=0.5)
                + 0.65 * F.binary_cross_entropy_with_logits(as_l, ts, pos_weight=pos_w)
                + 0.35 * F.smooth_l1_loss(av_p, tv)
                + 0.35 * F.smooth_l1_loss(aa_p, ta)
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
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 16,
    lr: float = 1.6e-3,
    wd: float = 4e-2,
    rank_w: float = 0.30,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    t0 = time.monotonic()
    n_dev = len(dev_df)
    n_test = len(tensors_test["valid"])
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)

    oof = {k: np.zeros(n_dev, dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    test_acc = {k: np.zeros(n_test, dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")}
    n_params = 0
    val_epochs = {5, 8, 10, 12, 14, epochs - 1}

    def _forward_batch(model: nn.Module, src: dict[str, torch.Tensor], idx_t: torch.Tensor, train: bool) -> dict[str, Any]:
        if mode == "eeg13":
            x = src["eeg"].index_select(0, idx_t).float()
            if train:
                x = _augment_eeg_light(x, has_ref=True)
            return model(x)
        if mode == "eeg10":
            x = src["eeg"].index_select(0, idx_t)[:, :, 3 * EEG_FS :].float()
            if train:
                x = _augment_eeg_light(x, has_ref=False)
            return model(x)
        if mode == "eda":
            x = src["eda"].index_select(0, idx_t).float()
            if train:
                x = x * (1.0 + 0.06 * torch.randn((x.shape[0], x.shape[1], 1), device=device)) + 0.015 * torch.randn_like(x)
            return model(x)
        if mode == "periph":
            ecg = src["ecg"].index_select(0, idx_t).float()
            eda = src["eda"].index_select(0, idx_t).float()
            resp = src["resp"].index_select(0, idx_t).float()
            v3 = src["valid"].index_select(0, idx_t)[:, 1:]
            if train:
                ecg, eda, resp = _augment_periph_light(ecg, eda, resp)
            return model(ecg, eda, resp, v3)
        if mode == "mm":
            eeg = src["eeg"].index_select(0, idx_t).float()
            ecg = src["ecg"].index_select(0, idx_t).float()
            eda = src["eda"].index_select(0, idx_t).float()
            resp = src["resp"].index_select(0, idx_t).float()
            v4 = src["valid"].index_select(0, idx_t)
            if train:
                eeg = _augment_eeg_light(eeg, has_ref=True)
                ecg, eda, resp = _augment_periph_light(ecg, eda, resp)
            return model(eeg, ecg, eda, resp, v4)
        raise ValueError(mode)

    def _predict_indices(model: nn.Module, src: dict[str, torch.Tensor], indices: np.ndarray, bsz: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
                    # Larger P x M batches (~280) for fast H100 Tensor Core throughput!
                    batches = sample_person_grouped_batches(
                        tr_sub, pc_tr, rng, people_per_batch=32, trials_per_person=10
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
                            loss = _compute_loss(out, ts, tv, ta, tr_rk, tp, pos_w, rank_w=rank_w)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    if ep in val_epochs:
                        vs, vv, va = _predict_indices(model, tensors_dev, val_sub)
                        auc_d = _within_id_auc_subset(ys_va.astype(int), vs, pc_va)
                        va_sc = va / max(float(np.std(va)), 1e-6) - vv / max(float(np.std(vv)), 1e-6)
                        auc_va = _within_id_auc_subset(ys_va.astype(int), va_sc, pc_va)
                        val_metric = 0.5 * (auc_d + auc_va)
                        if len(top_states) < 2 or val_metric > top_states[-1][0]:
                            st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            top_states.append((val_metric, st))
                            top_states.sort(key=lambda item: item[0], reverse=True)
                            top_states = top_states[:2]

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
                    w_k = 1.0 / len(top_states)
                    val_s_acc += vs * w_k
                    val_v_acc += vv * w_k
                    val_a_acc += va * w_k
                    sd_ev_s += es * w_k
                    sd_ev_v += ev_v * w_k
                    sd_ev_a += ev_a * w_k
                    sd_te_s += ts_p * w_k
                    sd_te_v += tv_p * w_k
                    sd_te_a += ta_p * w_k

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
        f"GPU Hill-Climb R1 (Fast V2) on {torch.cuda.get_device_name(0)}: "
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
    valid_13 = data["valid"][:, :, :13].any(axis=2)
    del data
    gc.collect()
    print(f"Loaded & sliced [-3, 10) s in {load_s}s | eeg={eeg_13.shape}", flush=True)

    results: dict[str, Any] = {
        "study": "study12_gpu_hillclimb_r1_v2",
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
        res_dir, _ = _evaluate_score(dev_df, oof_d["direct"], ref_pp=ref_pp)
        res_va, _ = _evaluate_score(dev_df, oof_d["va"], ref_pp=ref_pp)
        res_bl, pp_bl = _evaluate_score(dev_df, oof_d["blend"], ref_pp=ref_pp)
        res_aff = ssl_eval.evaluate_valence_arousal(
            dev_df, pd.Series(oof_d["v"], index=dev_df.index), pd.Series(oof_d["a"], index=dev_df.index)
        )
        results["models"][m_name] = {**meta, "direct": res_dir, "va": res_va, "blend": res_bl, "affect": res_aff}
        print(
            f"  ==> {m_name:32s} | dir={res_dir['within_id_auc']:.4f} "
            f"va={res_va['within_id_auc']:.4f} blend={res_bl['within_id_auc']:.4f} "
            f"(same_fit={res_bl['same_fit']['mean_auc']:.4f}, F1={res_bl['macro_f1_calibrated']:.4f})",
            flush=True,
        )
        for suffix in ("direct", "va", "blend", "v", "a"):
            full = np.full(len(grid), np.nan, dtype=np.float32)
            full[dev_idx] = oof_d[suffix]
            full[test_idx] = test_d[suffix]
            pred_cols[f"{m_name}_{suffix}"] = full
        return pp_bl

    # ------------------------------------------------------------------
    # Family 1: Filter-Bank Causal Pre-Whitened Riemannian TSM (Lin + RBF)
    # ------------------------------------------------------------------
    t_r = time.monotonic()
    print("\n--- Family 1: Filter-Bank Causal Pre-Whitened Riemannian TSM (Linear + RBF) ---", flush=True)
    tsm_all, pow_all = extract_causal_riemannian_features(eeg_13, device)
    print(f"Extracted Riemannian TSM {tsm_all.shape} + LogPow62 {pow_all.shape} in {time.monotonic() - t_r:.1f}s", flush=True)

    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    tsm_dev = torch.from_numpy(tsm_all[dev_idx].astype(np.float32)).to(device)
    tsm_te = torch.from_numpy(tsm_all[test_idx].astype(np.float32)).to(device)
    pow_dev = torch.from_numpy(pow_all[dev_idx].astype(np.float32)).to(device)
    pow_te = torch.from_numpy(pow_all[test_idx].astype(np.float32)).to(device)
    del tsm_all, pow_all
    gc.collect()

    krr_names = ("fb_riem_tsm_lin", "fb_riem_tsm_rbf", "fb_logpow62_lin", "fb_logpow62_rbf")
    krr_oofs = {nm: {k: np.zeros(len(dev_df), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")} for nm in krr_names}
    krr_tes = {nm: {k: np.zeros(len(test_idx), dtype=np.float32) for k in ("direct", "v", "a", "va", "blend")} for nm in krr_names}

    for p in range(3):
        for t in range(3):
            tr_i = np.where((pf != p) & (tf != t))[0]
            ev_i = np.where((pf == p) & (tf == t))[0]
            tr_t, ev_t = torch.from_numpy(tr_i).to(device), torch.from_numpy(ev_i).to(device)
            df_tr = dev_df.iloc[tr_i].reset_index(drop=True)
            ys_tr, yv_tr, ya_tr, _, _ = _make_targets(dev_df, tr_i)

            for nm, x_d, x_t, kern in (
                ("fb_riem_tsm_lin", tsm_dev, tsm_te, "linear"),
                ("fb_riem_tsm_rbf", tsm_dev, tsm_te, "rbf"),
                ("fb_logpow62_lin", pow_dev, pow_te, "linear"),
                ("fb_logpow62_rbf", pow_dev, pow_te, "rbf"),
            ):
                ev_d, te_d = _gpu_dual_krr_cv(
                    x_d.index_select(0, tr_t), ys_tr, yv_tr, ya_tr, df_tr, x_d.index_select(0, ev_t), x_t, kernel=kern
                )
                for k in krr_oofs[nm]:
                    krr_oofs[nm][k][ev_i] = ev_d[k]
                    krr_tes[nm][k] += te_d[k] / 9.0

    r_sec = round(time.monotonic() - t_r, 1)
    ref_pp = _register("fb_riem_tsm_lin", krr_oofs["fb_riem_tsm_lin"], krr_tes["fb_riem_tsm_lin"], {"seconds": r_sec})
    for nm in krr_names[1:]:
        _register(nm, krr_oofs[nm], krr_tes[nm], {"seconds": r_sec}, ref_pp=ref_pp)

    del tsm_dev, tsm_te, pow_dev, pow_te
    torch.cuda.empty_cache()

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
    # Families 2-6: Fast High-SNR Neural Architectures (~16 min total!)
    # ------------------------------------------------------------------
    neural_specs = [
        ("shallow_fbcsp_delta_v2", lambda: ShallowFBCSPNetDelta(), "eeg13", (0, 1, 2), 16, 1.6e-3, 5e-2, 0.30),
        ("eegnet_multiscale_10s_v2", lambda: MultiScaleEEGNet10s(), "eeg10", (0, 1, 2), 16, 1.8e-3, 4e-2, 0.25),
        ("conformer_fbcsp_delta_v2", lambda: MultiScaleEEGConformerDelta(), "eeg13", (0, 1), 16, 1.1e-3, 5e-2, 0.30),
        ("raw_eda_cnn_v2", lambda: RawEdaNet(), "eda", (0, 1, 2), 18, 2.0e-3, 5e-2, 0.30),
        ("raw_periph_mm_cnn_v2", lambda: RawPeriphGatedNet(), "periph", (0, 1, 2), 18, 1.8e-3, 5e-2, 0.30),
        ("compact_mm_fbcsp_periph_v2", lambda: CompactMMFBCSPNet(), "mm", (0, 1), 16, 1.5e-3, 5e-2, 0.30),
    ]
    all_oof_blends: dict[str, np.ndarray] = {nm: krr_oofs[nm]["blend"] for nm in krr_names}
    for m_name, fn, mode, seeds, epochs, lr, wd, rw in neural_specs:
        print(f"\n--- Training {m_name} ({mode}, {len(seeds)} seeds x 9 folds, {epochs} ep) ---", flush=True)
        oof_d, te_d, meta = train_cv_neural_model(
            m_name, fn, mode, dev_df, tensors_dev, tensors_test, device,
            seeds=seeds, epochs=epochs, lr=lr, wd=wd, rank_w=rw,
        )
        _register(m_name, oof_d, te_d, meta, ref_pp=ref_pp)
        all_oof_blends[m_name] = oof_d["blend"]
        torch.cuda.empty_cache()

    def _fold_z_avg(keys: list[str]) -> np.ndarray:
        out = np.zeros(len(dev_df), dtype=np.float32)
        for p in range(3):
            for t in range(3):
                tr_m, ev_m = (pf != p) & (tf != t), (pf == p) & (tf == t)
                acc = np.zeros(int(ev_m.sum()), dtype=np.float32)
                for k in keys:
                    arr = all_oof_blends[k]
                    mu, sd = float(np.mean(arr[tr_m])), max(float(np.std(arr[tr_m])), 1e-6)
                    acc += (arr[ev_m] - mu) / sd
                out[ev_m] = acc / len(keys)
        return out

    combos = {
        "gpu_v2_eeg_only_ensemble": [
            "fb_riem_tsm_lin",
            "fb_riem_tsm_rbf",
            "fb_logpow62_lin",
            "fb_logpow62_rbf",
            "shallow_fbcsp_delta_v2",
            "eegnet_multiscale_10s_v2",
            "conformer_fbcsp_delta_v2",
        ],
        "gpu_v2_all_multimodal_ensemble": list(all_oof_blends.keys()),
    }
    results["gpu_ensembles"] = {}
    for cname, keys in combos.items():
        sc = _fold_z_avg(keys)
        res_c, _ = _evaluate_score(dev_df, sc, ref_pp=ref_pp)
        results["gpu_ensembles"][cname] = {"members": keys, **res_c}
        print(
            f"  *** ENSEMBLE {cname:32s} | within_id_auc={res_c['within_id_auc']:.4f} "
            f"(same_fit={res_c['same_fit']['mean_auc']:.4f}, F1={res_c['macro_f1_calibrated']:.4f})",
            flush=True,
        )

    pred_df = pd.DataFrame({"trial_id": grid["trial_id"], "split": grid["split"], **pred_cols})
    pred_path = feat_dir / "hillclimb_gpu_r1_preds.parquet"
    pred_df.to_parquet(pred_path, index=False)

    results["total_seconds"] = round(time.monotonic() - t_all, 1)
    out_json = pub / "gpu_hillclimb_eeg.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} & {pred_path} ({len(pred_df)} rows x {len(pred_df.columns)} cols) in {results['total_seconds']}s", flush=True)
