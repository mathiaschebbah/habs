"""HABS H100 GPU Job A: Multimodal foundation-model encoders, full-weight fine-tuning, and continued SSL pretraining.

Evaluates strictly inside the canonical HABS development split
(``habs-ssl-2026-11-24-b``, 12,693 trials, 228 IDs, 66 themes) on strictly
intra-clip ``[0, 10) s`` signals (with ``[-3, 0) s`` pre-stimulus reference
only; zero ``[10, 12) s`` post-clip leakage) under 3x3 blocked ``person x theme``
outer CV and strict person-and-theme-disjoint inner early stopping:

1. ``reve_frozen_eeg_head``: Frozen REVE-base ``[0, 10) s`` + attention-pooling head (reference).
2. ``reve_frozen_mm_encoders``: Frozen REVE-base + dedicated trainable raw-signal
   encoders for ECG (128 Hz), EDA (16 Hz), and Resp (16 Hz) + Cross-Modal Attention Fusion.
3. ``reve_ft_top4_eeg``: Full-weight (non-LoRA) fine-tuning of REVE-base top 4 blocks
   (layers 18..21, ~12.6M trainable params) with layerwise LR decay on EEG alone.
4. ``reve_ft_top4_mm_encoders``: Joint end-to-end full-weight fine-tuning of REVE-base
   top 4 blocks + dedicated ECG/EDA/Resp encoders + Cross-Modal Attention Fusion.
5. ``reve_dapt_jepa``: Fold-isolated continued self-supervised JEPA pretraining
   initialized from pretrained REVE-base top 6 blocks (18.9M params) on training-fold
   video (``[0, 5) -> [5, 10)`` separately encoded for zero leakage) + training-fold
   unlabeled resting-state EEG; evaluated via frozen linear probes AND multimodal fine-tuning.
6. ``reve_crossmodal_jepa``: Fold-isolated multimodal cross-modal JEPA pretraining
   initialized from pretrained REVE-base top 6 blocks + dedicated ECG/EDA/Resp encoders
   (predicting peripheral latents from EEG and EEG from peripheral + future prediction);
   evaluated via frozen linear probes AND multimodal fine-tuning.
7. ``eegpt_frozen_head``, ``eegpt_ft_eeg``, ``eegpt_ft_mm_encoders``: Second pretrained
   foundation model (EEGPT, 25.3M), comparing frozen head, full-weight top-block
   fine-tuning on EEG alone, and joint multimodal fine-tuning with dedicated ECG/EDA/Resp encoders.

All subject-level arrays stay private; only aggregate JSON metrics are written to ``public/``.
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
import torchaudio.functional as TAF
from decoding import ssl_eval, study09_extract
from decoding.ssl_audit import CANONICAL_62
from decoding.ssl_data import load_dataset_multimodal, load_dev_resting_windows
from decoding.ssl_fm_extract import EEGPT_54_CHANS, make_chs_info
from decoding.ssl_models import (
    PeripheralPatchTokenizer,
    TransformerBlock,
    count_parameters,
    effective_rank,
    vicreg_loss,
)
from decoding.study09_lora import (
    _internal_person_theme_val_split,
    intra_subject_ranking_loss,
    sample_person_grouped_batches,
)
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from habs_stress.protocol import inner_blocked_folds
from habs_stress.pub_revision import _preprocess_fit_transform, stress_label

REVE_POS_REV = "befa5b57a455b77cf302daf610c2e9ed8140bace"
REVE_BASE_REV = "33841986f6cc1438d9dcdbca5a2137d60f6007d9"
MAX_WALL_S = 2850.0  # Leave generous margin below the 3600s HABS wall


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Metrics (within-ID AUC, pooled AUC, fold-calibrated Macro-F1, paired CIs)
# ---------------------------------------------------------------------------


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


def _summarize_oof(
    dev_df: pd.DataFrame,
    oof_direct: np.ndarray,
    oof_va: np.ndarray,
    oof_v: np.ndarray,
    oof_a: np.ndarray,
    ref_pp: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    y = stress_label(dev_df).to_numpy(int)
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)

    def _eval_one(sc: np.ndarray) -> tuple[dict[str, Any], dict[str, float]]:
        res = ssl_eval.evaluate_stress(dev_df, pd.Series(sc, index=dev_df.index), return_per_person=True)
        pp = res.pop("_per_person")
        pred_cal = np.zeros(len(dev_df), dtype=int)
        for p in range(3):
            for t in range(3):
                ev_m = (pf == p) & (tf == t)
                tr_m = (pf != p) & (tf != t)
                thr = _best_macro_f1_threshold(y[tr_m], sc[tr_m])
                pred_cal[ev_m] = (sc[ev_m] >= thr).astype(int)
        valid = np.isfinite(sc)
        macro_f1 = round(float(f1_score(y[valid], pred_cal[valid], average="macro", zero_division=0)), 4)
        bal_acc = round(float(balanced_accuracy_score(y[valid], pred_cal[valid])), 4)
        pooled_auc = round(float(roc_auc_score(y[valid], sc[valid])), 4)
        res["macro_f1_calibrated"] = macro_f1
        res["balanced_accuracy"] = bal_acc
        res["pooled_auc"] = pooled_auc
        return res, pp

    res_dir, pp_dir = _eval_one(oof_direct)
    res_va, pp_va = _eval_one(oof_va)
    res_aff = ssl_eval.evaluate_valence_arousal(
        dev_df,
        pd.Series(oof_v, index=dev_df.index),
        pd.Series(oof_a, index=dev_df.index),
    )
    out: dict[str, Any] = {
        "stress_direct": res_dir,
        "stress_va": res_va,
        "affect": res_aff,
    }
    if ref_pp is not None:
        out["paired_va_vs_reve_frozen"] = ssl_eval.paired_gain_ci(pp_va, ref_pp)
        out["paired_direct_vs_reve_frozen"] = ssl_eval.paired_gain_ci(pp_dir, ref_pp)
    return out, pp_va


def _eval_frozen_linear_probe(
    dev_df: pd.DataFrame,
    feats_by_fold: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    ref_pp: dict[str, float] | None = None,
    max_pca: int = 64,
) -> dict[str, Any]:
    """Evaluate fold-isolated frozen embeddings with nested-CV Ridge V&A and LogReg."""
    from sklearn.linear_model import LogisticRegression

    n = len(dev_df)
    y = stress_label(dev_df).to_numpy(int)
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    oof_lr = np.full(n, np.nan, dtype=np.float32)
    oof_va = np.full(n, np.nan, dtype=np.float32)
    oof_v = np.full(n, np.nan, dtype=np.float32)
    oof_a = np.full(n, np.nan, dtype=np.float32)

    for p in range(3):
        for t in range(3):
            ev_m = (pf == p) & (tf == t)
            tr_m = (pf != p) & (tf != t)
            df_tr = dev_df.iloc[tr_m].reset_index(drop=True)
            y_tr = y[tr_m]
            x_tr, x_ev = feats_by_fold[(p, t)]

            # Inner 2x2 selection for alpha & C
            ipf, itf = inner_blocked_folds(df_tr, k=2, salt=f"probe-{p}-{t}")
            best_alpha, best_a_auc = 1000.0, -1.0
            for alpha in (100.0, 500.0, 2000.0, 10000.0):
                isc = np.full(len(df_tr), np.nan)
                for ip in range(2):
                    for it in range(2):
                        iev = (ipf == ip) & (itf == it)
                        itr = (ipf != ip) & (itf != it)
                        if iev.sum() < 5 or itr.sum() < 20:
                            continue
                        zt, ze = _preprocess_fit_transform(x_tr[itr], x_tr[iev], max_pca=max_pca)
                        sub = df_tr.iloc[itr]
                        ppl = sub["participant_id"]
                        yv = (sub["rating_valence"] - sub["rating_valence"].groupby(ppl).transform("mean")).to_numpy(float)
                        ya = (sub["rating_arousal"] - sub["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(float)
                        xm = zt.mean(axis=0, keepdims=True)
                        u, s, vt = np.linalg.svd(zt - xm, full_matrices=False)
                        sh = s / (s * s + alpha)
                        cv = vt.T @ (sh * (u.T @ (yv - yv.mean())))
                        ca = vt.T @ (sh * (u.T @ (ya - ya.mean())))
                        pv_t = yv.mean() + (zt - xm) @ cv
                        pa_t = ya.mean() + (zt - xm) @ ca
                        pv_e = yv.mean() + (ze - xm) @ cv
                        pa_e = ya.mean() + (ze - xm) @ ca
                        isc[iev] = pa_e / max(float(np.std(pa_t)), 1e-6) - pv_e / max(float(np.std(pv_t)), 1e-6)
                pmap = ssl_eval.person_stress_aucs(
                    df_tr,
                    pd.Series(isc, index=df_tr.index),
                    pd.Series(y_tr == 1, index=df_tr.index),
                    pd.Series(y_tr == 0, index=df_tr.index),
                )
                val = float(np.mean(list(pmap.values()))) if pmap else 0.5
                if val > best_a_auc:
                    best_a_auc = val
                    best_alpha = alpha

            zt_f, ze_f = _preprocess_fit_transform(x_tr, x_ev, max_pca=max_pca)
            ppl = df_tr["participant_id"]
            yv = (df_tr["rating_valence"] - df_tr["rating_valence"].groupby(ppl).transform("mean")).to_numpy(float)
            ya = (df_tr["rating_arousal"] - df_tr["rating_arousal"].groupby(ppl).transform("mean")).to_numpy(float)
            xm = zt_f.mean(axis=0, keepdims=True)
            u, s, vt = np.linalg.svd(zt_f - xm, full_matrices=False)
            sh = s / (s * s + best_alpha)
            cv = vt.T @ (sh * (u.T @ (yv - yv.mean())))
            ca = vt.T @ (sh * (u.T @ (ya - ya.mean())))
            pv_t = yv.mean() + (zt_f - xm) @ cv
            pa_t = ya.mean() + (zt_f - xm) @ ca
            pv_e = yv.mean() + (ze_f - xm) @ cv
            pa_e = ya.mean() + (ze_f - xm) @ ca
            oof_v[ev_m] = pv_e.astype(np.float32)
            oof_a[ev_m] = pa_e.astype(np.float32)
            oof_va[ev_m] = (pa_e / max(float(np.std(pa_t)), 1e-6) - pv_e / max(float(np.std(pv_t)), 1e-6)).astype(np.float32)

            clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=300, random_state=0).fit(zt_f, y_tr)
            oof_lr[ev_m] = clf.decision_function(ze_f).astype(np.float32)

    summary, _ = _summarize_oof(dev_df, oof_lr, oof_va, oof_v, oof_a, ref_pp=ref_pp)
    return summary


# ---------------------------------------------------------------------------
# Dedicated Peripheral Modality Encoders + Cross-Modal Attention Fusion
# ---------------------------------------------------------------------------


class PeripheralModalityBank(nn.Module):
    """Three dedicated raw-signal encoders for ECG (128 Hz), EDA (16 Hz), Resp (16 Hz).

    Accepts ``[-3, 10) s`` (13 s) tensors and outputs baseline-referenced phase-delta
    tokens ``(B, 3, d_mod)`` — one dedicated representation per peripheral modality.
    """

    def __init__(self, d_mod: int = 128) -> None:
        super().__init__()
        self.d_mod = d_mod
        self.ecg_tok = PeripheralPatchTokenizer(2, d_mod, kernel=9)
        self.eda_tok = PeripheralPatchTokenizer(2, d_mod, kernel=5)
        self.resp_tok = PeripheralPatchTokenizer(2, d_mod, kernel=5)
        self.proj = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(d_mod * 3), nn.Linear(d_mod * 3, d_mod), nn.GELU(), nn.LayerNorm(d_mod))
                for _ in range(3)
            ]
        )

    def encode_sequence(
        self, ecg: torch.Tensor, eda: torch.Tensor, resp: torch.Tensor, valid_body: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-second tokens ``(B, 3, T, d_mod)`` and trial phase-delta summary ``(B, 3, d_mod)``."""
        seqs = [self.ecg_tok(ecg), self.eda_tok(eda), self.resp_tok(resp)]
        # Mask invalid seconds cleanly
        out_seqs = []
        summaries = []
        for m, seq in enumerate(seqs):
            vm = valid_body[:, m, :].float().unsqueeze(-1)  # (B, 13, 1)
            seq_m = seq * vm
            out_seqs.append(seq_m)
            # Phase-delta pooling over ref [0:3], early [3:8], late [8:13]
            z_ref = (seq_m[:, :3, :].sum(dim=1)) / vm[:, :3, :].sum(dim=1).clamp(min=1.0)
            z_e = (seq_m[:, 3:8, :].sum(dim=1)) / vm[:, 3:8, :].sum(dim=1).clamp(min=1.0)
            z_l = (seq_m[:, 8:13, :].sum(dim=1)) / vm[:, 8:13, :].sum(dim=1).clamp(min=1.0)
            cat = torch.cat([z_e - z_ref, z_l - z_ref, z_l - z_e], dim=-1)
            summaries.append(self.proj[m](cat))
        return torch.stack(out_seqs, dim=1), torch.stack(summaries, dim=1)


class CrossModalAttentionFusionHead(nn.Module):
    """Cross-modal attention fusion combining an EEG backbone vector + 3 peripheral encoders."""

    def __init__(self, eeg_dim: int, d_mod: int = 128, dropout: float = 0.30) -> None:
        super().__init__()
        self.eeg_proj = nn.Sequential(
            nn.LayerNorm(eeg_dim),
            nn.Dropout(dropout),
            nn.Linear(eeg_dim, d_mod),
            nn.GELU(),
            nn.LayerNorm(d_mod),
        )
        self.mod_emb = nn.Parameter(torch.randn(1, 4, d_mod) * 0.02)
        self.fuse_blocks = nn.ModuleList(
            [TransformerBlock(d_mod, n_heads=4, mlp_ratio=2.5, dropout=0.20) for _ in range(2)]
        )
        self.norm = nn.LayerNorm(d_mod)
        self.gate = nn.Linear(d_mod, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_mod * 2),
            nn.Dropout(dropout),
            nn.Linear(d_mod * 2, d_mod),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(d_mod, 3),
        )

    def forward(self, z_eeg: torch.Tensor, z_body3: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fuse ``z_eeg`` (B, eeg_dim) with ``z_body3`` (B, 3, d_mod)."""
        e_tok = self.eeg_proj(z_eeg).unsqueeze(1)  # (B, 1, d_mod)
        toks = torch.cat([e_tok, z_body3], dim=1) + self.mod_emb  # (B, 4, d_mod)
        h = toks
        for blk in self.fuse_blocks:
            h = blk(h)
        h = self.norm(h)
        w = torch.softmax(self.gate(h), dim=1)  # (B, 4, 1)
        attn_pool = (w * h).sum(dim=1)
        mean_pool = h.mean(dim=1)
        feat = torch.cat([attn_pool, mean_pool], dim=-1)
        out = self.head(feat)
        return {
            "stress": out[:, 0],
            "valence": out[:, 1],
            "arousal": out[:, 2],
            "embed": feat,
        }


# ---------------------------------------------------------------------------
# REVE Top-Block Backbone (Frozen OR Full-Weight Unfrozen with LLRD)
# ---------------------------------------------------------------------------


class ReveTopBackbone(nn.Module):
    """REVE top transformer layers (frozen or full-weight unfrozen) + attention pooling."""

    def __init__(
        self,
        top_layers: nn.ModuleList | None,
        cls_query: torch.Tensor,
        *,
        embed_dim: int = 512,
        n_chans: int = 62,
        n_patches: int = 11,
        trainable_layers: bool = False,
    ) -> None:
        super().__init__()
        self.trainable_layers = bool(trainable_layers)
        self.layers = copy.deepcopy(top_layers) if top_layers is not None else nn.ModuleList()
        for p in self.layers.parameters():
            p.requires_grad = self.trainable_layers
        self.embed_dim = int(embed_dim)
        self.n_chans = int(n_chans)
        self.n_patches = int(n_patches)
        self.cls_query = nn.Parameter(cls_query.detach().clone().float())
        self.pool_norm = nn.LayerNorm(self.embed_dim)

    def forward_tokens(self, h_in: torch.Tensor) -> torch.Tensor:
        x = h_in
        if len(self.layers) == 0:
            return x.detach()
        if self.trainable_layers:
            for attn, ff in self.layers:
                x = attn(x) + x
                x = ff(x) + x
            return x
        with torch.no_grad():
            for attn, ff in self.layers:
                x = attn(x) + x
                x = ff(x) + x
        return x.detach()

    def encode_pooled(self, h_in: torch.Tensor) -> torch.Tensor:
        x = self.forward_tokens(h_in)
        bsz = x.shape[0]
        flat = x.float()
        q = self.cls_query.expand(bsz, -1, -1)
        scores = torch.matmul(q, flat.transpose(-1, -2)) / math.sqrt(self.embed_dim)
        weights = torch.softmax(scores, dim=-1)
        attn_vec = torch.matmul(weights, flat).squeeze(1)
        mean_vec = flat.mean(dim=1)
        return torch.cat([self.pool_norm(attn_vec), self.pool_norm(mean_vec)], dim=-1)


class ReveAffectModel(nn.Module):
    """Unified EEG-only or Multimodal (REVE + 3 peripheral encoders) affect model."""

    def __init__(
        self,
        backbone: ReveTopBackbone,
        *,
        multimodal: bool = False,
        d_mod: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.multimodal = bool(multimodal)
        eeg_dim = backbone.embed_dim * 2
        if self.multimodal:
            self.periph = PeripheralModalityBank(d_mod=d_mod)
            self.fusion = CrossModalAttentionFusionHead(eeg_dim=eeg_dim, d_mod=d_mod)
        else:
            self.periph = None
            self.fusion = None
            self.head = nn.Sequential(
                nn.LayerNorm(eeg_dim),
                nn.Dropout(0.35),
                nn.Linear(eeg_dim, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, 3),
            )

    def forward(
        self,
        h_in: torch.Tensor,
        body: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        z_eeg = self.backbone.encode_pooled(h_in)
        if self.multimodal:
            assert body is not None and self.periph is not None and self.fusion is not None
            _, z_b3 = self.periph.encode_sequence(*body)
            return self.fusion(z_eeg, z_b3)
        out = self.head(z_eeg)
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2], "embed": z_eeg}


# ---------------------------------------------------------------------------
# Continued SSL Pretraining (DAPT-JEPA & Cross-Modal JEPA from REVE weights!)
# ---------------------------------------------------------------------------


class ReveContinuedJEPA(nn.Module):
    """Continued JEPA pretraining initialized from pretrained REVE-base top 6 blocks.

    Leak-free design:
    - ``h16_early`` is precomputed strictly from ``[0, 5) s`` EEG alone.
    - ``h16_late`` is precomputed strictly from ``[5, 10) s`` EEG alone.
    - Context encoder (pretrained REVE layers 16..21) encodes ``h16_early`` and
      predicts EMA target encoder's (also initialized from pretrained REVE layers 16..21)
      pooled patch representation of ``h16_late``!
    - When ``cross_modal=True``, also couples dedicated ECG/EDA/Resp encoders with
      REVE EEG via bidirectional cross-modal latent JEPA prediction (EEG -> Body
      and Body -> EEG) + VICReg anti-collapse!
    """

    def __init__(
        self,
        top6_layers: nn.ModuleList,
        *,
        embed_dim: int = 512,
        d_lat: int = 128,
        cross_modal: bool = False,
    ) -> None:
        super().__init__()
        self.cross_modal = bool(cross_modal)
        self.d_lat = d_lat
        self.ctx_layers = copy.deepcopy(top6_layers)
        for p in self.ctx_layers.parameters():
            p.requires_grad = True
        self.tgt_layers = copy.deepcopy(top6_layers)
        for p in self.tgt_layers.parameters():
            p.requires_grad = False

        self.ctx_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, d_lat))
        self.tgt_proj = copy.deepcopy(self.ctx_proj)
        for p in self.tgt_proj.parameters():
            p.requires_grad = False

        # Temporal future predictor: early EEG latent -> late EEG latent
        self.pred_future = nn.Sequential(
            nn.LayerNorm(d_lat),
            nn.Linear(d_lat, d_lat * 2),
            nn.GELU(),
            nn.Linear(d_lat * 2, d_lat),
        )

        if self.cross_modal:
            self.ctx_periph = PeripheralModalityBank(d_mod=d_lat)
            self.tgt_periph = copy.deepcopy(self.ctx_periph)
            for p in self.tgt_periph.parameters():
                p.requires_grad = False
            self.pred_eeg_to_body = nn.Sequential(
                nn.LayerNorm(d_lat), nn.Linear(d_lat, d_lat * 2), nn.GELU(), nn.Linear(d_lat * 2, d_lat * 3)
            )
            self.pred_body_to_eeg = nn.Sequential(
                nn.LayerNorm(d_lat * 3), nn.Linear(d_lat * 3, d_lat * 2), nn.GELU(), nn.Linear(d_lat * 2, d_lat)
            )

    @torch.no_grad()
    def update_ema(self, progress: float, tau0: float = 0.992, tau1: float = 0.999) -> None:
        tau = tau1 - (tau1 - tau0) * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        pairs = [
            (self.ctx_layers, self.tgt_layers),
            (self.ctx_proj, self.tgt_proj),
        ]
        if self.cross_modal:
            pairs.append((self.ctx_periph, self.tgt_periph))
        for src, dst in pairs:
            for ps, pd_ in zip(src.parameters(), dst.parameters(), strict=True):
                pd_.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)

    def _run_layers(self, layers: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

    def ssl_step(
        self,
        h_early: torch.Tensor,
        h_late: torch.Tensor,
        body: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        z_e_raw = self._run_layers(self.ctx_layers, h_early).float().mean(dim=1)
        z_e = self.ctx_proj(z_e_raw)
        pred_l = self.pred_future(z_e)

        with torch.no_grad():
            t_l_raw = self._run_layers(self.tgt_layers, h_late).float().mean(dim=1)
            t_l = F.layer_norm(self.tgt_proj(t_l_raw), (self.d_lat,))

        loss_fut = F.smooth_l1_loss(pred_l, t_l)
        var_l, cov_l = vicreg_loss(z_e, var_weight=1.0, cov_weight=0.04)
        loss = loss_fut + var_l + cov_l

        if self.cross_modal and body is not None:
            _, b_ctx = self.ctx_periph.encode_sequence(*body)  # (B, 3, d_lat)
            with torch.no_grad():
                _, b_tgt = self.tgt_periph.encode_sequence(*body)
                b_tgt_n = F.layer_norm(b_tgt.reshape(len(z_e), -1), (self.d_lat * 3,))
                t_e_raw = self._run_layers(self.tgt_layers, h_early).float().mean(dim=1)
                t_e = F.layer_norm(self.tgt_proj(t_e_raw), (self.d_lat,))
            p_b = self.pred_eeg_to_body(z_e)
            p_e = self.pred_body_to_eeg(b_ctx.reshape(len(z_e), -1))
            loss_cm = 0.5 * F.smooth_l1_loss(p_b, b_tgt_n) + 0.5 * F.smooth_l1_loss(p_e, t_e)
            bv, bc = vicreg_loss(b_ctx.reshape(-1, self.d_lat), var_weight=0.5, cov_weight=0.02)
            loss = loss + loss_cm + bv + bc

        return {"loss": loss, "pred_loss": loss_fut.detach(), "z": z_e.detach()}


# ---------------------------------------------------------------------------
# Precomputation helpers for REVE
# ---------------------------------------------------------------------------


@torch.no_grad()
def precompute_reve_layer(
    reve: nn.Module,
    base_pos: torch.Tensor,
    eeg_128: np.ndarray,
    eeg_scale: np.ndarray | None,
    device: torch.device,
    *,
    layer_idx: int,
    batch_size: int = 48,
) -> tuple[torch.Tensor, int]:
    """Resample 128 Hz EEG -> 200 Hz, apply Cold-Start trial z-score, extract exact REVE layer output."""
    n = len(eeg_128)
    n_sec = eeg_128.shape[2]
    target_len = n_sec * 200

    def _prep_batch(s: int, e: int) -> torch.Tensor:
        x = torch.from_numpy(eeg_128[s:e]).to(device, dtype=torch.float32)
        if eeg_scale is not None:
            sc = torch.from_numpy(eeg_scale[s:e]).to(device, dtype=torch.float32)[:, :, None, None]
            x = x * sc
        x = x.reshape(e - s, 62, -1)
        x200 = TAF.resample(x, 128, 200)[..., :target_len]
        return study09_extract._zscore_trial_causal(x200)

    x0 = _prep_batch(0, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outs0 = reve(x0, base_pos.unsqueeze(0), return_output=True)
    seq_len, dim = outs0[layer_idx].shape[1], outs0[layer_idx].shape[2]
    n_patches = seq_len // 62
    store = torch.empty((n, seq_len, dim), dtype=torch.bfloat16, device=device)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = _prep_batch(s, e)
        pos = base_pos.unsqueeze(0).expand(e - s, -1, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = reve(xb, pos, return_output=True)
        store[s:e] = outs[layer_idx].to(torch.bfloat16)
    return store, n_patches


@torch.no_grad()
def forward_layers_batched(
    layers: nn.ModuleList, h_in: torch.Tensor, device: torch.device, batch_size: int = 64
) -> torch.Tensor:
    ly = copy.deepcopy(layers).to(device).eval()
    out = torch.empty_like(h_in)
    for s in range(0, len(h_in), batch_size):
        e = min(len(h_in), s + batch_size)
        x = h_in[s:e].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for attn, ff in ly:
                x = attn(x) + x
                x = ff(x) + x
        out[s:e] = x.to(out.dtype)
    del ly
    return out


# ---------------------------------------------------------------------------
# Generic 3x3 R4 trainer for REVE-based models
# ---------------------------------------------------------------------------


def _build_llrd_param_groups(
    model: ReveAffectModel,
    *,
    lr_head: float,
    lr_top: float,
    llrd: float = 0.70,
    weight_decay: float = 3e-2,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    # Backbone transformer layers with decaying LR from top to bottom
    n_l = len(model.backbone.layers)
    layer_param_ids: set[int] = set()
    if model.backbone.trainable_layers and n_l > 0:
        for i, blk in enumerate(model.backbone.layers):
            depth_from_top = (n_l - 1) - i
            lr_i = lr_top * (llrd ** depth_from_top)
            ps = [p for p in blk.parameters() if p.requires_grad]
            if ps:
                groups.append({"params": ps, "lr": lr_i, "weight_decay": weight_decay})
                layer_param_ids.update(id(p) for p in ps)
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in layer_param_ids]
    if rest:
        groups.append({"params": rest, "lr": lr_head, "weight_decay": weight_decay})
    return groups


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
    pc = ppl.astype("category").cat.codes.to_numpy(np.int64)
    return ys, yv, ya, vr, ar, pc


def train_eval_reve_cv(
    name: str,
    dev_df: pd.DataFrame,
    h_gpu: torch.Tensor,
    body_gpu: dict[str, torch.Tensor],
    top_layers_by_fold: dict[tuple[int, int], nn.ModuleList | None],
    cls_query_cpu: torch.Tensor,
    n_patches: int,
    device: torch.device,
    *,
    trainable_layers: bool,
    multimodal: bool,
    periph_init_by_fold: dict[tuple[int, int], dict[str, torch.Tensor]] | None = None,
    epochs: int = 14,
    lr_top: float = 5e-5,
    lr_head: float = 8e-4,
    ref_pp: dict[str, float] | None = None,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, float]]:
    n = len(dev_df)
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    oof_s = np.zeros(n, dtype=np.float32)
    oof_va = np.zeros(n, dtype=np.float32)
    oof_v = np.zeros(n, dtype=np.float32)
    oof_a = np.zeros(n, dtype=np.float32)

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    n_trainable = 0

    for p in range(3):
        for t in range(3):
            fold_seed = seed * 100 + p * 3 + t
            _set_seed(fold_seed)
            ev_idx = np.where((pf == p) & (tf == t))[0]
            tr_idx = np.where((pf != p) & (tf != t))[0]
            tr_sub, val_sub = _internal_person_theme_val_split(dev_df, tr_idx, fold_seed)

            ys_tr, yv_tr, ya_tr, vr_tr, ar_tr, pc_tr = _make_targets(dev_df, tr_sub)
            ys_va, yv_va, ya_va, _, _, _ = _make_targets(dev_df, val_sub)

            bb = ReveTopBackbone(
                top_layers_by_fold[(p, t)],
                cls_query_cpu,
                n_patches=n_patches,
                trainable_layers=trainable_layers,
            )
            net = ReveAffectModel(bb, multimodal=multimodal).to(device)
            if multimodal and periph_init_by_fold is not None and (p, t) in periph_init_by_fold:
                assert net.periph is not None
                net.periph.load_state_dict(periph_init_by_fold[(p, t)])

            n_trainable = count_parameters(net, trainable_only=True)
            pg = _build_llrd_param_groups(net, lr_head=lr_head, lr_top=lr_top)
            opt = torch.optim.AdamW(pg)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            pos_rate = float(np.clip(ys_tr.mean(), 0.05, 0.95))
            pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device)

            rng = np.random.default_rng(fold_seed + 17)
            best_val = float("inf")
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

            def _get_body(indices_t: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
                if not multimodal:
                    return None
                return (
                    body_gpu["ecg"].index_select(0, indices_t).float(),
                    body_gpu["eda"].index_select(0, indices_t).float(),
                    body_gpu["resp"].index_select(0, indices_t).float(),
                    body_gpu["valid_body"].index_select(0, indices_t),
                )

            for _ in range(epochs):
                net.train()
                batches = sample_person_grouped_batches(
                    tr_sub, pc_tr, rng, people_per_batch=16, trials_per_person=4
                )
                for bi in batches:
                    idx_t = torch.as_tensor(tr_sub[bi], dtype=torch.long, device=device)
                    hb = h_gpu.index_select(0, idx_t)
                    bb_in = _get_body(idx_t)
                    ts = torch.from_numpy(ys_tr[bi]).to(device)
                    tv = torch.from_numpy(yv_tr[bi]).to(device)
                    ta = torch.from_numpy(ya_tr[bi]).to(device)
                    pids_t = torch.from_numpy(pc_tr[bi]).to(device)
                    vr_t = torch.from_numpy(vr_tr[bi]).to(device)
                    ar_t = torch.from_numpy(ar_tr[bi]).to(device)

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = net(hb, bb_in)
                        ps, pv, pa = out["stress"].float(), out["valence"].float(), out["arousal"].float()
                        loss = (
                            F.binary_cross_entropy_with_logits(ps, ts, pos_weight=pos_w)
                            + 0.5 * F.smooth_l1_loss(pv, tv)
                            + 0.5 * F.smooth_l1_loss(pa, ta)
                            + 0.5 * intra_subject_ranking_loss(ps, ts, pids_t, min_gap=0.5)
                            + 0.25 * intra_subject_ranking_loss(pv, vr_t, pids_t, min_gap=1.5)
                            + 0.25 * intra_subject_ranking_loss(pa, ar_t, pids_t, min_gap=1.5)
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [q for q in net.parameters() if q.requires_grad], 1.5
                    )
                    opt.step()
                sched.step()

                net.eval()
                vls = []
                with torch.inference_mode():
                    for s in range(0, len(val_sub), 64):
                        sl = slice(s, min(len(val_sub), s + 64))
                        idx_t = torch.as_tensor(val_sub[sl], dtype=torch.long, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            ov = net(h_gpu.index_select(0, idx_t), _get_body(idx_t))
                            vl = (
                                F.binary_cross_entropy_with_logits(
                                    ov["stress"].float(), torch.from_numpy(ys_va[sl]).to(device), pos_weight=pos_w
                                )
                                + 0.5 * F.smooth_l1_loss(ov["valence"].float(), torch.from_numpy(yv_va[sl]).to(device))
                                + 0.5 * F.smooth_l1_loss(ov["arousal"].float(), torch.from_numpy(ya_va[sl]).to(device))
                            )
                        vls.append(float(vl.item()))
                vm = float(np.mean(vls)) if vls else float("inf")
                if vm < best_val:
                    best_val = vm
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            net.eval()

            # Compute V&A scaling SDs strictly on internal val_sub
            vv, va = [], []
            with torch.inference_mode():
                for s in range(0, len(val_sub), 64):
                    idx_t = torch.as_tensor(val_sub[s : s + 64], dtype=torch.long, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ov = net(h_gpu.index_select(0, idx_t), _get_body(idx_t))
                    vv.append(ov["valence"].float().cpu().numpy())
                    va.append(ov["arousal"].float().cpu().numpy())
            sd_v = max(float(np.std(np.concatenate(vv))) if vv else 1.0, 1e-6)
            sd_a = max(float(np.std(np.concatenate(va))) if va else 1.0, 1e-6)

            with torch.inference_mode():
                for s in range(0, len(ev_idx), 64):
                    chunk = ev_idx[s : s + 64]
                    idx_t = torch.as_tensor(chunk, dtype=torch.long, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        oe = net(h_gpu.index_select(0, idx_t), _get_body(idx_t))
                    ps_c = oe["stress"].float().cpu().numpy()
                    pv_c = oe["valence"].float().cpu().numpy()
                    pa_c = oe["arousal"].float().cpu().numpy()
                    oof_s[chunk] = ps_c
                    oof_v[chunk] = pv_c
                    oof_a[chunk] = pa_c
                    oof_va[chunk] = (pa_c / sd_a - pv_c / sd_v).astype(np.float32)

            del net, opt, sched, best_state
            torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t0, 2)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    summary, pp_va = _summarize_oof(dev_df, oof_s, oof_va, oof_v, oof_a, ref_pp=ref_pp)
    summary.update(
        {
            "n_trainable_params": n_trainable,
            "trainable_backbone": trainable_layers,
            "multimodal": multimodal,
            "gpu_seconds": elapsed,
            "peak_vram_gb": peak_gb,
        }
    )
    print(
        f"  DONE {name}: va_auc={summary['stress_va']['stress']['auc']} "
        f"dir_auc={summary['stress_direct']['stress']['auc']} "
        f"f1={summary['stress_va']['macro_f1_calibrated']} "
        f"params={n_trainable:,} ({elapsed}s)",
        flush=True,
    )
    return summary, pp_va


# ---------------------------------------------------------------------------
# Continued JEPA Pretraining runner (DAPT-JEPA EEG & Cross-Modal JEPA)
# ---------------------------------------------------------------------------


def run_reve_continued_jepa(
    name: str,
    dev_df: pd.DataFrame,
    h16_early: torch.Tensor,
    h16_late: torch.Tensor,
    h16_full: torch.Tensor,
    rest_h16_a: torch.Tensor,
    rest_h16_b: torch.Tensor,
    rest_pids: np.ndarray,
    body_gpu: dict[str, torch.Tensor],
    rest_body_gpu: dict[str, torch.Tensor],
    top6_cpu: nn.ModuleList,
    cls_query_cpu: torch.Tensor,
    n_patches_full: int,
    device: torch.device,
    *,
    cross_modal: bool,
    ref_pp: dict[str, float],
    ssl_epochs: int = 18,
) -> dict[str, Any]:
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    t0 = time.perf_counter()

    adapted_top6_by_fold: dict[tuple[int, int], nn.ModuleList] = {}
    adapted_periph_by_fold: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    frozen_feats_by_fold: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    ssl_stats = []

    for p in range(3):
        for t in range(3):
            fold_seed = 700 + p * 3 + t
            _set_seed(fold_seed)
            ev_idx = np.where((pf == p) & (tf == t))[0]
            tr_idx = np.where((pf != p) & (tf != t))[0]
            tr_pids = set(dev_df.iloc[tr_idx]["participant_id"].astype(str).unique())
            r_idx = np.where(np.isin(rest_pids, list(tr_pids)))[0]

            jepa = ReveContinuedJEPA(top6_cpu, cross_modal=cross_modal).to(device)
            opt = torch.optim.AdamW(
                [q for q in jepa.parameters() if q.requires_grad],
                lr=5e-5,
                weight_decay=3e-2,
            )
            n_tot = len(tr_idx) + len(r_idx)
            steps_per_ep = max(1, (n_tot + 63) // 64)
            total_steps = ssl_epochs * steps_per_ep
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
            rng = np.random.default_rng(fold_seed)

            step = 0
            loss_start, loss_end, erank = 0.0, 0.0, 0.0
            for ep in range(ssl_epochs):
                jepa.train()
                # Shuffle video + training-fold resting-state indices cleanly
                # Encode video as positive indices, rest as negative (-1 - r_pos)
                pool = np.concatenate([tr_idx, -1 - r_idx])
                rng.shuffle(pool)
                ep_losses = []
                last_z = None
                for s in range(0, len(pool), 64):
                    ch = pool[s : s + 64]
                    v_sel = ch[ch >= 0]
                    r_sel = -(ch[ch < 0] + 1)
                    if len(v_sel) == 0 and len(r_sel) == 0:
                        continue
                    he_parts, hl_parts = [], []
                    b_parts = [[], [], [], []]
                    if len(v_sel):
                        vt = torch.as_tensor(v_sel, dtype=torch.long, device=device)
                        he_parts.append(h16_early.index_select(0, vt))
                        hl_parts.append(h16_late.index_select(0, vt))
                        if cross_modal:
                            b_parts[0].append(body_gpu["ecg"].index_select(0, vt).float())
                            b_parts[1].append(body_gpu["eda"].index_select(0, vt).float())
                            b_parts[2].append(body_gpu["resp"].index_select(0, vt).float())
                            b_parts[3].append(body_gpu["valid_body"].index_select(0, vt))
                    if len(r_sel):
                        rt = torch.as_tensor(r_sel, dtype=torch.long, device=device)
                        he_parts.append(rest_h16_a.index_select(0, rt))
                        hl_parts.append(rest_h16_b.index_select(0, rt))
                        if cross_modal:
                            b_parts[0].append(rest_body_gpu["ecg"].index_select(0, rt).float())
                            b_parts[1].append(rest_body_gpu["eda"].index_select(0, rt).float())
                            b_parts[2].append(rest_body_gpu["resp"].index_select(0, rt).float())
                            b_parts[3].append(rest_body_gpu["valid_body"].index_select(0, rt))
                    he = torch.cat(he_parts, dim=0)
                    hl = torch.cat(hl_parts, dim=0)
                    body_t = tuple(torch.cat(bp, dim=0) for bp in b_parts) if cross_modal else None

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = jepa.ssl_step(he, hl, body_t)
                    out["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(
                        [q for q in jepa.parameters() if q.requires_grad], 1.5
                    )
                    opt.step()
                    sched.step()
                    jepa.update_ema(step / max(1, total_steps - 1))
                    step += 1
                    ep_losses.append(float(out["pred_loss"].item()))
                    last_z = out["z"]
                if ep == 0:
                    loss_start = float(np.mean(ep_losses))
                loss_end = float(np.mean(ep_losses))
                if ep == ssl_epochs - 1 and last_z is not None:
                    erank = effective_rank(last_z)

            ssl_stats.append(
                {
                    "fold": [p, t],
                    "n_rest_windows": int(len(r_idx)),
                    "loss_start": round(loss_start, 4),
                    "loss_end": round(loss_end, 4),
                    "erank": round(erank, 2),
                }
            )
            adapted_top6_by_fold[(p, t)] = copy.deepcopy(jepa.tgt_layers).cpu()
            if cross_modal:
                adapted_periph_by_fold[(p, t)] = {
                    k: v.detach().cpu().clone() for k, v in jepa.tgt_periph.state_dict().items()
                }

            # Extract frozen adapted embeddings on tr_idx & ev_idx for exact linear probe comparison
            jepa.eval()

            def _extract_adapted(indices: np.ndarray, model_ref: ReveContinuedJEPA = jepa) -> np.ndarray:
                chunks = []
                with torch.inference_mode():
                    for s in range(0, len(indices), 64):
                        it = torch.as_tensor(indices[s : s + 64], dtype=torch.long, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            x_f = model_ref._run_layers(model_ref.tgt_layers, h16_full.index_select(0, it)).float()
                            v_eeg = x_f.mean(dim=1)  # (B, 512)
                            if cross_modal:
                                _, b3 = model_ref.tgt_periph.encode_sequence(
                                    body_gpu["ecg"].index_select(0, it).float(),
                                    body_gpu["eda"].index_select(0, it).float(),
                                    body_gpu["resp"].index_select(0, it).float(),
                                    body_gpu["valid_body"].index_select(0, it),
                                )
                                vec = torch.cat([v_eeg, b3.reshape(len(v_eeg), -1)], dim=-1)
                            else:
                                vec = v_eeg
                        chunks.append(vec.cpu().numpy())
                return np.concatenate(chunks, axis=0).astype(np.float32)

            frozen_feats_by_fold[(p, t)] = (_extract_adapted(tr_idx), _extract_adapted(ev_idx))
            del jepa, opt, sched
            torch.cuda.empty_cache()

    ssl_s = round(time.perf_counter() - t0, 2)
    frozen_probe = _eval_frozen_linear_probe(dev_df, frozen_feats_by_fold, ref_pp=ref_pp, max_pca=64)
    print(
        f"  DONE {name} frozen probe: va_auc={frozen_probe['stress_va']['stress']['auc']} "
        f"lr_auc={frozen_probe['stress_direct']['stress']['auc']} (SSL {ssl_s}s)",
        flush=True,
    )

    # Also evaluate fine-tuning of top-4 adapted REVE layers (+ dedicated peripheral encoders!)
    adapted_top4_by_fold = {k: nn.ModuleList(list(v)[2:]) for k, v in adapted_top6_by_fold.items()}
    # Forward h16_full through adapted layers 16..17 per fold -> pass directly via top6 frozen/unfrozen
    # To keep memory lean, fine-tune all 6 adapted layers with strong LLRD (lr_top=4e-5, llrd=0.65)
    ft_mm, _ = train_eval_reve_cv(
        f"{name}_ft_mm",
        dev_df,
        h16_full,
        body_gpu,
        adapted_top6_by_fold,
        cls_query_cpu,
        n_patches_full,
        device,
        trainable_layers=True,
        multimodal=True,
        periph_init_by_fold=adapted_periph_by_fold if cross_modal else None,
        epochs=12,
        lr_top=4e-5,
        lr_head=6e-4,
        ref_pp=ref_pp,
        seed=1,
    )
    del adapted_top4_by_fold, adapted_top6_by_fold, adapted_periph_by_fold, frozen_feats_by_fold
    return {
        "ssl_seconds": ssl_s,
        "ssl_fold_stats": ssl_stats,
        "frozen_linear_probe": frozen_probe,
        "finetuned_multimodal": ft_mm,
    }


# ---------------------------------------------------------------------------
# Second Foundation Model: EEGPT (25.3M) Frozen, Fine-Tuned EEG, & Fine-Tuned MM
# ---------------------------------------------------------------------------


class EegptAffectModel(nn.Module):
    """Pretrained EEGPT (54 ch, 256 Hz, two 4-s windows [0,4) & [5,9)) — frozen or fine-tuned, EEG or MM."""

    def __init__(
        self,
        base_eegpt: nn.Module,
        *,
        unfreeze_top_frac: float = 0.0,
        multimodal: bool = False,
        d_mod: int = 128,
    ) -> None:
        super().__init__()
        self.eegpt = copy.deepcopy(base_eegpt)
        self.multimodal = bool(multimodal)
        # Freeze everything first
        for p in self.eegpt.parameters():
            p.requires_grad = False
        # Dynamically unfreeze top fraction of transformer blocks if requested
        if unfreeze_top_frac > 0.0:
            block_lists = [
                m for m in self.eegpt.modules()
                if isinstance(m, nn.ModuleList) and len(m) >= 4
            ]
            if block_lists:
                # Pick the largest Transformer block list (EEGPT's main encoder blocks)
                main_blocks = max(block_lists, key=len)
                n_unfreeze = max(2, int(round(len(main_blocks) * unfreeze_top_frac)))
                for blk in list(main_blocks)[-n_unfreeze:]:
                    for p in blk.parameters():
                        p.requires_grad = True
                # Also unfreeze final norm parameters
                for n_, p in self.eegpt.named_parameters():
                    if "norm" in n_.lower() and "chan" not in n_.lower():
                        p.requires_grad = True
            else:
                for p in self.eegpt.parameters():
                    p.requires_grad = True

        eeg_dim = 512 * 3  # [early, late, late - early]
        if self.multimodal:
            self.periph = PeripheralModalityBank(d_mod=d_mod)
            self.fusion = CrossModalAttentionFusionHead(eeg_dim=eeg_dim, d_mod=d_mod)
        else:
            self.periph = None
            self.fusion = None
            self.head = nn.Sequential(
                nn.LayerNorm(eeg_dim),
                nn.Dropout(0.35),
                nn.Linear(eeg_dim, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, 3),
            )

    def _encode_4s(self, x_4s: torch.Tensor) -> torch.Tensor:
        out = self.eegpt(x_4s, return_features=True)
        return out["tokens"].float().mean(dim=(1, 2))  # (B, 512)

    def forward(
        self,
        x_early4: torch.Tensor,
        x_late4: torch.Tensor,
        body: tuple[torch.Tensor, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        if any(p.requires_grad for p in self.eegpt.parameters()):
            ze = self._encode_4s(x_early4)
            zl = self._encode_4s(x_late4)
        else:
            with torch.no_grad():
                ze = self._encode_4s(x_early4)
                zl = self._encode_4s(x_late4)
        z_eeg = torch.cat([ze, zl, zl - ze], dim=-1)
        if self.multimodal:
            assert body is not None and self.periph is not None and self.fusion is not None
            _, z_b3 = self.periph.encode_sequence(*body)
            return self.fusion(z_eeg, z_b3)
        out = self.head(z_eeg)
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}


def run_eegpt_suite(
    dev_df: pd.DataFrame,
    eeg_128: np.ndarray,
    eeg_scale: np.ndarray,
    body_gpu: dict[str, torch.Tensor],
    device: torch.device,
    ref_pp: dict[str, float],
    t_all: float,
) -> dict[str, Any]:
    from braindecode.models import EEGPT

    keep_idx = [CANONICAL_62.index(c) for c in EEGPT_54_CHANS]
    chs_info = make_chs_info([c.upper() for c in EEGPT_54_CHANS])
    base_eegpt = EEGPT.from_pretrained(
        "braindecode/eegpt-pretrained",
        n_chans=len(keep_idx),
        chs_info=chs_info,
        n_times=1024,
        sfreq=256,
        chan_proj_type="none",
        n_outputs=1,
        strict=False,
    ).eval()

    # Pre-upsample [0, 4) s and [5, 9) s 54-ch EEG to 256 Hz in mV on GPU (float16 ~2.8 GB)
    n = len(dev_df)
    x_e4 = torch.empty((n, 54, 1024), dtype=torch.float16, device=device)
    x_l4 = torch.empty((n, 54, 1024), dtype=torch.float16, device=device)
    for s in range(0, n, 128):
        e = min(n, s + 128)
        sc = torch.from_numpy(eeg_scale[s:e, keep_idx]).to(device, dtype=torch.float32)[:, :, None, None]
        raw_e = torch.from_numpy(eeg_128[s:e, keep_idx, 3:7, :]).to(device, dtype=torch.float32) * sc * 1e-3
        raw_l = torch.from_numpy(eeg_128[s:e, keep_idx, 8:12, :]).to(device, dtype=torch.float32) * sc * 1e-3
        x_e4[s:e] = TAF.resample(raw_e.reshape(e - s, 54, -1), 128, 256)[..., :1024].to(torch.float16)
        x_l4[s:e] = TAF.resample(raw_l.reshape(e - s, 54, -1), 128, 256)[..., :1024].to(torch.float16)

    # Also precompute frozen EEGPT features once for fast frozen-head reference
    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    out: dict[str, Any] = {}

    variants = [
        ("eegpt_frozen_head", 0.0, False, 12, 8e-4),
        ("eegpt_ft_top50_eeg", 0.50, False, 8, 5e-5),
        ("eegpt_ft_top50_mm_encoders", 0.50, True, 8, 5e-5),
    ]

    for vname, unfreeze_frac, multimodal, epochs, lr_bb in variants:
        if time.monotonic() - t_all > MAX_WALL_S:
            out[vname] = {"status": "skipped_wall_guard"}
            print(f"Skipping {vname} due to wall-clock safety guard", flush=True)
            continue
        t0 = time.perf_counter()
        oof_s = np.zeros(n, dtype=np.float32)
        oof_va = np.zeros(n, dtype=np.float32)
        oof_v = np.zeros(n, dtype=np.float32)
        oof_a = np.zeros(n, dtype=np.float32)
        n_trainable = 0

        for p in range(3):
            for t in range(3):
                fseed = 900 + p * 3 + t
                _set_seed(fseed)
                ev_idx = np.where((pf == p) & (tf == t))[0]
                tr_idx = np.where((pf != p) & (tf != t))[0]
                tr_sub, val_sub = _internal_person_theme_val_split(dev_df, tr_idx, fseed)
                ys_tr, yv_tr, ya_tr, vr_tr, ar_tr, pc_tr = _make_targets(dev_df, tr_sub)
                ys_va, yv_va, ya_va, _, _, _ = _make_targets(dev_df, val_sub)

                net = EegptAffectModel(
                    base_eegpt, unfreeze_top_frac=unfreeze_frac, multimodal=multimodal
                ).to(device)
                n_trainable = count_parameters(net, trainable_only=True)
                bb_params = [q for q in net.eegpt.parameters() if q.requires_grad]
                bb_ids = {id(q) for q in bb_params}
                hd_params = [q for q in net.parameters() if q.requires_grad and id(q) not in bb_ids]
                pg = []
                if bb_params:
                    pg.append({"params": bb_params, "lr": lr_bb, "weight_decay": 3e-2})
                pg.append({"params": hd_params, "lr": 8e-4, "weight_decay": 3e-2})
                opt = torch.optim.AdamW(pg)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                pos_rate = float(np.clip(ys_tr.mean(), 0.05, 0.95))
                pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device)

                rng = np.random.default_rng(fseed + 31)
                best_val = float("inf")
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

                def _body_b(it: torch.Tensor, use_mm: bool = multimodal) -> tuple[torch.Tensor, ...] | None:
                    if not use_mm:
                        return None
                    return (
                        body_gpu["ecg"].index_select(0, it).float(),
                        body_gpu["eda"].index_select(0, it).float(),
                        body_gpu["resp"].index_select(0, it).float(),
                        body_gpu["valid_body"].index_select(0, it),
                    )

                for _ in range(epochs):
                    net.train()
                    batches = sample_person_grouped_batches(
                        tr_sub, pc_tr, rng, people_per_batch=16, trials_per_person=4
                    )
                    for bi in batches:
                        it = torch.as_tensor(tr_sub[bi], dtype=torch.long, device=device)
                        ts = torch.from_numpy(ys_tr[bi]).to(device)
                        tv = torch.from_numpy(yv_tr[bi]).to(device)
                        ta = torch.from_numpy(ya_tr[bi]).to(device)
                        pids_t = torch.from_numpy(pc_tr[bi]).to(device)
                        vr_t = torch.from_numpy(vr_tr[bi]).to(device)
                        ar_t = torch.from_numpy(ar_tr[bi]).to(device)
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            ov = net(x_e4.index_select(0, it).float(), x_l4.index_select(0, it).float(), _body_b(it))
                            ps, pv, pa = ov["stress"].float(), ov["valence"].float(), ov["arousal"].float()
                            loss = (
                                F.binary_cross_entropy_with_logits(ps, ts, pos_weight=pos_w)
                                + 0.5 * F.smooth_l1_loss(pv, tv)
                                + 0.5 * F.smooth_l1_loss(pa, ta)
                                + 0.5 * intra_subject_ranking_loss(ps, ts, pids_t, min_gap=0.5)
                                + 0.25 * intra_subject_ranking_loss(pv, vr_t, pids_t, min_gap=1.5)
                                + 0.25 * intra_subject_ranking_loss(pa, ar_t, pids_t, min_gap=1.5)
                            )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            [q for q in net.parameters() if q.requires_grad], 1.5
                        )
                        opt.step()
                    sched.step()

                    net.eval()
                    vls = []
                    with torch.inference_mode():
                        for s in range(0, len(val_sub), 64):
                            sl = slice(s, min(len(val_sub), s + 64))
                            it = torch.as_tensor(val_sub[sl], dtype=torch.long, device=device)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                ov = net(x_e4.index_select(0, it).float(), x_l4.index_select(0, it).float(), _body_b(it))
                                vl = (
                                    F.binary_cross_entropy_with_logits(
                                        ov["stress"].float(), torch.from_numpy(ys_va[sl]).to(device), pos_weight=pos_w
                                    )
                                    + 0.5 * F.smooth_l1_loss(ov["valence"].float(), torch.from_numpy(yv_va[sl]).to(device))
                                    + 0.5 * F.smooth_l1_loss(ov["arousal"].float(), torch.from_numpy(ya_va[sl]).to(device))
                                )
                            vls.append(float(vl.item()))
                    vm = float(np.mean(vls)) if vls else float("inf")
                    if vm < best_val:
                        best_val = vm
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

                net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                net.eval()
                vv, va = [], []
                with torch.inference_mode():
                    for s in range(0, len(val_sub), 64):
                        it = torch.as_tensor(val_sub[s : s + 64], dtype=torch.long, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            ov = net(x_e4.index_select(0, it).float(), x_l4.index_select(0, it).float(), _body_b(it))
                        vv.append(ov["valence"].float().cpu().numpy())
                        va.append(ov["arousal"].float().cpu().numpy())
                sd_v = max(float(np.std(np.concatenate(vv))) if vv else 1.0, 1e-6)
                sd_a = max(float(np.std(np.concatenate(va))) if va else 1.0, 1e-6)

                with torch.inference_mode():
                    for s in range(0, len(ev_idx), 64):
                        chunk = ev_idx[s : s + 64]
                        it = torch.as_tensor(chunk, dtype=torch.long, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            oe = net(x_e4.index_select(0, it).float(), x_l4.index_select(0, it).float(), _body_b(it))
                        ps_c = oe["stress"].float().cpu().numpy()
                        pv_c = oe["valence"].float().cpu().numpy()
                        pa_c = oe["arousal"].float().cpu().numpy()
                        oof_s[chunk] = ps_c
                        oof_v[chunk] = pv_c
                        oof_a[chunk] = pa_c
                        oof_va[chunk] = (pa_c / sd_a - pv_c / sd_v).astype(np.float32)

                del net, opt, sched, best_state
                torch.cuda.empty_cache()

        elapsed = round(time.perf_counter() - t0, 2)
        summary, _ = _summarize_oof(dev_df, oof_s, oof_va, oof_v, oof_a, ref_pp=ref_pp)
        summary.update(
            {
                "n_trainable_params": n_trainable,
                "unfreeze_top_frac": unfreeze_frac,
                "multimodal": multimodal,
                "gpu_seconds": elapsed,
            }
        )
        out[vname] = summary
        print(
            f"  DONE {vname}: va_auc={summary['stress_va']['stress']['auc']} "
            f"dir_auc={summary['stress_direct']['stress']['auc']} "
            f"f1={summary['stress_va']['macro_f1_calibrated']} ({elapsed}s)",
            flush=True,
        )

    del x_e4, x_l4, base_eegpt
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Main HABS entry point
# ---------------------------------------------------------------------------


def process(data_dir: Path, out_dir: Path) -> None:
    """Run GPU Job A end-to-end on HABS H100 and write aggregate JSON to public/."""
    from transformers import AutoModel

    t_all = time.monotonic()
    device = torch.device("cuda")
    pub = out_dir / "public"
    pub.mkdir(parents=True, exist_ok=True)

    grid = pd.read_parquet(Path(__file__).parent / "grid.parquet")
    dev_df = grid.loc[grid["split"] == "dev"].reset_index(drop=True)
    n_dev = len(dev_df)
    print(f"GPU Job A starting on {torch.cuda.get_device_name(0)}: {n_dev} dev trials", flush=True)

    t0 = time.monotonic()
    data = load_dataset_multimodal(dev_df, data_dir, eeg_norm="pre_rms", workers=20)
    rest = load_dev_resting_windows(
        data_dir, set(dev_df["participant_id"].astype(str).unique()), eeg_norm="pre_rms", workers=20
    )
    load_s = round(time.monotonic() - t0, 1)
    print(f"Loaded dev multimodal + {len(rest['pid'])} resting windows in {load_s}s", flush=True)

    # Strictly [-3, 10) s body tensors (bins 0..13, zero [10, 12) post-clip!)
    body_gpu = {
        "ecg": torch.from_numpy(data["ecg"][:, :, :13, :]).to(device),
        "eda": torch.from_numpy(data["eda"][:, :, :13, :]).to(device),
        "resp": torch.from_numpy(data["resp"][:, :, :13, :]).to(device),
        "valid_body": torch.from_numpy(data["valid"][:, 1:4, :13]).to(device),
    }
    rest_body_gpu = {
        "ecg": torch.from_numpy(rest["ecg"][:, :, :13, :]).to(device),
        "eda": torch.from_numpy(rest["eda"][:, :, :13, :]).to(device),
        "resp": torch.from_numpy(rest["resp"][:, :, :13, :]).to(device),
        "valid_body": torch.from_numpy(rest["valid"][:, 1:4, :13]).to(device),
    }

    report: dict[str, Any] = {
        "study": "12_gpu_multimodal_ft_and_dapt",
        "gpu_name": torch.cuda.get_device_name(0),
        "n_dev_trials": int(n_dev),
        "n_dev_people": int(dev_df["participant_id"].nunique()),
        "n_dev_themes": int(dev_df["theme"].nunique()),
        "n_dev_resting_windows": int(len(rest["pid"])),
        "window_policy": "strictly_intra_clip_0_10s_and_pre_ref_m3_0s_zero_post_clip",
        "load_seconds": load_s,
        "models": {},
    }

    def _ckpt() -> None:
        report["total_elapsed_seconds"] = round(time.monotonic() - t_all, 1)
        (pub / "gpu_multimodal_ft.json").write_text(json.dumps(report, indent=2))

    # Load pretrained REVE-base (pinned revisions) & precompute layer-16 / layer-18 / layer-22 caches
    pos_model = AutoModel.from_pretrained(
        "brain-bzh/reve-positions", revision=REVE_POS_REV, trust_remote_code=True
    ).eval().to(device)
    reve = AutoModel.from_pretrained(
        "brain-bzh/reve-base", revision=REVE_BASE_REV, trust_remote_code=True
    ).eval().to(device)
    base_pos = pos_model(list(CANONICAL_62)).to(device)
    top6_cpu = copy.deepcopy(reve.transformer.layers[16:]).cpu()
    top4_cpu = copy.deepcopy(reve.transformer.layers[18:]).cpu()
    cls_query_cpu = reve.cls_query_token.detach().cpu().clone()

    t_pre = time.monotonic()
    # [0, 10) s full clip -> bins 3:13
    h16_full, n_patches_full = precompute_reve_layer(
        reve, base_pos, data["eeg"][:, :, 3:13, :], data["eeg_scale"], device, layer_idx=16
    )
    h18_full = forward_layers_batched(nn.ModuleList(list(top6_cpu)[:2]), h16_full, device)
    h22_full = forward_layers_batched(top4_cpu, h18_full, device)

    # Leak-free separately encoded early [0, 5) s & late [5, 10) s + resting-state pairs for DAPT-JEPA!
    h16_early, _ = precompute_reve_layer(
        reve, base_pos, data["eeg"][:, :, 3:8, :], data["eeg_scale"], device, layer_idx=16
    )
    h16_late, _ = precompute_reve_layer(
        reve, base_pos, data["eeg"][:, :, 8:13, :], data["eeg_scale"], device, layer_idx=16
    )
    rest_h16_a, _ = precompute_reve_layer(
        reve, base_pos, rest["eeg"][:, :, 3:8, :], None, device, layer_idx=16
    )
    rest_h16_b, _ = precompute_reve_layer(
        reve, base_pos, rest["eeg"][:, :, 8:13, :], None, device, layer_idx=16
    )
    del reve, pos_model
    gc.collect()
    torch.cuda.empty_cache()
    report["reve_precompute_seconds"] = round(time.monotonic() - t_pre, 1)
    print(f"Precomputed REVE caches in {report['reve_precompute_seconds']}s", flush=True)
    _ckpt()

    folds_none = {(p, t): None for p in range(3) for t in range(3)}
    folds_top4 = {(p, t): top4_cpu for p in range(3) for t in range(3)}

    # 1. Reference: Frozen REVE EEG-only [0, 10) s attention-pool head
    print("=== 1/7: reve_frozen_eeg_head ===", flush=True)
    m1, ref_pp = train_eval_reve_cv(
        "reve_frozen_eeg_head",
        dev_df,
        h22_full,
        body_gpu,
        folds_none,
        cls_query_cpu,
        n_patches_full,
        device,
        trainable_layers=False,
        multimodal=False,
        epochs=14,
    )
    report["models"]["reve_frozen_eeg_head"] = m1
    _ckpt()

    # 2. Frozen REVE + dedicated ECG/EDA/Resp raw-signal encoders + Cross-Modal Attention Fusion
    print("=== 2/7: reve_frozen_mm_encoders ===", flush=True)
    m2, _ = train_eval_reve_cv(
        "reve_frozen_mm_encoders",
        dev_df,
        h22_full,
        body_gpu,
        folds_none,
        cls_query_cpu,
        n_patches_full,
        device,
        trainable_layers=False,
        multimodal=True,
        epochs=16,
        ref_pp=ref_pp,
    )
    report["models"]["reve_frozen_mm_encoders"] = m2
    _ckpt()

    # 3. Full-weight (non-LoRA!) Fine-Tuning of REVE top 4 blocks (EEG-only)
    print("=== 3/7: reve_ft_top4_eeg ===", flush=True)
    m3, _ = train_eval_reve_cv(
        "reve_ft_top4_eeg",
        dev_df,
        h18_full,
        body_gpu,
        folds_top4,
        cls_query_cpu,
        n_patches_full,
        device,
        trainable_layers=True,
        multimodal=False,
        epochs=12,
        lr_top=5e-5,
        lr_head=6e-4,
        ref_pp=ref_pp,
    )
    report["models"]["reve_ft_top4_eeg"] = m3
    _ckpt()

    # 4. Joint End-to-End Full-Weight Fine-Tuning of REVE top 4 blocks + dedicated ECG/EDA/Resp encoders
    print("=== 4/7: reve_ft_top4_mm_encoders ===", flush=True)
    m4, _ = train_eval_reve_cv(
        "reve_ft_top4_mm_encoders",
        dev_df,
        h18_full,
        body_gpu,
        folds_top4,
        cls_query_cpu,
        n_patches_full,
        device,
        trainable_layers=True,
        multimodal=True,
        epochs=12,
        lr_top=5e-5,
        lr_head=6e-4,
        ref_pp=ref_pp,
    )
    report["models"]["reve_ft_top4_mm_encoders"] = m4
    _ckpt()

    # Free h18/h22 before continued JEPA pretraining
    del h18_full, h22_full
    torch.cuda.empty_cache()

    # 5. Continued SSL Pretraining from REVE-base weights (EEG-only DAPT-JEPA)
    print("=== 5/7: reve_dapt_jepa_eeg ===", flush=True)
    report["models"]["reve_dapt_jepa_eeg"] = run_reve_continued_jepa(
        "reve_dapt_jepa_eeg",
        dev_df,
        h16_early,
        h16_late,
        h16_full,
        rest_h16_a,
        rest_h16_b,
        rest["pid"].astype(str),
        body_gpu,
        rest_body_gpu,
        top6_cpu,
        cls_query_cpu,
        n_patches_full,
        device,
        cross_modal=False,
        ref_pp=ref_pp,
        ssl_epochs=18,
    )
    _ckpt()

    # 6. Foundation-Initialized Cross-Modal Multimodal JEPA Pretraining (REVE + ECG/EDA/Resp)
    print("=== 6/7: reve_crossmodal_jepa ===", flush=True)
    report["models"]["reve_crossmodal_jepa"] = run_reve_continued_jepa(
        "reve_crossmodal_jepa",
        dev_df,
        h16_early,
        h16_late,
        h16_full,
        rest_h16_a,
        rest_h16_b,
        rest["pid"].astype(str),
        body_gpu,
        rest_body_gpu,
        top6_cpu,
        cls_query_cpu,
        n_patches_full,
        device,
        cross_modal=True,
        ref_pp=ref_pp,
        ssl_epochs=18,
    )
    _ckpt()

    # Free REVE caches before EEGPT
    del h16_early, h16_late, h16_full, rest_h16_a, rest_h16_b, rest_body_gpu
    gc.collect()
    torch.cuda.empty_cache()

    # 7. Second foundation model: EEGPT (frozen, full-weight top-50% FT EEG, & FT MM)
    print("=== 7/7: eegpt_suite ===", flush=True)
    report["models"]["eegpt_suite"] = run_eegpt_suite(
        dev_df,
        data["eeg"],
        data["eeg_scale"],
        body_gpu,
        device,
        ref_pp,
        t_all,
    )
    _ckpt()
    print(f"GPU Job A COMPLETE in {report['total_elapsed_seconds']}s!", flush=True)
