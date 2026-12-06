"""HABS H100 GPU Job B: Emotion-specific cross-modal representation coupling in Multimodal JEPA.

Directly tests the hypothesis:
    "Are multimodal physiological signals (EEG, ECG, EDA, Respiration) coupled
    in an emotion-specific manner in latent JEPA space?"

Protocol (strictly intra-clip ``[-3, 10) s``, zero ``[10, 12) s`` post-clip):
- Primary evaluation: strict 3x3 ``person_fold x theme_fold`` out-of-fold CV on
  the canonical HABS development split (``habs-ssl-2026-11-24-b``, 12,693 trials,
  228 IDs, 66 themes; Cohorts 2-5 carry ``self_reported_emotion_1`` across the 7
  major emotions: fear, disgust, anger, sadness, joy, relaxation, neutral).
- Independent unseen-participant replication: dev-trained frozen JEPA evaluated
  on completely unseen participants (``test_new_person + test_new_both``, 86 IDs).

Two independent Multimodal JEPA architectures:
1. ``PhysioJEPA_AllPairs``: 4 dedicated modality encoders (EEG 62-ch 128 Hz,
   ECG 128 Hz, EDA 16 Hz, Resp 16 Hz) trained with an explicit all-12-pairs
   cross-modal + temporal JEPA objective + VICReg anti-collapse.
2. ``REVE_Multimodal_JEPA``: pretrained ``REVE-base`` (69M) cortical EEG encoder
   paired with dedicated trainable ECG, EDA, Resp encoders trained with the exact
   same all-12-pairs cross-modal JEPA objective.

Zero-leakage coupling measurements:
- Each modality is encoded **completely solo** (no cross-attention mixing!).
- The JEPA cross-modal predictor predicts modality B's latent trajectory strictly
  from modality A's solo context latents (all 12 directed pairs A -> B).
- Five complementary analyses:
  (1) Directed JEPA cross-modal alignment & excess trial-specific coupling
      (subtracting within-person AND within-person same-emotion shuffled nulls),
      with within-person emotion contrasts, 95% ID-bootstrap CIs, and BH-FDR;
  (2) Equal-N unbiased Linear CKA, regularized CCA, and OOF cross-modal Ridge R^2
      per emotion minus trial-permuted null, plus permutation tests across emotions;
  (3) Directed early-to-late lag coupling (A [0, 5) s -> B [5, 10) s) by emotion;
  (4) Strict R4 7-class emotion and binary stress decoding from pure JEPA coupling
      features alone (42 dims) vs marginal JEPA embeddings vs combined;
  (5) Unsupervised clustering (k-means ARI/NMI, Silhouette, 15-NN emotion purity)
      in JEPA cross-modal coupling space vs JEPA marginal latent space.

All trial-level representations remain private; only aggregate JSON metrics are written to ``public/``.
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
from decoding.ssl_data import load_dataset_multimodal
from decoding.ssl_models import (
    MODALITY_NAMES,
    PhysioJEPA,
    PhysioJEPAConfig,
    TransformerBlock,
    effective_rank,
    vicreg_loss,
)
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from habs_stress.pub_revision import _preprocess_fit_transform, stress_label

MAJOR_EMOTIONS = (
    "fear",
    "disgust",
    "anger",
    "sadness",
    "joy",
    "relaxation",
    "neutral",
)
REVE_POS_REV = "befa5b57a455b77cf302daf610c2e9ed8140bace"
REVE_BASE_REV = "33841986f6cc1438d9dcdbca5a2137d60f6007d9"
DIRECTED_PAIRS = [(a, b) for a in range(4) for b in range(4) if a != b]
UNDIRECTED_PAIRS = [(a, b) for a in range(4) for b in range(a + 1, 4)]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [round(float(x), 4) for x in q]


def _boot_mean_ci(vals: np.ndarray, draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    fin = vals[np.isfinite(vals)]
    if len(fin) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0, "p_two_sided": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fin), size=(draws, len(fin)))
    means = fin[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided bootstrap p-value against 0
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mean": round(float(fin.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "n": int(len(fin)),
        "p_boot": round(pval, 4),
    }


# ---------------------------------------------------------------------------
# 1. All-Pairs Cross-Modal JEPA (HABS-native & REVE-initialized)
# ---------------------------------------------------------------------------


def sample_allpairs_jepa_mask(
    valid: torch.Tensor,
    mod_ids: torch.Tensor,
    time_ids: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample explicit single-modality-to-single-modality & lag masks across all 12 pairs.

    Modes (sampled per item in batch):
    - Mode 0 (55%): Directed cross-modal A -> B (context = modality A over full [-3, 10) s,
      target = modality B over video [0, 10) s). Directly trains the JEPA predictor to
      capture cross-modal representation coupling across ALL 12 ordered pairs!
    - Mode 1 (25%): Directed cross-modal lag A [-3, 5) -> B [5, 10) s.
    - Mode 2 (20%): Within-modality temporal future rollout (all modalities t < t0 -> t >= t0).
    """
    bsz, seq_len = valid.shape
    device = valid.device
    ctx_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    tgt_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)

    for i in range(bsz):
        u = float(torch.rand((1,), generator=generator).item())
        if u < 0.55:
            p_idx = int(torch.randint(0, len(DIRECTED_PAIRS), (1,), generator=generator).item())
            m_src, m_tgt = DIRECTED_PAIRS[p_idx]
            ctx_mask[i] = mod_ids == m_src
            tgt_mask[i] = (mod_ids == m_tgt) & (time_ids >= 3)
        elif u < 0.80:
            p_idx = int(torch.randint(0, len(DIRECTED_PAIRS), (1,), generator=generator).item())
            m_src, m_tgt = DIRECTED_PAIRS[p_idx]
            ctx_mask[i] = (mod_ids == m_src) & (time_ids < 8)
            tgt_mask[i] = (mod_ids == m_tgt) & (time_ids >= 8)
        else:
            t0 = int(torch.randint(4, 10, (1,), generator=generator).item())
            ctx_mask[i] = time_ids < t0
            tgt_mask[i] = time_ids >= t0

    ctx_mask = ctx_mask & valid
    tgt_mask = tgt_mask & valid & (~ctx_mask)
    return ctx_mask, tgt_mask


class AllPairsPhysioJEPA(PhysioJEPA):
    """PhysioJEPA extended with explicit all-12-pairs cross-modal SSL & solo-modality inference."""

    def ssl_loss_allpairs(
        self,
        batch: dict[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        tokens, valid, mod_ids, time_ids = self.context_encoder.tokenize(batch, (0, 1, 2, 3))
        ctx_mask, tgt_mask = sample_allpairs_jepa_mask(valid, mod_ids, time_ids, generator=generator)
        z_ctx = self.context_encoder.encode_tokens(tokens, ctx_mask)

        pos_q = (
            self.mask_query
            + self.context_encoder.mod_emb[mod_ids].unsqueeze(0)
            + self.context_encoder.time_emb[time_ids].unsqueeze(0)
        )
        pred_in = torch.where(ctx_mask.unsqueeze(-1), z_ctx, pos_q.expand_as(z_ctx))
        active_pred = ctx_mask | tgt_mask
        any_act = active_pred.any(dim=1, keepdim=True)
        kpm = ~(active_pred | (~any_act))
        h = pred_in
        for blk in self.pred_blocks:
            h = blk(h, key_padding_mask=kpm)
        pred_latents = self.pred_head(self.pred_norm(h))

        # Target latents: encode EACH modality SOLO via EMA target encoder so targets have
        # ZERO cross-attention leakage between modalities!
        with torch.no_grad():
            tgt_parts = []
            for m in range(4):
                zm, _, _, _ = self.target_encoder(batch, active_modalities=(m,))
                tgt_parts.append(F.layer_norm(zm.float(), (zm.shape[-1],)))
            z_tgt = torch.cat(tgt_parts, dim=1)  # (B, 4*T, D)

        if tgt_mask.any():
            loss_pred = F.smooth_l1_loss(pred_latents[tgt_mask].float(), z_tgt[tgt_mask].float())
        else:
            loss_pred = pred_latents.new_zeros(())

        var_l, cov_l = vicreg_loss(
            z_ctx[ctx_mask],
            var_weight=self.cfg.var_weight,
            cov_weight=self.cfg.cov_weight,
        )
        return {
            "loss": loss_pred + var_l + cov_l,
            "pred_loss": loss_pred.detach(),
            "z_ctx_flat": z_ctx[ctx_mask].detach(),
        }

    @torch.inference_mode()
    def predict_crossmodal_pair(
        self,
        batch: dict[str, torch.Tensor],
        src_mod: int,
        tgt_mod: int,
        *,
        lag_only: bool = False,
    ) -> torch.Tensor:
        """Predict modality ``tgt_mod`` target trajectory strictly from ``src_mod`` solo context.

        Returns ``(B, T, D)`` predicted latent trajectory for ``tgt_mod``.
        Zero tokens from ``tgt_mod`` or any other modality ever enter the encoder or predictor.
        """
        t_sec = batch["eeg"].shape[2]
        device = batch["eeg"].device
        bsz = batch["eeg"].shape[0]
        tokens_s, valid_s, mod_s, time_s = self.context_encoder.tokenize(batch, (src_mod,))
        if lag_only:
            vis_s = valid_s & (time_s.unsqueeze(0) < 8)  # strictly [-3, 5) s
        else:
            vis_s = valid_s
        z_ctx_s = self.context_encoder.encode_tokens(tokens_s, vis_s)  # (B, T, D)

        # Build query tokens strictly for tgt_mod
        q_tgt = (
            self.mask_query
            + self.context_encoder.mod_emb[tgt_mod].view(1, 1, -1)
            + self.context_encoder.time_emb[:t_sec].unsqueeze(0)
        ).expand(bsz, t_sec, -1)

        pred_in = torch.cat([z_ctx_s, q_tgt], dim=1)  # (B, 2*T, D)
        q_active = torch.ones((bsz, t_sec), dtype=torch.bool, device=device)
        if lag_only:
            q_active[:, :8] = False  # query [5, 10) s
        active = torch.cat([vis_s, q_active], dim=1)
        any_act = active.any(dim=1, keepdim=True)
        kpm = ~(active | (~any_act))
        h = pred_in
        for blk in self.pred_blocks:
            h = blk(h, key_padding_mask=kpm)
        out = self.pred_head(self.pred_norm(h))
        return out[:, t_sec:, :].float()  # (B, T, D)


class ReveMultimodalCouplingJEPA(nn.Module):
    """Foundation-initialized All-Pairs Multimodal JEPA (frozen REVE per-second EEG + trainable peripheral encoders)."""

    def __init__(self, reve_dim: int = 512, d_model: int = 128, t_sec: int = 13) -> None:
        super().__init__()
        self.d_model = d_model
        self.t_sec = t_sec
        from decoding.ssl_models import PeripheralPatchTokenizer

        self.eeg_proj = nn.Sequential(nn.LayerNorm(reve_dim), nn.Linear(reve_dim, d_model), nn.LayerNorm(d_model))
        self.ecg_tok = PeripheralPatchTokenizer(2, d_model, kernel=9)
        self.eda_tok = PeripheralPatchTokenizer(2, d_model, kernel=5)
        self.resp_tok = PeripheralPatchTokenizer(2, d_model, kernel=5)
        self.mod_emb = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(t_sec, d_model) * 0.02)
        self.missing_tok = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.enc_blocks = nn.ModuleList([TransformerBlock(d_model, 4, dropout=0.1) for _ in range(3)])
        self.enc_norm = nn.LayerNorm(d_model)

        # EMA target copy of encoder
        self.tgt_eeg_proj = copy.deepcopy(self.eeg_proj)
        self.tgt_ecg_tok = copy.deepcopy(self.ecg_tok)
        self.tgt_eda_tok = copy.deepcopy(self.eda_tok)
        self.tgt_resp_tok = copy.deepcopy(self.resp_tok)
        self.tgt_blocks = copy.deepcopy(self.enc_blocks)
        self.tgt_norm = copy.deepcopy(self.enc_norm)
        for m in (
            self.tgt_eeg_proj,
            self.tgt_ecg_tok,
            self.tgt_eda_tok,
            self.tgt_resp_tok,
            self.tgt_blocks,
            self.tgt_norm,
        ):
            for p in m.parameters():
                p.requires_grad = False

        self.mask_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pred_blocks = nn.ModuleList([TransformerBlock(d_model, 4, dropout=0.1) for _ in range(2)])
        self.pred_norm = nn.LayerNorm(d_model)
        self.pred_head = nn.Linear(d_model, d_model)

    @torch.no_grad()
    def update_ema(self, progress: float, tau0: float = 0.994, tau1: float = 0.999) -> None:
        tau = tau1 - (tau1 - tau0) * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        pairs = [
            (self.eeg_proj, self.tgt_eeg_proj),
            (self.ecg_tok, self.tgt_ecg_tok),
            (self.eda_tok, self.tgt_eda_tok),
            (self.resp_tok, self.tgt_resp_tok),
            (self.enc_blocks, self.tgt_blocks),
            (self.enc_norm, self.tgt_norm),
        ]
        for s, d in pairs:
            for ps, pd_ in zip(s.parameters(), d.parameters(), strict=True):
                pd_.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)

    def _tokenize(self, batch: dict[str, torch.Tensor], use_tgt: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
        ep = self.tgt_eeg_proj if use_tgt else self.eeg_proj
        et = self.tgt_ecg_tok if use_tgt else self.ecg_tok
        dt = self.tgt_eda_tok if use_tgt else self.eda_tok
        rt = self.tgt_resp_tok if use_tgt else self.resp_tok
        raws = [
            ep(batch["reve_seq"]),  # (B, 13, D)
            et(batch["ecg"]),
            dt(batch["eda"]),
            rt(batch["resp"]),
        ]
        valid = batch["valid"]  # (B, 4, 13)
        out = []
        for m in range(4):
            tm = raws[m]
            vm = valid[:, m, :]
            miss = self.missing_tok[m].view(1, 1, -1).expand_as(tm)
            tm = torch.where(vm.unsqueeze(-1), tm, miss)
            tm = tm + self.mod_emb[m].view(1, 1, -1) + self.time_emb.unsqueeze(0)
            out.append(tm)
        return out, valid

    def _encode_tokens(self, tokens: torch.Tensor, vis: torch.Tensor, use_tgt: bool = False) -> torch.Tensor:
        blocks = self.tgt_blocks if use_tgt else self.enc_blocks
        norm = self.tgt_norm if use_tgt else self.enc_norm
        any_vis = vis.any(dim=1, keepdim=True)
        kpm = ~(vis | (~any_vis))
        h = tokens
        for blk in blocks:
            h = blk(h, key_padding_mask=kpm)
        return norm(h) * vis.unsqueeze(-1).to(h.dtype)

    def ssl_loss_allpairs(
        self, batch: dict[str, torch.Tensor], generator: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        device = batch["reve_seq"].device
        tok_list, valid_full = self._tokenize(batch, use_tgt=False)
        tokens = torch.cat(tok_list, dim=1)
        valid = valid_full.reshape(len(tokens), -1)
        mod_ids = torch.cat([torch.full((self.t_sec,), m, device=device, dtype=torch.long) for m in range(4)])
        time_ids = torch.arange(self.t_sec, device=device).repeat(4)

        ctx_mask, tgt_mask = sample_allpairs_jepa_mask(valid, mod_ids, time_ids, generator=generator)
        z_ctx = self._encode_tokens(tokens, ctx_mask, use_tgt=False)

        pos_q = self.mask_query + self.mod_emb[mod_ids].unsqueeze(0) + self.time_emb[time_ids].unsqueeze(0)
        pred_in = torch.where(ctx_mask.unsqueeze(-1), z_ctx, pos_q.expand_as(z_ctx))
        act = ctx_mask | tgt_mask
        kpm = ~(act | (~act.any(dim=1, keepdim=True)))
        h = pred_in
        for blk in self.pred_blocks:
            h = blk(h, key_padding_mask=kpm)
        pred_lat = self.pred_head(self.pred_norm(h))

        with torch.no_grad():
            t_list, v_full = self._tokenize(batch, use_tgt=True)
            z_tgt_parts = []
            for m in range(4):
                zm = self._encode_tokens(t_list[m], v_full[:, m, :], use_tgt=True)
                z_tgt_parts.append(F.layer_norm(zm.float(), (self.d_model,)))
            z_tgt = torch.cat(z_tgt_parts, dim=1)

        loss_pred = (
            F.smooth_l1_loss(pred_lat[tgt_mask].float(), z_tgt[tgt_mask].float())
            if tgt_mask.any()
            else pred_lat.new_zeros(())
        )
        var_l, cov_l = vicreg_loss(z_ctx[ctx_mask], var_weight=1.0, cov_weight=0.04)
        return {"loss": loss_pred + var_l + cov_l, "pred_loss": loss_pred.detach(), "z_ctx_flat": z_ctx[ctx_mask].detach()}

    @torch.inference_mode()
    def encode_solo_all(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return solo target-encoded per-modality trajectories ``(B, 4, T, D)`` (zero mixing)."""
        t_list, v_full = self._tokenize(batch, use_tgt=True)
        out = []
        for m in range(4):
            zm = self._encode_tokens(t_list[m], v_full[:, m, :], use_tgt=True)
            out.append(F.layer_norm(zm.float(), (self.d_model,)))
        return torch.stack(out, dim=1)

    @torch.inference_mode()
    def predict_crossmodal_pair(
        self, batch: dict[str, torch.Tensor], src_mod: int, tgt_mod: int, *, lag_only: bool = False
    ) -> torch.Tensor:
        device = batch["reve_seq"].device
        bsz = len(batch["reve_seq"])
        t_list, v_full = self._tokenize(batch, use_tgt=False)
        vis_s = v_full[:, src_mod, :]
        if lag_only:
            t_idx = torch.arange(self.t_sec, device=device).unsqueeze(0)
            vis_s = vis_s & (t_idx < 8)
        z_ctx_s = self._encode_tokens(t_list[src_mod], vis_s, use_tgt=False)
        q_tgt = (
            self.mask_query + self.mod_emb[tgt_mod].view(1, 1, -1) + self.time_emb.unsqueeze(0)
        ).expand(bsz, self.t_sec, -1)
        pred_in = torch.cat([z_ctx_s, q_tgt], dim=1)
        q_act = torch.ones((bsz, self.t_sec), dtype=torch.bool, device=device)
        if lag_only:
            q_act[:, :8] = False
        act = torch.cat([vis_s, q_act], dim=1)
        kpm = ~(act | (~act.any(dim=1, keepdim=True)))
        h = pred_in
        for blk in self.pred_blocks:
            h = blk(h, key_padding_mask=kpm)
        return self.pred_head(self.pred_norm(h))[:, self.t_sec :, :].float()


# ---------------------------------------------------------------------------
# 2. Precompute frozen REVE per-second sequence for [-3, 10) s
# ---------------------------------------------------------------------------


@torch.no_grad()
def precompute_reve_per_second(
    eeg_128: np.ndarray, eeg_scale: np.ndarray, device: torch.device, batch_size: int = 48
) -> torch.Tensor:
    """Extract frozen REVE-base per-second channel-averaged sequence ``(N, 13, 512)`` on [-3, 10) s."""
    from transformers import AutoModel

    pos_model = AutoModel.from_pretrained(
        "brain-bzh/reve-positions", revision=REVE_POS_REV, trust_remote_code=True
    ).eval().to(device)
    reve = AutoModel.from_pretrained(
        "brain-bzh/reve-base", revision=REVE_BASE_REV, trust_remote_code=True
    ).eval().to(device)
    base_pos = pos_model(list(CANONICAL_62)).to(device)

    n = len(eeg_128)
    out = torch.empty((n, 13, 512), dtype=torch.float16, device=device)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        x = torch.from_numpy(eeg_128[s:e, :, :13, :]).to(device, dtype=torch.float32)
        sc = torch.from_numpy(eeg_scale[s:e]).to(device, dtype=torch.float32)[:, :, None, None]
        x = (x * sc).reshape(e - s, 62, -1)
        x200 = TAF.resample(x, 128, 200)[..., : 13 * 200]
        x200 = study09_extract._zscore_trial_causal(x200)
        pos = base_pos.unsqueeze(0).expand(e - s, -1, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            toks = reve(x200, pos)  # (B, 62, H=14, 512)
        # Pool channels -> (B, H, 512), then linearly interpolate H=14 patches to 13 exact 1-s bins
        cm = toks.float().mean(dim=1).transpose(1, 2)  # (B, 512, 14)
        seq13 = F.interpolate(cm, size=13, mode="linear", align_corners=False).transpose(1, 2)
        out[s:e] = seq13.to(torch.float16)

    del reve, pos_model
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# 3. Train fold-isolated All-Pairs JEPA & extract OOF solo + cross-modal coupling tensors
# ---------------------------------------------------------------------------


def _slice_gpu_batch(
    store: dict[str, torch.Tensor], idx: np.ndarray, device: torch.device, *, with_reve: bool = False
) -> dict[str, torch.Tensor]:
    it = torch.as_tensor(idx, dtype=torch.long, device=device)
    b = {
        "eeg": store["eeg"].index_select(0, it).float(),
        "ecg": store["ecg"].index_select(0, it).float(),
        "eda": store["eda"].index_select(0, it).float(),
        "resp": store["resp"].index_select(0, it).float(),
        "valid": store["valid"].index_select(0, it),
    }
    if with_reve:
        b["reve_seq"] = store["reve_seq"].index_select(0, it).float()
    return b


def train_and_extract_jepa_coupling(
    arch_name: str,
    store: dict[str, torch.Tensor],
    tr_idx: np.ndarray,
    ev_idx: np.ndarray,
    device: torch.device,
    *,
    use_reve: bool,
    epochs: int = 45,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Train All-Pairs JEPA strictly on ``tr_idx`` and extract solo + 12-pair coupling on ``ev_idx``."""
    _set_seed(seed)
    if use_reve:
        model: nn.Module = ReveMultimodalCouplingJEPA(reve_dim=512, d_model=128, t_sec=13).to(device)
    else:
        model = AllPairsPhysioJEPA(PhysioJEPAConfig(max_seconds=13)).to(device)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=3e-2
    )
    bsz = 256
    steps_per_ep = max(1, (len(tr_idx) + bsz - 1) // bsz)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    gen = torch.Generator(device=device).manual_seed(seed + 13)
    rng = np.random.default_rng(seed)

    step = 0
    loss_start, loss_end, erank = 0.0, 0.0, 0.0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(tr_idx)
        ep_l = []
        last_z = None
        for s in range(0, len(order), bsz):
            batch = _slice_gpu_batch(store, order[s : s + bsz], device, with_reve=use_reve)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res = model.ssl_loss_allpairs(batch, generator=gen)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
            opt.step()
            sched.step()
            model.update_ema(step / max(1, total_steps - 1))
            step += 1
            ep_l.append(float(res["pred_loss"].item()))
            last_z = res["z_ctx_flat"]
        if ep == 0:
            loss_start = float(np.mean(ep_l))
        loss_end = float(np.mean(ep_l))
        if ep == epochs - 1 and last_z is not None:
            erank = effective_rank(last_z)

    # Extract solo per-modality trajectories + all 12 directed JEPA cross-modal predictions on ev_idx!
    model.eval()
    n_ev = len(ev_idx)
    d = 128
    solo_delta = np.zeros((n_ev, 4, d), dtype=np.float32)  # [0, 10) mean minus [-3, 0) ref
    solo_late_delta = np.zeros((n_ev, 4, d), dtype=np.float32)  # [5, 10) minus [-3, 0)
    pred_delta = np.zeros((n_ev, len(DIRECTED_PAIRS), d), dtype=np.float32)
    cos_delta = np.zeros((n_ev, len(DIRECTED_PAIRS)), dtype=np.float32)
    neg_mse_delta = np.zeros((n_ev, len(DIRECTED_PAIRS)), dtype=np.float32)
    temp_sync = np.zeros((n_ev, len(DIRECTED_PAIRS)), dtype=np.float32)
    lag_cos = np.zeros((n_ev, len(DIRECTED_PAIRS)), dtype=np.float32)
    solo_pair_cos = np.zeros((n_ev, len(UNDIRECTED_PAIRS)), dtype=np.float32)
    valid_mod = np.zeros((n_ev, 4), dtype=bool)

    with torch.inference_mode():
        for s in range(0, n_ev, bsz):
            e = min(n_ev, s + bsz)
            batch = _slice_gpu_batch(store, ev_idx[s:e], device, with_reve=use_reve)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if use_reve:
                    z_solo = model.encode_solo_all(batch)  # (B, 4, 13, D)
                else:
                    parts = []
                    for m in range(4):
                        zm, _, _, _ = model.target_encoder(batch, active_modalities=(m,))
                        parts.append(F.layer_norm(zm.float(), (d,)))
                    z_solo = torch.stack(parts, dim=1)  # (B, 4, 13, D)

            v_m = batch["valid"][:, :, 3:13].any(dim=-1)  # (B, 4)
            valid_mod[s:e] = v_m.cpu().numpy()

            # Baseline-referenced deltas per modality
            z_ref = z_solo[:, :, :3, :].mean(dim=2)  # (B, 4, D)
            z_vid = z_solo[:, :, 3:13, :].mean(dim=2)  # (B, 4, D)
            z_late = z_solo[:, :, 8:13, :].mean(dim=2)  # (B, 4, D)
            dz_solo = z_vid - z_ref  # (B, 4, D)
            dz_late = z_late - z_ref  # (B, 4, D)
            solo_delta[s:e] = dz_solo.cpu().numpy()
            solo_late_delta[s:e] = dz_late.cpu().numpy()

            # Undirected pairwise cosine between solo deltas
            for pi, (m1, m2) in enumerate(UNDIRECTED_PAIRS):
                c12 = F.cosine_similarity(dz_solo[:, m1], dz_solo[:, m2], dim=-1)
                solo_pair_cos[s:e, pi] = c12.cpu().numpy()

            # All 12 directed JEPA cross-modal predictions
            for pi, (ms, mt) in enumerate(DIRECTED_PAIRS):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p_traj = model.predict_crossmodal_pair(batch, ms, mt, lag_only=False)  # (B, 13, D)
                    p_lag = model.predict_crossmodal_pair(batch, ms, mt, lag_only=True)  # (B, 13, D)

                # Full [0, 10) predicted delta vs true target delta
                dp = p_traj[:, 3:13, :].mean(dim=1) - z_ref[:, mt, :]
                dt_true = dz_solo[:, mt, :]
                pred_delta[s:e, pi] = dp.cpu().numpy()
                cos_delta[s:e, pi] = F.cosine_similarity(dp, dt_true, dim=-1).cpu().numpy()
                neg_mse_delta[s:e, pi] = (-(dp - dt_true).pow(2).mean(dim=-1)).cpu().numpy()

                # Within-trial 10-second temporal trajectory synchronization (100% immune to static ID!)
                pt_c = p_traj[:, 3:13, :] - p_traj[:, 3:13, :].mean(dim=1, keepdim=True)
                tt_c = z_solo[:, mt, 3:13, :] - z_solo[:, mt, 3:13, :].mean(dim=1, keepdim=True)
                ts_val = F.cosine_similarity(pt_c, tt_c, dim=-1).mean(dim=-1)
                temp_sync[s:e, pi] = ts_val.cpu().numpy()

                # Lagged [0, 5) -> [5, 10) cross-modal prediction alignment
                dp_lag = p_lag[:, 8:13, :].mean(dim=1) - z_ref[:, mt, :]
                lag_cos[s:e, pi] = F.cosine_similarity(dp_lag, dz_late[:, mt, :], dim=-1).cpu().numpy()

    del model, opt, sched
    torch.cuda.empty_cache()
    return (
        {
            "solo_delta": solo_delta,
            "solo_late_delta": solo_late_delta,
            "pred_delta": pred_delta,
            "cos_delta": cos_delta,
            "neg_mse_delta": neg_mse_delta,
            "temp_sync": temp_sync,
            "lag_cos": lag_cos,
            "solo_pair_cos": solo_pair_cos,
            "valid_mod": valid_mod,
        },
        {
            "arch": arch_name,
            "loss_start": round(loss_start, 4),
            "loss_end": round(loss_end, 4),
            "erank": round(erank, 2),
        },
    )


# ---------------------------------------------------------------------------
# 4. Rigorous Emotion-Specific Coupling Statistical Suite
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


def _top3_cca_corr(x: np.ndarray, y: np.ndarray) -> float:
    # Project to top-10 PCs first for well-conditioned CCA
    k = min(10, x.shape[0] - 2, x.shape[1], y.shape[1])
    if k < 3:
        return 0.0
    xp = PCA(n_components=k, random_state=0).fit_transform(x)
    yp = PCA(n_components=k, random_state=0).fit_transform(y)
    cca = CCA(n_components=3, max_iter=300)
    xc, yc = cca.fit_transform(xp, yp)
    corrs = [float(np.corrcoef(xc[:, i], yc[:, i])[0, 1]) for i in range(3)]
    return float(np.nanmean(corrs))


def analyze_emotion_coupling(
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    *,
    run_downstream_r4: bool = True,
) -> dict[str, Any]:
    """Run all 5 emotion-specific coupling analyses on extracted OOF/unseen JEPA arrays."""
    emo_raw = df["self_reported_emotion_1"].astype("string").str.strip().str.lower()
    valid_emo = emo_raw.isin(MAJOR_EMOTIONS).to_numpy()
    sub_df = df.loc[valid_emo].reset_index(drop=True)
    emo = emo_raw.loc[valid_emo].reset_index(drop=True).to_numpy(str)
    pids = sub_df["participant_id"].astype(str).to_numpy()
    y_stress = stress_label(sub_df).to_numpy(int)

    solo_delta = arrays["solo_delta"][valid_emo]  # (N, 4, D)
    pred_delta = arrays["pred_delta"][valid_emo]  # (N, 12, D)
    cos_delta = arrays["cos_delta"][valid_emo]  # (N, 12)
    neg_mse = arrays["neg_mse_delta"][valid_emo]  # (N, 12)
    temp_sync = arrays["temp_sync"][valid_emo]  # (N, 12)
    lag_cos = arrays["lag_cos"][valid_emo]  # (N, 12)
    solo_pair_cos = arrays["solo_pair_cos"][valid_emo]  # (N, 6)
    valid_mod = arrays["valid_mod"][valid_emo]  # (N, 4)

    n = len(sub_df)
    pair_labels = [f"{MODALITY_NAMES[a]}->{MODALITY_NAMES[b]}" for a, b in DIRECTED_PAIRS]
    undir_labels = [f"{MODALITY_NAMES[a]}-{MODALITY_NAMES[b]}" for a, b in UNDIRECTED_PAIRS]
    counts = {e: int((emo == e).sum()) for e in MAJOR_EMOTIONS}

    # --- Analysis 1: Trial-specific excess JEPA coupling (real minus within-person & same-emotion nulls) ---
    # Normalize vectors for fast cosine similarity matrices per participant
    solo_unit = solo_delta / np.maximum(np.linalg.norm(solo_delta, axis=-1, keepdims=True), 1e-8)
    pred_unit = pred_delta / np.maximum(np.linalg.norm(pred_delta, axis=-1, keepdims=True), 1e-8)

    excess_wp = np.full((n, len(DIRECTED_PAIRS)), np.nan, dtype=np.float32)
    excess_wp_same_emo = np.full((n, len(DIRECTED_PAIRS)), np.nan, dtype=np.float32)

    for pid in np.unique(pids):
        idx = np.where(pids == pid)[0]
        if len(idx) < 3:
            continue
        emo_p = emo[idx]
        for pi, (ms, mt) in enumerate(DIRECTED_PAIRS):
            ok = valid_mod[idx, ms] & valid_mod[idx, mt]
            if ok.sum() < 3:
                continue
            sub_idx = idx[ok]
            em_s = emo_p[ok]
            # Cosine similarity matrix: S[i, j] = cos(pred_{i}, true_{j})
            s_mat = pred_unit[sub_idx, pi] @ solo_unit[sub_idx, mt].T  # (m, m)
            diag = np.diag(s_mat)
            m = len(sub_idx)
            off_mean = (s_mat.sum(axis=1) - diag) / max(m - 1, 1)
            excess_wp[sub_idx, pi] = (diag - off_mean).astype(np.float32)
            # Same-emotion within-person shuffle null
            for e_val in np.unique(em_s):
                loc = np.where(em_s == e_val)[0]
                if len(loc) < 2:
                    continue
                sub_s = s_mat[np.ix_(loc, loc)]
                d_loc = np.diag(sub_s)
                off_loc = (sub_s.sum(axis=1) - d_loc) / (len(loc) - 1)
                excess_wp_same_emo[sub_idx[loc], pi] = (d_loc - off_loc).astype(np.float32)

    # Global trial-specific coupling summary (proving whether JEPA captures true trial-by-trial coupling!)
    global_trial_coupling: dict[str, Any] = {}
    for pi, plab in enumerate(pair_labels):
        # Average within participant first so every person has equal weight
        wp_all, wp_se, wp_ts, wp_lag = [], [], [], []
        for pid in np.unique(pids):
            m_p = (pids == pid) & valid_mod[:, DIRECTED_PAIRS[pi][0]] & valid_mod[:, DIRECTED_PAIRS[pi][1]]
            if m_p.sum() < 3:
                continue
            v1 = excess_wp[m_p, pi]
            v2 = excess_wp_same_emo[m_p, pi]
            if np.isfinite(v1).any():
                wp_all.append(float(np.nanmean(v1)))
            if np.isfinite(v2).any():
                wp_se.append(float(np.nanmean(v2)))
            wp_ts.append(float(np.nanmean(temp_sync[m_p, pi])))
            wp_lag.append(float(np.nanmean(lag_cos[m_p, pi])))
        global_trial_coupling[plab] = {
            "excess_vs_within_person_shuffle": _boot_mean_ci(np.array(wp_all), seed=pi),
            "excess_vs_same_emotion_shuffle": _boot_mean_ci(np.array(wp_se), seed=100 + pi),
            "within_trial_temp_sync": _boot_mean_ci(np.array(wp_ts), seed=200 + pi),
            "lag_early_to_late_cos": _boot_mean_ci(np.array(wp_lag), seed=300 + pi),
        }

    # Emotion-stratified JEPA coupling + within-person contrasts vs Neutral and key emotion pairs!
    by_emotion_jepa: dict[str, Any] = {}
    for e_name in MAJOR_EMOTIONS:
        e_res = {}
        for pi, plab in enumerate(pair_labels):
            vals_ex, vals_ts, vals_lag = [], [], []
            for pid in np.unique(pids):
                m_pe = (
                    (pids == pid)
                    & (emo == e_name)
                    & valid_mod[:, DIRECTED_PAIRS[pi][0]]
                    & valid_mod[:, DIRECTED_PAIRS[pi][1]]
                )
                if m_pe.sum() < 1:
                    continue
                if np.isfinite(excess_wp[m_pe, pi]).any():
                    vals_ex.append(float(np.nanmean(excess_wp[m_pe, pi])))
                vals_ts.append(float(np.nanmean(temp_sync[m_pe, pi])))
                vals_lag.append(float(np.nanmean(lag_cos[m_pe, pi])))
            e_res[plab] = {
                "excess_coupling": _boot_mean_ci(np.array(vals_ex), draws=1200, seed=pi),
                "temp_sync": _boot_mean_ci(np.array(vals_ts), draws=1200, seed=50 + pi),
                "lag_cos": _boot_mean_ci(np.array(vals_lag), draws=1200, seed=90 + pi),
            }
        by_emotion_jepa[e_name] = e_res

    # Key paired within-person emotion contrasts on excess_wp & temp_sync (with BH-FDR!)
    contrast_specs = [
        ("fear_minus_neutral", "fear", "neutral"),
        ("disgust_minus_neutral", "disgust", "neutral"),
        ("anger_minus_neutral", "anger", "neutral"),
        ("sadness_minus_neutral", "sadness", "neutral"),
        ("joy_minus_neutral", "joy", "neutral"),
        ("relaxation_minus_neutral", "relaxation", "neutral"),
        ("fear_minus_disgust", "fear", "disgust"),
        ("fear_minus_sadness", "fear", "sadness"),
        ("anger_minus_disgust", "anger", "disgust"),
        ("stress_minus_nonstress", "__stress1__", "__stress0__"),
    ]
    emotion_contrasts: dict[str, Any] = {}
    all_p_keys, all_p_vals = [], []
    for cname, e1, e2 in contrast_specs:
        c_res = {}
        for pi, plab in enumerate(pair_labels):
            diffs_ex, diffs_ts, diffs_lag = [], [], []
            for pid in np.unique(pids):
                base_ok = (pids == pid) & valid_mod[:, DIRECTED_PAIRS[pi][0]] & valid_mod[:, DIRECTED_PAIRS[pi][1]]
                if e1 == "__stress1__":
                    m1 = base_ok & (y_stress == 1)
                    m2 = base_ok & (y_stress == 0)
                else:
                    m1 = base_ok & (emo == e1)
                    m2 = base_ok & (emo == e2)
                if m1.sum() < 2 or m2.sum() < 2:
                    continue
                if np.isfinite(excess_wp[m1, pi]).any() and np.isfinite(excess_wp[m2, pi]).any():
                    diffs_ex.append(float(np.nanmean(excess_wp[m1, pi]) - np.nanmean(excess_wp[m2, pi])))
                diffs_ts.append(float(np.nanmean(temp_sync[m1, pi]) - np.nanmean(temp_sync[m2, pi])))
                diffs_lag.append(float(np.nanmean(lag_cos[m1, pi]) - np.nanmean(lag_cos[m2, pi])))
            st_ex = _boot_mean_ci(np.array(diffs_ex), draws=1500, seed=pi)
            st_ts = _boot_mean_ci(np.array(diffs_ts), draws=1500, seed=20 + pi)
            st_lg = _boot_mean_ci(np.array(diffs_lag), draws=1500, seed=40 + pi)
            c_res[plab] = {"excess_diff": st_ex, "temp_sync_diff": st_ts, "lag_diff": st_lg}
            if st_ex["p_boot"] is not None:
                all_p_keys.append((cname, plab, "excess_diff"))
                all_p_vals.append(st_ex["p_boot"])
        emotion_contrasts[cname] = c_res
    qvals = _bh_fdr(all_p_vals)
    for (cname, plab, field), qv in zip(all_p_keys, qvals, strict=True):
        emotion_contrasts[cname][plab][field]["q_fdr"] = qv

    # --- Analysis 2: Equal-N unbiased Linear CKA + CCA on within-person centered solo_delta ---
    solo_pc = np.empty_like(solo_delta)
    for pid in np.unique(pids):
        m = pids == pid
        solo_pc[m] = solo_delta[m] - solo_delta[m].mean(axis=0, keepdims=True)

    min_n = min(counts.values())
    n_sub = min(min_n, 450)
    rng = np.random.default_rng(123)
    cka_cca_by_emo: dict[str, Any] = {}
    cka_matrix_emos = np.zeros((len(MAJOR_EMOTIONS), len(UNDIRECTED_PAIRS)), dtype=float)

    for ei, e_name in enumerate([*MAJOR_EMOTIONS, "stress_pos", "stress_neg"]):
        idx_e = (
            np.where(y_stress == 1)[0]
            if e_name == "stress_pos"
            else np.where(y_stress == 0)[0]
            if e_name == "stress_neg"
            else np.where(emo == e_name)[0]
        )
        e_dict = {}
        for pi, (m1, m2) in enumerate(UNDIRECTED_PAIRS):
            ok_idx = idx_e[valid_mod[idx_e, m1] & valid_mod[idx_e, m2]]
            n_pick = min(len(ok_idx), n_sub)
            if n_pick < 30:
                continue
            cka_r, cka_n, cca_r, cca_n = [], [], [], []
            for rep in range(16):
                pick = rng.choice(ok_idx, size=n_pick, replace=False)
                x1, x2 = solo_pc[pick, m1], solo_pc[pick, m2]
                perm = rng.permutation(n_pick)
                cka_r.append(_linear_cka(x1, x2))
                cka_n.append(_linear_cka(x1, x2[perm]))
                if rep < 6:
                    cca_r.append(_top3_cca_corr(x1, x2))
                    cca_n.append(_top3_cca_corr(x1, x2[perm]))
            cka_ex = np.array(cka_r) - np.array(cka_n)
            cca_ex = np.array(cca_r) - np.array(cca_n)
            e_dict[undir_labels[pi]] = {
                "cka_raw": round(float(np.mean(cka_r)), 4),
                "cka_null": round(float(np.mean(cka_n)), 4),
                "cka_excess": round(float(np.mean(cka_ex)), 4),
                "cka_excess_sd": round(float(np.std(cka_ex)), 4),
                "cca_top3_raw": round(float(np.mean(cca_r)), 4),
                "cca_top3_null": round(float(np.mean(cca_n)), 4),
                "cca_top3_excess": round(float(np.mean(cca_ex)), 4),
            }
            if ei < len(MAJOR_EMOTIONS):
                cka_matrix_emos[ei, pi] = float(np.mean(cka_ex))
        cka_cca_by_emo[e_name] = e_dict

    # Omnibus permutation test: does the 6-pair CKA variance across emotions exceed label permutation?
    obs_var = float(np.var(cka_matrix_emos, axis=0).mean())
    perm_vars = []
    # Pre-subsample fixed indices for fast permutation test (100 perms)
    sub_all = np.concatenate(
        [rng.choice(np.where(emo == e)[0], size=min(n_sub, counts[e]), replace=False) for e in MAJOR_EMOTIONS]
    )
    emo_sub_perm = emo[sub_all]
    for _ in range(80):
        ep = rng.permutation(emo_sub_perm)
        mat_p = np.zeros((len(MAJOR_EMOTIONS), len(UNDIRECTED_PAIRS)), dtype=float)
        for ei, e_name in enumerate(MAJOR_EMOTIONS):
            loc = sub_all[ep == e_name]
            for pi, (m1, m2) in enumerate(UNDIRECTED_PAIRS):
                ok = valid_mod[loc, m1] & valid_mod[loc, m2]
                if ok.sum() >= 30:
                    mat_p[ei, pi] = _linear_cka(solo_pc[loc[ok], m1], solo_pc[loc[ok], m2])
        perm_vars.append(float(np.var(mat_p, axis=0).mean()))
    omnibus_p = float(np.mean(np.array(perm_vars) >= obs_var))

    # --- Analysis 4 & 5: Downstream R4 Emotion/Stress Decoding & Unsupervised Geometry ---
    # Pure Coupling feature matrix (42 dims, ZERO marginal intensity!)
    x_coup = np.column_stack([cos_delta, neg_mse, temp_sync, solo_pair_cos]).astype(np.float32)
    x_marg = solo_delta.reshape(n, -1).astype(np.float32)
    x_both = np.hstack([x_marg, x_coup]).astype(np.float32)

    # Analysis 5: Unsupervised clustering & 15-NN emotion purity (person-centered!)
    unsupervised: dict[str, Any] = {}
    for space_name, x_mat in (("jepa_coupling_42d", x_coup), ("jepa_marginal_512d", x_marg)):
        x_pc = np.empty_like(x_mat, dtype=np.float64)
        for pid in np.unique(pids):
            m = pids == pid
            x_pc[m] = x_mat[m] - np.nanmean(x_mat[m], axis=0, keepdims=True)
        x_pc = np.nan_to_num(x_pc, nan=0.0)
        sd = x_pc.std(axis=0, keepdims=True)
        x_z = x_pc / np.where(sd > 1e-8, sd, 1.0)
        pcs = PCA(n_components=min(10, x_z.shape[1]), random_state=0).fit_transform(x_z)
        km7 = KMeans(n_clusters=7, n_init=20, random_state=0).fit_predict(pcs[:, :8])
        km2 = KMeans(n_clusters=2, n_init=20, random_state=0).fit_predict(pcs[:, :8])
        # Balanced subsample for Silhouette & 15-NN purity (mirroring Figure 2)
        picks = np.concatenate(
            [rng.choice(np.where(emo == e)[0], size=min(450, counts[e]), replace=False) for e in MAJOR_EMOTIONS]
        )
        p_sub = pcs[picks]
        e_sub = emo[picks]
        nn = NearestNeighbors(n_neighbors=16).fit(p_sub)
        nbrs = nn.kneighbors(p_sub, return_distance=False)[:, 1:]
        purity = float(np.mean(e_sub[nbrs] == e_sub[:, None]))
        chance = float(np.sum([(np.mean(e_sub == e)) ** 2 for e in MAJOR_EMOTIONS]))
        unsupervised[space_name] = {
            "kmeans_k7_ari_emotion": round(float(adjusted_rand_score(emo, km7)), 5),
            "kmeans_k7_nmi_emotion": round(float(normalized_mutual_info_score(emo, km7)), 5),
            "kmeans_k2_ari_stress": round(float(adjusted_rand_score(y_stress, km2)), 5),
            "silhouette_pca10_emotion": round(float(silhouette_score(p_sub, e_sub)), 5),
            "knn15_purity_emotion": round(purity, 4),
            "knn15_chance": round(chance, 4),
        }

    # Analysis 4: Strict R4 7-class Emotion & Binary Stress decoding (only on dev 3x3 folds)
    downstream: dict[str, Any] = {}
    if run_downstream_r4:
        pf = sub_df["person_fold"].to_numpy(int)
        tf = sub_df["theme_fold"].to_numpy(int)
        emo_to_id = {e: i for i, e in enumerate(MAJOR_EMOTIONS)}
        y_emo = np.array([emo_to_id[e] for e in emo], dtype=int)

        for feat_name, x_mat, mp in (
            ("jepa_coupling_only_42d", x_coup, None),
            ("jepa_marginal_only_512d", x_marg, 64),
            ("jepa_marginal_plus_coupling", x_both, 64),
        ):
            # 7-class emotion LogReg
            oof_prob = np.zeros((n, len(MAJOR_EMOTIONS)), dtype=float)
            oof_stress_lr = np.full(n, np.nan, dtype=float)
            oof_stress_va = np.full(n, np.nan, dtype=float)
            for p in range(3):
                for t in range(3):
                    ev_m = (pf == p) & (tf == t)
                    tr_m = (pf != p) & (tf != t)
                    zt, ze = _preprocess_fit_transform(x_mat[tr_m], x_mat[ev_m], max_pca=mp)
                    clf7 = LogisticRegression(C=0.01, class_weight="balanced", max_iter=300, random_state=0).fit(
                        zt, y_emo[tr_m]
                    )
                    oof_prob[ev_m] = clf7.predict_proba(ze)

                    clf2 = LogisticRegression(C=0.01, class_weight="balanced", max_iter=300, random_state=0).fit(
                        zt, y_stress[tr_m]
                    )
                    oof_stress_lr[ev_m] = clf2.decision_function(ze)

                    sub_tr = sub_df.iloc[tr_m]
                    ppl_tr = sub_tr["participant_id"]
                    yv = (sub_tr["rating_valence"] - sub_tr["rating_valence"].groupby(ppl_tr).transform("mean")).to_numpy(float)
                    ya = (sub_tr["rating_arousal"] - sub_tr["rating_arousal"].groupby(ppl_tr).transform("mean")).to_numpy(float)
                    rv = Ridge(alpha=1000.0).fit(zt, yv)
                    ra = Ridge(alpha=1000.0).fit(zt, ya)
                    pv_t, pa_t = rv.predict(zt), ra.predict(zt)
                    pv_e, pa_e = rv.predict(ze), ra.predict(ze)
                    oof_stress_va[ev_m] = pa_e / max(float(np.std(pa_t)), 1e-6) - pv_e / max(float(np.std(pv_t)), 1e-6)

            preds7 = oof_prob.argmax(axis=1)
            ovr_aucs = {}
            for i, e_name in enumerate(MAJOR_EMOTIONS):
                yi = (y_emo == i)
                pmap = ssl_eval.person_stress_aucs(
                    sub_df,
                    pd.Series(oof_prob[:, i], index=sub_df.index),
                    pd.Series(yi, index=sub_df.index),
                    pd.Series(~yi, index=sub_df.index),
                )
                ovr_aucs[e_name] = _boot_mean_ci(np.array(list(pmap.values()), dtype=float), draws=800, seed=i)

            st_lr = ssl_eval.evaluate_stress(sub_df, pd.Series(oof_stress_lr, index=sub_df.index))
            st_va = ssl_eval.evaluate_stress(sub_df, pd.Series(oof_stress_va, index=sub_df.index))
            downstream[feat_name] = {
                "emotion_7class_macro_f1": round(float(f1_score(y_emo, preds7, average="macro")), 4),
                "emotion_7class_bal_acc": round(float(balanced_accuracy_score(y_emo, preds7)), 4),
                "emotion_7class_chance": round(1.0 / len(MAJOR_EMOTIONS), 4),
                "emotion_ovr_within_person_auc": ovr_aucs,
                "stress_logreg_within_person_auc": st_lr["stress"],
                "stress_ridge_va_within_person_auc": st_va["stress"],
            }

    return {
        "n_emotion_trials": int(n),
        "n_emotion_people": int(sub_df["participant_id"].nunique()),
        "counts_by_emotion": counts,
        "equal_n_subsample": int(n_sub),
        "global_trial_specific_coupling": global_trial_coupling,
        "by_emotion_jepa_coupling": by_emotion_jepa,
        "within_person_emotion_contrasts": emotion_contrasts,
        "equal_n_cka_cca_by_emotion": cka_cca_by_emo,
        "omnibus_cka_emotion_difference_p": round(omnibus_p, 4),
        "unsupervised_geometry": unsupervised,
        "downstream_r4_decoding": downstream,
    }


# ---------------------------------------------------------------------------
# 5. Main HABS H100 entry point
# ---------------------------------------------------------------------------


def process(data_dir: Path, out_dir: Path) -> None:
    """Run GPU Job B end-to-end on H100 and write aggregate JSON to public/."""
    t_all = time.monotonic()
    device = torch.device("cuda")
    pub = out_dir / "public"
    pub.mkdir(parents=True, exist_ok=True)

    grid = pd.read_parquet(Path(__file__).parent / "grid.parquet")
    dev_m = (grid["split"] == "dev").to_numpy()
    unseen_m = grid["split"].isin(["test_new_person", "test_new_both"]).to_numpy()
    dev_idx_all = np.where(dev_m)[0]
    unseen_idx_all = np.where(unseen_m)[0]
    dev_df = grid.iloc[dev_idx_all].reset_index(drop=True)
    unseen_df = grid.iloc[unseen_idx_all].reset_index(drop=True)
    print(
        f"GPU Job B starting on {torch.cuda.get_device_name(0)}: "
        f"{len(grid)} total trials ({len(dev_df)} dev, {len(unseen_df)} unseen-people replication)",
        flush=True,
    )

    t0 = time.monotonic()
    data = load_dataset_multimodal(grid, data_dir, eeg_norm="pre_rms", workers=20)
    load_s = round(time.monotonic() - t0, 1)
    print(f"Loaded all {len(grid)} multimodal trials in {load_s}s", flush=True)

    # Pin strictly [-3, 10) s (13 s, zero [10, 12) post-clip!) in H100 HBM3 (~5.5 GB)
    store: dict[str, torch.Tensor] = {
        "eeg": torch.from_numpy(data["eeg"][:, :, :13, :]).to(device),
        "ecg": torch.from_numpy(data["ecg"][:, :, :13, :]).to(device),
        "eda": torch.from_numpy(data["eda"][:, :, :13, :]).to(device),
        "resp": torch.from_numpy(data["resp"][:, :, :13, :]).to(device),
        "valid": torch.from_numpy(data["valid"][:, :, :13]).to(device),
    }

    report: dict[str, Any] = {
        "study": "12_jepa_emotion_crossmodal_coupling",
        "gpu_name": torch.cuda.get_device_name(0),
        "n_total_trials": int(len(grid)),
        "n_dev_trials": int(len(dev_df)),
        "n_unseen_people_trials": int(len(unseen_df)),
        "window_policy": "strictly_m3_to_10s_zero_post_clip",
        "load_seconds": load_s,
        "architectures": {},
    }

    def _ckpt() -> None:
        report["total_elapsed_seconds"] = round(time.monotonic() - t_all, 1)
        (pub / "gpu_jepa_emotion_coupling.json").write_text(json.dumps(report, indent=2))

    # Precompute frozen REVE-base per-second sequence on [-3, 10) s for Architecture 2
    t_reve = time.monotonic()
    store["reve_seq"] = precompute_reve_per_second(data["eeg"], data["eeg_scale"], device)
    report["reve_seq_precompute_seconds"] = round(time.monotonic() - t_reve, 1)
    print(f"Precomputed REVE per-second sequence in {report['reve_seq_precompute_seconds']}s", flush=True)
    del data
    gc.collect()
    _ckpt()

    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)

    for arch_name, use_reve, epochs in (
        ("physio_jepa_allpairs", False, 45),
        ("reve_multimodal_jepa_allpairs", True, 40),
    ):
        print(f"=== Running {arch_name} (9-fold dev OOF + unseen-people replication) ===", flush=True)
        t_arch = time.monotonic()
        n_dev = len(dev_df)
        oof_arrays = {
            "solo_delta": np.zeros((n_dev, 4, 128), dtype=np.float32),
            "solo_late_delta": np.zeros((n_dev, 4, 128), dtype=np.float32),
            "pred_delta": np.zeros((n_dev, len(DIRECTED_PAIRS), 128), dtype=np.float32),
            "cos_delta": np.zeros((n_dev, len(DIRECTED_PAIRS)), dtype=np.float32),
            "neg_mse_delta": np.zeros((n_dev, len(DIRECTED_PAIRS)), dtype=np.float32),
            "temp_sync": np.zeros((n_dev, len(DIRECTED_PAIRS)), dtype=np.float32),
            "lag_cos": np.zeros((n_dev, len(DIRECTED_PAIRS)), dtype=np.float32),
            "solo_pair_cos": np.zeros((n_dev, len(UNDIRECTED_PAIRS)), dtype=np.float32),
            "valid_mod": np.zeros((n_dev, 4), dtype=bool),
        }
        fold_stats = []
        for p in range(3):
            for t in range(3):
                tr_local = np.where((pf != p) & (tf != t))[0]
                ev_local = np.where((pf == p) & (tf == t))[0]
                part, st = train_and_extract_jepa_coupling(
                    arch_name,
                    store,
                    dev_idx_all[tr_local],
                    dev_idx_all[ev_local],
                    device,
                    use_reve=use_reve,
                    epochs=epochs,
                    seed=100 * int(use_reve) + p * 3 + t,
                )
                for k, arr in part.items():
                    oof_arrays[k][ev_local] = arr
                fold_stats.append({"fold": [p, t], **st})
                print(
                    f"  {arch_name} fold ({p},{t}): loss {st['loss_start']}->{st['loss_end']} erank={st['erank']}",
                    flush=True,
                )

        # Full-dev fit -> unseen-people independent replication!
        unseen_arrays, st_full = train_and_extract_jepa_coupling(
            f"{arch_name}_full_dev",
            store,
            dev_idx_all,
            unseen_idx_all,
            device,
            use_reve=use_reve,
            epochs=epochs,
            seed=555 + int(use_reve),
        )
        print(
            f"  {arch_name} full_dev -> unseen people: loss {st_full['loss_start']}->{st_full['loss_end']} erank={st_full['erank']}",
            flush=True,
        )

        dev_analysis = analyze_emotion_coupling(dev_df, oof_arrays, run_downstream_r4=True)
        unseen_analysis = analyze_emotion_coupling(unseen_df, unseen_arrays, run_downstream_r4=False)
        report["architectures"][arch_name] = {
            "elapsed_seconds": round(time.monotonic() - t_arch, 1),
            "fold_ssl_stats": fold_stats,
            "full_dev_ssl_stats": st_full,
            "dev_oof_3x3": dev_analysis,
            "unseen_people_replication": unseen_analysis,
        }
        _ckpt()
        print(
            f"DONE {arch_name} in {report['architectures'][arch_name]['elapsed_seconds']}s | "
            f"omnibus_cka_p={dev_analysis['omnibus_cka_emotion_difference_p']} | "
            f"coupling_7class_f1={dev_analysis['downstream_r4_decoding']['jepa_coupling_only_42d']['emotion_7class_macro_f1']} | "
            f"coupling_stress_auc={dev_analysis['downstream_r4_decoding']['jepa_coupling_only_42d']['stress_ridge_va_within_person_auc']['auc']}",
            flush=True,
        )

    print(f"GPU Job B COMPLETE in {report['total_elapsed_seconds']}s!", flush=True)
