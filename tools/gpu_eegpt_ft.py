"""HABS H100 GPU Job A2: Standalone EEGPT (25.3M) full-weight fine-tuning (EEG-only & Multimodal).

Evaluates strictly inside the canonical HABS development split
(``habs-ssl-2026-11-24-b``, 12,693 trials, 228 IDs, 66 themes) on strictly
intra-clip ``[0, 10) s`` signals under 3x3 blocked ``person x theme`` outer CV
and strict person-and-theme-disjoint inner early stopping:

1. ``eegpt_frozen_head``: Frozen pretrained EEGPT + attention/phase head (reference).
2. ``eegpt_ft_top50_eeg``: Full-weight (non-LoRA) fine-tuning of top 50% of EEGPT
   Transformer blocks on EEG ``[0, 10) s`` alone.
3. ``eegpt_ft_top50_mm_encoders``: Full-weight fine-tuning of top 50% of EEGPT
   blocks + dedicated trainable raw-signal encoders for ECG (128 Hz), EDA (16 Hz),
   and Resp (16 Hz) + Cross-Modal Attention Fusion.
4. ``eegpt_frozen_mm_encoders``: Frozen EEGPT + dedicated trainable ECG/EDA/Resp
   raw-signal encoders + Cross-Modal Attention Fusion.
"""

from __future__ import annotations

import copy
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as TAF
from decoding import ssl_eval
from decoding.ssl_audit import CANONICAL_62
from decoding.ssl_data import load_dataset_multimodal
from decoding.ssl_fm_extract import EEGPT_54_CHANS, make_chs_info
from decoding.ssl_models import PeripheralPatchTokenizer, TransformerBlock, count_parameters
from decoding.study09_lora import (
    _internal_person_theme_val_split,
    intra_subject_ranking_loss,
    sample_person_grouped_batches,
)
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from habs_stress.pub_revision import stress_label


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
        res["macro_f1_calibrated"] = round(
            float(f1_score(y[valid], pred_cal[valid], average="macro", zero_division=0)), 4
        )
        res["balanced_accuracy"] = round(float(balanced_accuracy_score(y[valid], pred_cal[valid])), 4)
        res["pooled_auc"] = round(float(roc_auc_score(y[valid], sc[valid])), 4)
        return res, pp

    res_dir, pp_dir = _eval_one(oof_direct)
    res_va, pp_va = _eval_one(oof_va)
    res_aff = ssl_eval.evaluate_valence_arousal(
        dev_df, pd.Series(oof_v, index=dev_df.index), pd.Series(oof_a, index=dev_df.index)
    )
    out: dict[str, Any] = {"stress_direct": res_dir, "stress_va": res_va, "affect": res_aff}
    if ref_pp is not None:
        out["paired_va_vs_eegpt_frozen"] = ssl_eval.paired_gain_ci(pp_va, ref_pp)
        out["paired_direct_vs_eegpt_frozen"] = ssl_eval.paired_gain_ci(pp_dir, ref_pp)
    return out, pp_va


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


class PeripheralModalityBank(nn.Module):
    def __init__(self, d_mod: int = 128) -> None:
        super().__init__()
        self.ecg_tok = PeripheralPatchTokenizer(2, d_mod, kernel=9)
        self.eda_tok = PeripheralPatchTokenizer(2, d_mod, kernel=5)
        self.resp_tok = PeripheralPatchTokenizer(2, d_mod, kernel=5)
        self.proj = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(d_mod * 3), nn.Linear(d_mod * 3, d_mod), nn.GELU(), nn.LayerNorm(d_mod))
                for _ in range(3)
            ]
        )

    def forward(
        self, ecg: torch.Tensor, eda: torch.Tensor, resp: torch.Tensor, valid_body: torch.Tensor
    ) -> torch.Tensor:
        seqs = [self.ecg_tok(ecg), self.eda_tok(eda), self.resp_tok(resp)]
        summaries = []
        for m, seq in enumerate(seqs):
            vm = valid_body[:, m, :].float().unsqueeze(-1)
            seq_m = seq * vm
            z_ref = seq_m[:, :3, :].sum(dim=1) / vm[:, :3, :].sum(dim=1).clamp(min=1.0)
            z_e = seq_m[:, 3:8, :].sum(dim=1) / vm[:, 3:8, :].sum(dim=1).clamp(min=1.0)
            z_l = seq_m[:, 8:13, :].sum(dim=1) / vm[:, 8:13, :].sum(dim=1).clamp(min=1.0)
            summaries.append(self.proj[m](torch.cat([z_e - z_ref, z_l - z_ref, z_l - z_e], dim=-1)))
        return torch.stack(summaries, dim=1)


class CrossModalFusionHead(nn.Module):
    def __init__(self, eeg_dim: int, d_mod: int = 128, dropout: float = 0.30) -> None:
        super().__init__()
        self.eeg_proj = nn.Sequential(
            nn.LayerNorm(eeg_dim), nn.Dropout(dropout), nn.Linear(eeg_dim, d_mod), nn.GELU(), nn.LayerNorm(d_mod)
        )
        self.mod_emb = nn.Parameter(torch.randn(1, 4, d_mod) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_mod, 4, mlp_ratio=2.5, dropout=0.20) for _ in range(2)])
        self.norm = nn.LayerNorm(d_mod)
        self.gate = nn.Linear(d_mod, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_mod * 2), nn.Dropout(dropout), nn.Linear(d_mod * 2, d_mod), nn.GELU(), nn.Dropout(0.20), nn.Linear(d_mod, 3)
        )

    def forward(self, z_eeg: torch.Tensor, z_b3: torch.Tensor) -> dict[str, torch.Tensor]:
        toks = torch.cat([self.eeg_proj(z_eeg).unsqueeze(1), z_b3], dim=1) + self.mod_emb
        h = toks
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        w = torch.softmax(self.gate(h), dim=1)
        feat = torch.cat([(w * h).sum(dim=1), h.mean(dim=1)], dim=-1)
        out = self.head(feat)
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}


class EegptAffectModel(nn.Module):
    def __init__(self, base_eegpt: nn.Module, *, unfreeze_top_frac: float, multimodal: bool) -> None:
        super().__init__()
        self.eegpt = copy.deepcopy(base_eegpt)
        self.multimodal = bool(multimodal)
        for p in self.eegpt.parameters():
            p.requires_grad = False
        if unfreeze_top_frac > 0.0:
            block_lists = [m for m in self.eegpt.modules() if isinstance(m, nn.ModuleList) and len(m) >= 4]
            if block_lists:
                main_blocks = max(block_lists, key=len)
                n_unfreeze = max(2, int(round(len(main_blocks) * unfreeze_top_frac)))
                for blk in list(main_blocks)[-n_unfreeze:]:
                    for p in blk.parameters():
                        p.requires_grad = True
                for n_, p in self.eegpt.named_parameters():
                    if "norm" in n_.lower() and "chan" not in n_.lower():
                        p.requires_grad = True
            else:
                for p in self.eegpt.parameters():
                    p.requires_grad = True

        eeg_dim = 512 * 3
        if self.multimodal:
            self.periph = PeripheralModalityBank(128)
            self.fusion = CrossModalFusionHead(eeg_dim, 128)
            self.head = None
        else:
            self.periph = None
            self.fusion = None
            self.head = nn.Sequential(
                nn.LayerNorm(eeg_dim), nn.Dropout(0.35), nn.Linear(eeg_dim, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 3)
            )

    def _encode(self, x_4s: torch.Tensor) -> torch.Tensor:
        return self.eegpt(x_4s, return_features=True)["tokens"].float().mean(dim=(1, 2))

    def forward(
        self, x_e4: torch.Tensor, x_l4: torch.Tensor, body: tuple[torch.Tensor, ...] | None = None
    ) -> dict[str, torch.Tensor]:
        if any(p.requires_grad for p in self.eegpt.parameters()):
            ze, zl = self._encode(x_e4), self._encode(x_l4)
        else:
            with torch.no_grad():
                ze, zl = self._encode(x_e4), self._encode(x_l4)
        z_eeg = torch.cat([ze, zl, zl - ze], dim=-1)
        if self.multimodal:
            assert body is not None and self.periph is not None and self.fusion is not None
            return self.fusion(z_eeg, self.periph(*body))
        assert self.head is not None
        out = self.head(z_eeg)
        return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}


def process(data_dir: Path, out_dir: Path) -> None:
    from braindecode.models import EEGPT

    t_all = time.monotonic()
    device = torch.device("cuda")
    pub = out_dir / "public"
    pub.mkdir(parents=True, exist_ok=True)

    grid = pd.read_parquet(Path(__file__).parent / "grid.parquet")
    dev_df = grid.loc[grid["split"] == "dev"].reset_index(drop=True)
    n = len(dev_df)
    print(f"GPU Job A2 (EEGPT) starting on {torch.cuda.get_device_name(0)}: {n} dev trials", flush=True)

    t0 = time.monotonic()
    data = load_dataset_multimodal(dev_df, data_dir, eeg_norm="pre_rms", workers=20)
    load_s = round(time.monotonic() - t0, 1)

    body_gpu = {
        "ecg": torch.from_numpy(data["ecg"][:, :, :13, :]).to(device),
        "eda": torch.from_numpy(data["eda"][:, :, :13, :]).to(device),
        "resp": torch.from_numpy(data["resp"][:, :, :13, :]).to(device),
        "valid_body": torch.from_numpy(data["valid"][:, 1:4, :13]).to(device),
    }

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

    x_e4 = torch.empty((n, 54, 1024), dtype=torch.float16, device=device)
    x_l4 = torch.empty((n, 54, 1024), dtype=torch.float16, device=device)
    for s in range(0, n, 128):
        e = min(n, s + 128)
        sc = torch.from_numpy(data["eeg_scale"][s:e][:, keep_idx].copy()).to(device, dtype=torch.float32)[:, :, None, None]
        raw_e = torch.from_numpy(data["eeg"][s:e][:, keep_idx, 3:7, :].copy()).to(device, dtype=torch.float32) * sc * 1e-3
        raw_l = torch.from_numpy(data["eeg"][s:e][:, keep_idx, 8:12, :].copy()).to(device, dtype=torch.float32) * sc * 1e-3
        x_e4[s:e] = TAF.resample(raw_e.reshape(e - s, 54, -1).contiguous(), 128, 256)[..., :1024].to(torch.float16)
        x_l4[s:e] = TAF.resample(raw_l.reshape(e - s, 54, -1).contiguous(), 128, 256)[..., :1024].to(torch.float16)
    del data
    gc.collect()

    # Precompute frozen EEGPT vectors (N, 1536) for ultra-fast frozen variants!
    base_gpu = copy.deepcopy(base_eegpt).to(device).eval()
    z_frozen = torch.empty((n, 1536), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for s in range(0, n, 64):
            e = min(n, s + 64)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ze = base_gpu(x_e4[s:e].float(), return_features=True)["tokens"].float().mean(dim=(1, 2))
                zl = base_gpu(x_l4[s:e].float(), return_features=True)["tokens"].float().mean(dim=(1, 2))
            z_frozen[s:e] = torch.cat([ze, zl, zl - ze], dim=-1)
    del base_gpu
    torch.cuda.empty_cache()

    pf = dev_df["person_fold"].to_numpy(int)
    tf = dev_df["theme_fold"].to_numpy(int)
    report: dict[str, Any] = {
        "study": "12_gpu_eegpt_finetuning",
        "gpu_name": torch.cuda.get_device_name(0),
        "n_dev_trials": int(n),
        "load_seconds": load_s,
        "models": {},
    }

    def _ckpt() -> None:
        report["total_elapsed_seconds"] = round(time.monotonic() - t_all, 1)
        (pub / "gpu_eegpt_ft.json").write_text(json.dumps(report, indent=2))

    ref_pp: dict[str, float] | None = None
    variants = [
        ("eegpt_frozen_head", 0.0, False, 14, 8e-4, True),
        ("eegpt_frozen_mm_encoders", 0.0, True, 16, 8e-4, True),
        ("eegpt_ft_top50_eeg", 0.50, False, 8, 5e-5, False),
        ("eegpt_ft_top50_mm_encoders", 0.50, True, 8, 5e-5, False),
    ]

    for vname, unfreeze_frac, multimodal, epochs, lr_bb, use_cached_z in variants:
        print(f"=== {vname} ===", flush=True)
        t_v = time.perf_counter()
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

                if use_cached_z:
                    if multimodal:
                        class _CachedMM(nn.Module):
                            def __init__(self) -> None:
                                super().__init__()
                                self.periph = PeripheralModalityBank(128)
                                self.fusion = CrossModalFusionHead(1536, 128)

                            def forward(self, z: torch.Tensor, body: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
                                return self.fusion(z, self.periph(*body))

                        net: nn.Module = _CachedMM().to(device)
                    else:
                        class _CachedEEG(nn.Module):
                            def __init__(self) -> None:
                                super().__init__()
                                self.head = nn.Sequential(
                                    nn.LayerNorm(1536), nn.Dropout(0.35), nn.Linear(1536, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 3)
                                )

                            def forward(self, z: torch.Tensor, body: Any = None) -> dict[str, torch.Tensor]:
                                out = self.head(z)
                                return {"stress": out[:, 0], "valence": out[:, 1], "arousal": out[:, 2]}

                        net = _CachedEEG().to(device)
                    pg = [{"params": [q for q in net.parameters() if q.requires_grad], "lr": lr_bb, "weight_decay": 3e-2}]
                else:
                    net = EegptAffectModel(base_eegpt, unfreeze_top_frac=unfreeze_frac, multimodal=multimodal).to(device)
                    bb_p = [q for q in net.eegpt.parameters() if q.requires_grad]
                    bb_ids = {id(q) for q in bb_p}
                    hd_p = [q for q in net.parameters() if q.requires_grad and id(q) not in bb_ids]
                    pg = [{"params": bb_p, "lr": lr_bb, "weight_decay": 3e-2}, {"params": hd_p, "lr": 8e-4, "weight_decay": 3e-2}]

                n_trainable = count_parameters(net, trainable_only=True)
                opt = torch.optim.AdamW(pg)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                pos_rate = float(np.clip(ys_tr.mean(), 0.05, 0.95))
                pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device)

                rng = np.random.default_rng(fseed + 31)
                best_val = float("inf")
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

                def _forward_idx(
                    it: torch.Tensor,
                    m_net: nn.Module = net,
                    cached: bool = use_cached_z,
                    use_mm: bool = multimodal,
                ) -> dict[str, torch.Tensor]:
                    b_in = (
                        (
                            body_gpu["ecg"].index_select(0, it).float(),
                            body_gpu["eda"].index_select(0, it).float(),
                            body_gpu["resp"].index_select(0, it).float(),
                            body_gpu["valid_body"].index_select(0, it),
                        )
                        if use_mm
                        else None
                    )
                    if cached:
                        return m_net(z_frozen.index_select(0, it), b_in)
                    return m_net(x_e4.index_select(0, it).float(), x_l4.index_select(0, it).float(), b_in)

                for _ in range(epochs):
                    net.train()
                    batches = sample_person_grouped_batches(tr_sub, pc_tr, rng, people_per_batch=16, trials_per_person=4)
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
                            ov = _forward_idx(it)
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
                        torch.nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad], 1.5)
                        opt.step()
                    sched.step()

                    net.eval()
                    vls = []
                    with torch.inference_mode():
                        for s in range(0, len(val_sub), 64):
                            sl = slice(s, min(len(val_sub), s + 64))
                            it = torch.as_tensor(val_sub[sl], dtype=torch.long, device=device)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                ov = _forward_idx(it)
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
                            ov = _forward_idx(it)
                        vv.append(ov["valence"].float().cpu().numpy())
                        va.append(ov["arousal"].float().cpu().numpy())
                sd_v = max(float(np.std(np.concatenate(vv))) if vv else 1.0, 1e-6)
                sd_a = max(float(np.std(np.concatenate(va))) if va else 1.0, 1e-6)

                with torch.inference_mode():
                    for s in range(0, len(ev_idx), 64):
                        ch = ev_idx[s : s + 64]
                        it = torch.as_tensor(ch, dtype=torch.long, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            oe = _forward_idx(it)
                        ps_c = oe["stress"].float().cpu().numpy()
                        pv_c = oe["valence"].float().cpu().numpy()
                        pa_c = oe["arousal"].float().cpu().numpy()
                        oof_s[ch] = ps_c
                        oof_v[ch] = pv_c
                        oof_a[ch] = pa_c
                        oof_va[ch] = (pa_c / sd_a - pv_c / sd_v).astype(np.float32)

                del net, opt, sched, best_state
                torch.cuda.empty_cache()

        elapsed = round(time.perf_counter() - t_v, 2)
        summary, pp_va = _summarize_oof(dev_df, oof_s, oof_va, oof_v, oof_a, ref_pp=ref_pp)
        if ref_pp is None:
            ref_pp = pp_va
        summary.update(
            {
                "n_trainable_params": n_trainable,
                "unfreeze_top_frac": unfreeze_frac,
                "multimodal": multimodal,
                "gpu_seconds": elapsed,
            }
        )
        report["models"][vname] = summary
        _ckpt()
        print(
            f"  DONE {vname}: va_auc={summary['stress_va']['stress']['auc']} "
            f"dir_auc={summary['stress_direct']['stress']['auc']} "
            f"f1={summary['stress_va']['macro_f1_calibrated']} params={n_trainable:,} ({elapsed}s)",
            flush=True,
        )

    print(f"GPU Job A2 COMPLETE in {report['total_elapsed_seconds']}s!", flush=True)
