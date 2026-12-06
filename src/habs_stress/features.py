"""Shared feature assembly, zero-leakage preprocessing, and HABS table loading."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

STUDY09_BASE_SALT = "habs-ssl-2026-11-24-b"
DRAWS = 2000
MIN_EACH = 3
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
REGIONS = ("frontal", "left_temporal", "right_temporal", "central", "parietal", "occipital")


def hash_buckets(keys: pd.Series | np.ndarray, salt: str, k: int) -> np.ndarray:
    """Deterministic SHA-256 bucket assignment into ``0..k-1``."""
    return np.array(
        [int(hashlib.sha256(f"{salt}|{str(key)}".encode()).hexdigest(), 16) % k for key in keys],
        dtype=int,
    )


def assign_splits(table: pd.DataFrame, salt: str = STUDY09_BASE_SALT) -> pd.DataFrame:
    """Assign deterministic person x theme splits and 3x3 cross-validation folds."""
    theme = table["video_theme"].astype("string")
    stem = table["video"].astype(str).str.replace(r"_\d+(\.\w+)?$", "", regex=True)
    out = table.assign(theme=theme.fillna(stem).astype(str))
    people = out["participant_id"].astype(str)
    p5 = hash_buckets(people, f"{salt}|people", 5)
    t5 = hash_buckets(out["theme"], f"{salt}|themes", 5)
    split = np.where(p5 == 0, np.where(t5 == 0, "test_new_both", "test_new_person"), "dev")
    split = np.where((p5 != 0) & (t5 == 0), "test_new_video", split)
    return out.assign(
        split=split,
        person_fold=hash_buckets(people, f"{salt}|people-cv", 3),
        theme_fold=hash_buckets(out["theme"], f"{salt}|themes-cv", 3),
    )


def stress_label(frame: pd.DataFrame) -> pd.Series:
    """Primary acute stress target: valence <= 4 and arousal >= 6."""
    return (frame["rating_valence"] <= 4) & (frame["rating_arousal"] >= 6)


def stress_contrasts(frame: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Primary stress target plus four prespecified specificity contrasts."""
    v, a = frame["rating_valence"], frame["rating_arousal"]
    s = (v <= 4) & (a >= 6)
    return {
        "stress": (s, ~s),
        "strict": ((v <= 3) & (a >= 7), ~((v <= 3) & (a >= 7))),
        "vs_excitement": (s, (v >= 6) & (a >= 6)),
        "vs_calm_negative": (s, (v <= 4) & (a <= 4)),
        "vs_relaxed": (s, (v >= 6) & (a <= 4)),
    }


def build_s07_feature_df(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the 4-phase multimodal feature table (284 strictly intra-clip + 164 post cols)."""
    cols: dict[str, pd.Series] = {}

    def _add_phase_group(prefix: str, names: tuple[str, ...]) -> None:
        for nm in names:
            ref = frame[f"{prefix}_{nm}_ref"]
            early = frame[f"{prefix}_{nm}_early"]
            late = frame[f"{prefix}_{nm}_late"]
            post = frame[f"{prefix}_{nm}_post"]
            cols[f"{prefix}_{nm}_e_chg"] = early - ref
            cols[f"{prefix}_{nm}_l_chg"] = late - ref
            cols[f"{prefix}_{nm}_p_chg"] = post - ref
            cols[f"{prefix}_{nm}_d_l_e"] = late - early
            cols[f"{prefix}_{nm}_d_p_l"] = post - late

    _add_phase_group("ecg", ("hr", "rr"))
    _add_phase_group("sc", ("mean", "rise", "slope"))
    _add_phase_group("resp", ("amp", "rate", "slope"))

    for r in REGIONS:
        for b in BANDS:
            ref = frame[f"eeg_ep_ref_{r}_{b}"]
            e = frame[f"eeg_ep_early_{r}_{b}"]
            l_ = frame[f"eeg_ep_late_{r}_{b}"]
            p_ = frame[f"eeg_ep_post_{r}_{b}"]
            cols[f"eeg_{r}_{b}_e_chg"] = e - ref
            cols[f"eeg_{r}_{b}_l_chg"] = l_ - ref
            cols[f"eeg_{r}_{b}_p_chg"] = p_ - ref
            cols[f"eeg_{r}_{b}_d_l_e"] = l_ - e
            cols[f"eeg_{r}_{b}_d_p_l"] = p_ - l_

    _add_phase_group(
        "ecg",
        ("pr_pk", "pr_on", "pr_seg", "qrs", "qt", "qtc_baz", "qtc_frid", "rt_pk", "t_amp"),
    )
    for m in ("pr_pk", "pr_on", "pr_seg", "qrs", "qt", "qtc_baz", "rt_pk", "t_amp"):
        cols[f"ecg_{m}_vid_chg"] = frame[f"ecg_{m}_vid"] - frame[f"ecg_{m}_ref"]

    for fam in ("sp_std", "sp_iqr", "sp_ent", "reg_std", "ap_grad", "faa", "temp_asym"):
        for b in BANDS:
            ref = frame[f"eeg_{fam}_ref_{b}"]
            e = frame[f"eeg_{fam}_early_{b}"]
            l_ = frame[f"eeg_{fam}_late_{b}"]
            p_ = frame[f"eeg_{fam}_post_{b}"]
            cols[f"eeg_{fam}_{b}_e_chg"] = e - ref
            cols[f"eeg_{fam}_{b}_l_chg"] = l_ - ref
            cols[f"eeg_{fam}_{b}_p_chg"] = p_ - ref
            cols[f"eeg_{fam}_{b}_d_l_e"] = l_ - e
            cols[f"eeg_{fam}_{b}_d_p_l"] = p_ - l_

    for b in BANDS:
        tref = frame[f"eeg_tvar_ref_{b}"]
        cols[f"eeg_tvar_e_{b}"] = frame[f"eeg_tvar_early_{b}"] - tref
        cols[f"eeg_tvar_l_{b}"] = frame[f"eeg_tvar_late_{b}"] - tref
        cols[f"eeg_tslope_e_{b}"] = frame[f"eeg_tslope_early_{b}"]
        cols[f"eeg_tslope_l_{b}"] = frame[f"eeg_tslope_late_{b}"]
        cols[f"eeg_maxjump_e_{b}"] = frame[f"eeg_maxjump_early_{b}"]
        cols[f"eeg_maxjump_l_{b}"] = frame[f"eeg_maxjump_late_{b}"]

    return pd.DataFrame(cols, index=frame.index)


def split_post_columns(columns: list[str]) -> tuple[list[str], list[str]]:
    """Separate strictly intra-clip features (<10 s) from post-clip [10, 12) s features."""
    post_cols = [
        c
        for c in columns
        if ("post" in c.lower()) or c.endswith("_p_chg") or c.endswith("_d_p_l")
    ]
    no_post_cols = [c for c in columns if c not in set(post_cols)]
    return no_post_cols, post_cols


def build_session_order_and_prev_trial(
    dev_df: pd.DataFrame,
    x_source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build within-session trial indices and strictly previous-trial unlabeled features."""
    n = len(dev_df)
    sess_keys = (
        ["participant_id", "recorded_day"]
        if "recorded_day" in dev_df.columns
        else ["participant_id"]
    )
    sort_cols = [c for c in ("event_order", "onset_s") if c in dev_df.columns]
    order_df = dev_df[[*sess_keys, *sort_cols]].copy()
    order_df["_pos"] = np.arange(n, dtype=int)
    order_df = order_df.sort_values([*sess_keys, *sort_cols, "_pos"], kind="mergesort")

    idx_raw = np.zeros(n, dtype=np.float32)
    idx_norm = np.zeros(n, dtype=np.float32)
    is_first = np.zeros(n, dtype=bool)
    x_prev = np.full(x_source.shape, np.nan, dtype=np.float32)

    for _, grp in order_df.groupby(sess_keys, sort=False):
        pos = grp["_pos"].to_numpy(int)
        m = len(pos)
        ranks = np.arange(m, dtype=np.float32)
        idx_raw[pos] = ranks
        idx_norm[pos] = ranks / max(1.0, float(m - 1))
        is_first[pos[0]] = True
        if m > 1:
            x_prev[pos[1:]] = x_source[pos[:-1]]

    return idx_raw, idx_norm, is_first, x_prev


def _preprocess_fit_transform(
    x_tr: np.ndarray, x_ev: np.ndarray, *, max_pca: int | None = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-isolated median imputation, standardization, and optional PCA."""
    x_tr_f = np.asarray(x_tr, dtype=np.float32)
    x_ev_f = np.asarray(x_ev, dtype=np.float32)
    valid_cols = np.isfinite(x_tr_f).any(axis=0)
    if not valid_cols.any():
        return np.zeros((len(x_tr_f), 1), dtype=np.float32), np.zeros(
            (len(x_ev_f), 1), dtype=np.float32
        )
    x_tr_f = x_tr_f[:, valid_cols].copy()
    x_ev_f = x_ev_f[:, valid_cols].copy()

    nan_tr = ~np.isfinite(x_tr_f)
    nan_ev = ~np.isfinite(x_ev_f)
    if nan_tr.any() or nan_ev.any():
        need = nan_tr.any(axis=0) | nan_ev.any(axis=0)
        cidx = np.where(need)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            meds = np.nanmedian(x_tr_f[:, cidx], axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0).astype(np.float32)
        rt, ct = np.where(nan_tr[:, cidx])
        if len(rt):
            x_tr_f[rt, cidx[ct]] = meds[ct]
        re, ce = np.where(nan_ev[:, cidx])
        if len(re):
            x_ev_f[re, cidx[ce]] = meds[ce]

    mu = x_tr_f.mean(axis=0, keepdims=True)
    sd = x_tr_f.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z_tr = (x_tr_f - mu) / sd
    z_ev = (x_ev_f - mu) / sd

    if max_pca is not None and z_tr.shape[1] > max_pca and z_tr.shape[0] > max_pca + 5:
        if z_tr.shape[1] >= 128:
            pca = PCA(
                n_components=max_pca,
                svd_solver="randomized",
                iterated_power=4,
                random_state=0,
            )
        else:
            pca = PCA(n_components=max_pca, svd_solver="full")
        z_tr = pca.fit_transform(z_tr).astype(np.float32)
        z_ev = pca.transform(z_ev).astype(np.float32)
    return z_tr, z_ev


def load_cached_tables(folder: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load and 1:1-merge cached HABS private Parquet tables."""
    table = pd.read_parquet(folder / "trials.parquet")
    if (folder / "body.parquet").is_file():
        body = pd.read_parquet(folder / "body.parquet")
        table = table.drop(columns=[c for c in body if c != "trial_id" and c in table])
        table = table.merge(body, on="trial_id", how="left", validate="1:1")
    for fname in ("timecourse.parquet", "rich.parquet", "study09_causal.parquet"):
        p = folder / fname
        if p.is_file():
            extra = pd.read_parquet(p)
            keep = ["trial_id"] + [c for c in extra.columns if c not in table.columns]
            table = table.merge(extra[keep], on="trial_id", how="left", validate="1:1")
    table = assign_splits(table, STUDY09_BASE_SALT)

    aux: dict[str, pd.DataFrame] = {}
    for key, fname in (
        ("reve_primary", "study09_reve_primary.parquet"),
        ("reve_extra", "study09_reve_extra.parquet"),
    ):
        p = folder / fname
        if p.is_file():
            df_x = pd.read_parquet(p)
            aux[key] = table[["trial_id"]].merge(df_x, on="trial_id", how="left", validate="1:1")
    return table, aux
