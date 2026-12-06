"""Contract tests for zero-leakage splits, public aggregates, and paper figure reproduction."""

from __future__ import annotations

import ast
import py_compile
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from habs_stress.features import (
    _preprocess_fit_transform,
    assign_splits,
    split_post_columns,
    stress_label,
)
from habs_stress.protocol import benjamini_hochberg, inner_blocked_folds, paired_person_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def test_zero_leakage_splits_and_inner_folds():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(40):
        for t in range(25):
            rows.append(
                {
                    "participant_id": f"P{p:03d}",
                    "video_theme": f"theme_{t:02d}",
                    "video": f"theme_{t:02d}_01.mp4",
                    "rating_valence": int(rng.integers(1, 10)),
                    "rating_arousal": int(rng.integers(1, 10)),
                }
            )
    df = assign_splits(pd.DataFrame(rows))
    dev = df[df["split"] == "dev"]
    new_both = df[df["split"] == "test_new_both"]
    assert set(dev["participant_id"]).isdisjoint(set(new_both["participant_id"]))
    assert set(dev["theme"]).isdisjoint(set(new_both["theme"]))

    pf, tf = inner_blocked_folds(dev, k=3, salt="test-salt")
    assert set(pf).issubset({0, 1, 2}) and set(tf).issubset({0, 1, 2})
    for p in range(3):
        for t in range(3):
            tr = (pf != p) & (tf != t)
            ev = (pf == p) & (tf == t)
            assert set(dev.loc[tr, "participant_id"]).isdisjoint(set(dev.loc[ev, "participant_id"]))
            assert set(dev.loc[tr, "theme"]).isdisjoint(set(dev.loc[ev, "theme"]))


def test_features_preprocessing_and_bootstrap():
    df = pd.DataFrame({"rating_valence": [2, 4, 5, 3], "rating_arousal": [7, 6, 8, 5]})
    assert stress_label(df).tolist() == [True, True, False, False]

    cols = ["sc_mean_e_chg", "sc_mean_l_chg", "sc_mean_p_chg", "sc_mean_d_p_l", "eeg_post_delta"]
    clean, post = split_post_columns(cols)
    assert clean == ["sc_mean_e_chg", "sc_mean_l_chg"]
    assert len(post) == 3

    x_tr = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]], dtype=np.float32)
    x_ev = np.array([[np.nan, 10.0], [2.0, np.nan]], dtype=np.float32)
    z_tr, z_ev = _preprocess_fit_transform(x_tr, x_ev, max_pca=None)
    assert np.isfinite(z_tr).all() and np.isfinite(z_ev).all()
    assert np.allclose(z_tr.mean(axis=0), 0.0, atol=1e-5)

    res = paired_person_bootstrap(np.array([0.6, 0.7, 0.65]), np.array([0.5, 0.55, 0.55]))
    assert res["n"] == 3 and res["mean"] > 0.09
    q = benjamini_hochberg([0.001, 0.04, 0.5])
    assert q[0] <= q[1] <= q[2] <= 1.0


def test_results_integrity_and_figure_reproduction(tmp_path: Path):
    sys.path.insert(0, str((ROOT / "scripts").resolve()))
    import build_figures

    data = build_figures.load_results(ROOT / "results")
    assert set(data) == {
        "chronology",
        "physiology",
        "tabular",
        "monitoring",
        "stack",
        "finetuning",
        "jepa",
    }

    # Verify headline final-paper metrics straight from committed JSON aggregates
    mf = data["stack"]["master_final_stack"]
    assert mf["base_models_dev"]["ridge_va_284"]["within_person_auc"]["mean"] == 0.5659
    winner = mf["meta_ensembles_dev"]["master_top_specialists_equal_z"]
    assert winner["within_person_auc"]["mean"] == 0.6059
    assert winner["paired_gains"]["ridge_va_284"]["delta"] == 0.0400

    splits = mf["locked_holdout_verification"]["splits"]
    assert splits["test_new_person"]["locked_winner"]["within_person_auc"]["mean"] == 0.5874
    assert splits["test_new_video"]["locked_winner"]["within_person_auc"]["mean"] == 0.6667
    assert splits["test_new_both"]["locked_winner"]["within_person_auc"]["mean"] == 0.5539

    jepa = data["jepa"]["architectures"]
    assert (
        round(
            jepa["physio_jepa_allpairs"]["unseen_people_replication"][
                "within_person_emotion_contrasts"
            ]["fear_minus_neutral"]["eeg->eda"]["excess_diff"]["mean"],
            4,
        )
        == 0.0464
    )
    assert (
        round(
            jepa["reve_multimodal_jepa_allpairs"]["unseen_people_replication"][
                "within_person_emotion_contrasts"
            ]["fear_minus_neutral"]["eeg->eda"]["excess_diff"]["mean"],
            4,
        )
        == 0.0498
    )

    # Regenerate all 4 JSON-backed figures into tmp_path
    out_paths = build_figures.generate_all(ROOT / "results", tmp_path)
    assert [p.name for p in out_paths] == [
        "fig1_chronology_ecg.pdf",
        "fig3_models_checks.pdf",
        "fig4_deep_multimodal_jepa.pdf",
        "fig5_sensors_latency.pdf",
    ]
    for p in out_paths:
        assert p.is_file() and p.stat().st_size > 10_000
        assert p.read_bytes().startswith(b"%PDF-")

    # All 5 figures referenced by submission_paper.tex exist on disk
    for fname in (
        "fig1_chronology_ecg.pdf",
        "fig2_tsne_emotions.pdf",
        "fig3_models_checks.pdf",
        "fig4_deep_multimodal_jepa.pdf",
        "fig5_sensors_latency.pdf",
    ):
        fig_path = ROOT / "paper" / "figures" / fname
        assert fig_path.is_file() and fig_path.stat().st_size > 10_000


def test_experiment_scripts_compile_and_have_no_legacy_imports():
    exp_files = sorted((ROOT / "experiments").glob("*.py"))
    assert len(exp_files) == 6
    for path in exp_files:
        py_compile.compile(str(path), doraise=True)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("tools"), f"Legacy import in {path}"
                assert node.module != "habs_stress.pub_revision", f"Legacy import in {path}"
