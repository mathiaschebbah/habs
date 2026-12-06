"""Stage the canonical aligned HABS trial metadata grid for GPU deep-learning jobs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from habs_hack.store import BlobStore

from habs_stress.protocol import assign_splits


def main(destination: Path) -> None:
    """Download trials.parquet + timecourse.parquet and attach canonical splits + emotion labels."""
    team = os.environ["HABS_KEY"]
    container = BlobStore(os.environ["HABS_STORAGE"]).service.get_container_client(team)
    tmp = Path(os.environ["RUNNER_TEMP"])
    for suffix, name in (
        ("20261119T195319-d95b8d", "trials"),
        ("20261119T230123-4e5f45", "timecourse"),
    ):
        local = tmp / f"{name}.parquet"
        blob = container.get_blob_client(f"out/{team}--{suffix}/features/{name}.parquet")
        with local.open("wb") as f:
            blob.download_blob().readinto(f)
    base = pd.read_parquet(tmp / "trials.parquet")
    tc = pd.read_parquet(tmp / "timecourse.parquet")
    tc_cols = [c for c in ("trial_id", "self_reported_emotion_1", "final_emotion_label") if c in tc.columns]
    base = base.merge(tc[tc_cols], on="trial_id", how="left", validate="1:1")
    keep = [
        c
        for c in (
            "trial_id",
            "participant_id",
            "recorded_day",
            "start_marker",
            "event_order",
            "recording",
            "onset_s",
            "video",
            "video_theme",
            "cohort",
            "rating_valence",
            "rating_arousal",
            "self_reported_emotion_1",
            "final_emotion_label",
        )
        if c in base.columns
    ]
    table = assign_splits(base[keep])
    if "start_marker" not in table.columns:
        raise ValueError("trials.parquet must contain start_marker for physical_id matching")
    if "self_reported_emotion_1" not in table.columns:
        raise ValueError("timecourse.parquet must contain self_reported_emotion_1")
    dev = table.loc[table["split"] == "dev"]
    if (len(dev), dev["participant_id"].nunique(), dev["theme"].nunique()) != (12693, 228, 66):
        raise ValueError(
            f"Unexpected dev split counts: {(len(dev), dev['participant_id'].nunique(), dev['theme'].nunique())}"
        )
    table.to_parquet(destination, index=False)
    print(
        f"Staged {len(table)} total trials ({len(dev)} dev, "
        f"{table['self_reported_emotion_1'].notna().sum()} with emotion_1) -> {destination}",
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
