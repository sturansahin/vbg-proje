"""Create leakage-resistant, matched 10/5/2 Hz examples from all four locations."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, FREQUENCIES, window_features
from data_pipeline import CLEAN_DIR, HIGHWAYS, LOCATIONS, RESULTS, run as prepare_data


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "learning"
TASKS = ("lane", "turn", "stop", "speed")
LABEL_NAMES = {
    "lane": {0: "Şeridi koru", 1: "Sola şerit değiştir", 2: "Sağa şerit değiştir"},
    "turn": {0: "Düz ilerle", 1: "Sola dön", 2: "Sağa dön"},
    "stop": {0: "Hareketi sürdür", 1: "Durma bekleniyor"},
}
COLUMNS = ["Location", "Recording_ID", "Track_ID", "Segment_ID", "Vehicle_ID", "Frame_ID", "Global_Time_ms",
           "Lane_ID", "Main_Lane", "Int_ID", "Movement", "Global_X_m", "Global_Y_m", "v_Vel_mps", "v_Acc_mps2",
           "Space_Headway_m", "Has_Preceding", "v_length_m", "v_Width_m"]


def available_anchors(df):
    segments = df["Segment_ID"].to_numpy()
    frames = df["Frame_ID"].to_numpy()
    anchors = np.flatnonzero(frames % 10 == 0)
    anchors = anchors[(anchors >= 30) & (anchors + 10 < len(df))]
    return anchors[(segments[anchors] == segments[anchors - 30]) & (segments[anchors] == segments[anchors + 10])]


def lane_events(df):
    segments = df["Segment_ID"].to_numpy()
    lanes = df["Lane_ID"].to_numpy()
    main = df["Main_Lane"].to_numpy().astype(bool)
    run_start = np.r_[True, (segments[1:] != segments[:-1]) | (lanes[1:] != lanes[:-1])]
    starts = np.flatnonzero(run_start)
    counts = np.diff(np.r_[starts, len(df)])
    delta = lanes[starts[1:]] - lanes[starts[:-1]]
    valid = ((segments[starts[1:]] == segments[starts[:-1]]) & (np.abs(delta) == 1) &
             main[starts[1:]] & main[starts[:-1]] & (counts[1:] >= 10) & (counts[:-1] >= 10))
    return starts[1:][valid], np.where(delta[valid] < 0, 1, 2).astype(np.int8)


def turn_events(df):
    segments = df["Segment_ID"].to_numpy()
    intersections = df["Int_ID"].fillna(0).to_numpy()
    movements = df["Movement"].to_numpy()
    entered = np.flatnonzero((intersections[1:] > 0) & (intersections[:-1] == 0) & (segments[1:] == segments[:-1])) + 1
    entered = entered[entered >= 40]
    entered = entered[(segments[entered] == segments[entered - 40]) & np.isin(movements[entered], [1, 2, 3])]
    return entered, (movements[entered] - 1).astype(np.int8)


def rows_for_task(location, task, df, anchors, labels):
    return pd.DataFrame({"task": task, "location": location, "row": anchors.astype(np.int32),
                         "track": df["Track_ID"].to_numpy()[anchors], "label": labels})


def collect_anchors():
    all_rows, splits, event_stats = [], [], []
    rng = np.random.default_rng(42)
    for location in LOCATIONS:
        df = pd.read_parquet(CLEAN_DIR / f"{location}.parquet", columns=COLUMNS)
        anchors = available_anchors(df)
        tracks = df["Track_ID"].unique().copy()
        rng.shuffle(tracks)
        boundaries = (int(len(tracks) * 0.64), int(len(tracks) * 0.80))
        split_labels = np.repeat(["train", "validation", "test"], [boundaries[0], boundaries[1] - boundaries[0], len(tracks) - boundaries[1]])
        splits.append(pd.DataFrame({"track": tracks, "split": split_labels}))
        speeds = df["v_Vel_mps"].to_numpy()

        moving = anchors[speeds[anchors] > 0.5]
        stopped_prefix = np.r_[0, np.cumsum(speeds <= 0.5)]
        imminent_stop = (stopped_prefix[moving + 11] - stopped_prefix[moving + 1] > 0).astype(np.int8)
        all_rows.append(rows_for_task(location, "stop", df, moving, imminent_stop))
        all_rows.append(rows_for_task(location, "speed", df, anchors, speeds[anchors + 10]))

        if location in HIGHWAYS:
            invalid_prefix = np.r_[0, np.cumsum(df["Main_Lane"].to_numpy() == 0)]
            lane_anchors = anchors[(invalid_prefix[anchors + 11] - invalid_prefix[anchors - 30]) == 0]
            events, direction = lane_events(df)
            index = np.searchsorted(events, lane_anchors, side="right")
            candidates = index < len(events)
            labels = np.zeros(len(lane_anchors), dtype=np.int8)
            if len(events):
                positions = np.flatnonzero(candidates)
                positions = positions[events[index[positions]] <= lane_anchors[positions] + 10]
                labels[positions] = direction[index[positions]]
            all_rows.append(rows_for_task(location, "lane", df, lane_anchors, labels))
            event_stats.append({"location": location, "task": "lane", "left_events": int((direction == 1).sum()),
                                "right_events": int((direction == 2).sum()), "all_events": len(events)})
        else:
            entered, movement = turn_events(df)
            all_rows.append(rows_for_task(location, "turn", df, entered - 10, movement))
            event_stats.append({"location": location, "task": "turn", "straight_events": int((movement == 0).sum()),
                                "left_events": int((movement == 1).sum()), "right_events": int((movement == 2).sum()), "all_events": len(entered)})

        print(f"{location}: {len(anchors):,} valid 1-second-grid anchors, {len(tracks):,} groups", flush=True)
    meta = pd.concat(all_rows, ignore_index=True)
    track_splits = pd.concat(splits, ignore_index=True)
    assert not track_splits["track"].duplicated().any()
    meta = meta.merge(track_splits, on="track", validate="many_to_one")
    assert meta["split"].notna().all()
    return meta, event_stats


def select_examples(meta):
    """Cap the per-location class count for practical KNN comparisons, after grouping."""
    rng = np.random.default_rng(2026)
    selected = []
    for (task, location, split), group in meta.groupby(["task", "location", "split"], sort=True):
        if task == "speed":
            subsets = [group]
            cap = 4000 if split == "train" else 1500
        else:
            subsets = [x for _, x in group.groupby("label")]
            cap = 2500 if split == "train" else 1000
        for subset in subsets:
            indices = rng.choice(subset.index.to_numpy(), size=min(len(subset), cap), replace=False)
            selected.append(meta.loc[indices])
    return pd.concat(selected, ignore_index=True).sort_values(["task", "location", "row"]).reset_index(drop=True)


def feature_arrays(df, anchors, frequency):
    offsets = np.arange(-30, 1, 10 // frequency)
    result = np.empty((len(anchors), len(FEATURE_NAMES)), dtype=np.float32)
    positions = df[["Global_X_m", "Global_Y_m"]].to_numpy()
    speed = df["v_Vel_mps"].to_numpy()
    accel = df["v_Acc_mps2"].to_numpy()
    gap = df["Space_Headway_m"].to_numpy()
    leader = df["Has_Preceding"].to_numpy()
    length = df["v_length_m"].to_numpy()
    width = df["v_Width_m"].to_numpy()
    for start in range(0, len(anchors), 10_000):
        rows = anchors[start:start + 10_000]
        indices = rows[:, None] + offsets
        result[start:start + len(rows)] = window_features(positions[indices], speed[indices], accel[indices], gap[indices],
                                                          leader[indices], length[rows], width[rows], frequency)
    return result


def replay_samples(meta):
    requests = [
        ("i-80", "lane", 1, "Otoyol · sola geçiş"),
        ("us-101", "lane", 2, "Otoyol · sağa geçiş"),
        ("i-80", "lane", 0, "Otoyol · şeritte kalma"),
        ("lankershim", "turn", 1, "Kavşak · sola dönüş"),
        ("peachtree", "turn", 2, "Kavşak · sağa dönüş"),
        ("lankershim", "turn", 0, "Kavşak · düz ilerleme"),
        ("peachtree", "stop", 1, "Şehir içi · durma"),
    ]
    scenarios = []
    for location in LOCATIONS:
        items = [entry for entry in requests if entry[0] == location]
        df = pd.read_parquet(CLEAN_DIR / f"{location}.parquet", columns=COLUMNS)
        for _, task, label, title in items:
            candidates = meta.loc[(meta["location"] == location) & (meta["task"] == task) & (meta["label"] == label) & (meta["split"] == "test")]
            if candidates.empty:
                continue
            # Prefer a clip with at least two seconds after the forecast anchor.
            row_numbers = candidates["row"].to_numpy()
            segments = df["Segment_ID"].to_numpy()
            room = row_numbers + 20 < len(df)
            extended = row_numbers[room]
            extended = extended[segments[extended] == segments[extended + 20]]
            anchor = int(extended[len(extended) // 2] if len(extended) else row_numbers[0])
            end = min(anchor + 40, len(df) - 1)
            while segments[end] != segments[anchor]:
                end -= 1
            clip = df.iloc[anchor - 30:end + 1]
            first_x, first_y = float(clip.iloc[0]["Global_X_m"]), float(clip.iloc[0]["Global_Y_m"])
            records = []
            for row in clip.itertuples(index=False):
                records.append({"x": round(row.Global_X_m - first_x, 4), "y": round(row.Global_Y_m - first_y, 4),
                                "speed": round(row.v_Vel_mps, 4), "acceleration": round(row.v_Acc_mps2, 4),
                                "has_leader": bool(row.Has_Preceding), "gap": round(row.Space_Headway_m, 3) if np.isfinite(row.Space_Headway_m) else None,
                                "length": round(row.v_length_m, 3), "width": round(row.v_Width_m, 3),
                                "lane": int(row.Lane_ID), "intersection": int(row.Int_ID) if np.isfinite(row.Int_ID) else 0})
            scenarios.append({"id": f"{location}-{task}-{label}", "title": title, "location": location, "task": task,
                              "label": int(label), "actual": LABEL_NAMES[task][label], "anchor": 30,
                              "track": int(clip.iloc[0]["Track_ID"]), "records": records})
    (RESULTS / "replay_scenarios.json").write_text(json.dumps(scenarios, ensure_ascii=False), encoding="utf-8")
    return scenarios


def run(force=False):
    prepare_data()
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    summary_file = RESULTS / "learning_summary.json"
    if not force and summary_file.is_file() and all((CACHE / f"{task}.npz").is_file() for task in TASKS):
        return json.loads(summary_file.read_text(encoding="utf-8"))
    meta, event_stats = collect_anchors()
    selected = select_examples(meta)
    meta.to_parquet(CACHE / "all_anchors.parquet", index=False, compression="zstd")

    natural_counts = (meta.loc[meta["task"] != "speed"].groupby(["task", "location", "label"]).size()
                      .rename("count").reset_index().to_dict("records"))
    selected_counts = (selected.loc[selected["task"] != "speed"].groupby(["task", "split", "location", "label"]).size()
                       .rename("count").reset_index().to_dict("records"))
    task_data = {}
    for task in TASKS:
        table = selected.loc[selected["task"] == task].reset_index(drop=True)
        assert table.groupby("track")["split"].nunique().le(1).all()
        if task != "speed":
            assert set(table["label"].astype(int)) == set(LABEL_NAMES[task])
            for split in ("train", "validation", "test"):
                assert set(table.loc[table["split"].eq(split), "label"].astype(int)) == set(LABEL_NAMES[task])
        task_data[task] = (table, {frequency: np.empty((len(table), len(FEATURE_NAMES)), dtype=np.float32) for frequency in FREQUENCIES})

    for location in LOCATIONS:
        df = pd.read_parquet(CLEAN_DIR / f"{location}.parquet", columns=COLUMNS)
        for task, (meta_task, features) in task_data.items():
            indices = np.flatnonzero(meta_task["location"].eq(location).to_numpy())
            if not len(indices):
                continue
            anchors = meta_task.iloc[indices]["row"].to_numpy(dtype=np.int64)
            for frequency in FREQUENCIES:
                features[frequency][indices] = feature_arrays(df, anchors, frequency)
        print(f"{location}: matched history features created", flush=True)

    task_summary = {}
    for task, (table, features) in task_data.items():
        y = table["label"].to_numpy(dtype=np.float32 if task == "speed" else np.int8)
        split = table["split"].map({"train": 0, "validation": 1, "test": 2}).to_numpy(dtype=np.int8)
        arrays = {f"X_{frequency}": features[frequency] for frequency in FREQUENCIES}
        np.savez_compressed(CACHE / f"{task}.npz", **arrays, y=y, split=split, track=table["track"].to_numpy(),
                            location=table["location"].to_numpy(dtype=str), features=np.array(FEATURE_NAMES))
        task_summary[task] = {"eligible": int((meta["task"] == task).sum()), "selected": len(table),
                              "split_counts": table["split"].value_counts().to_dict(), "locations": sorted(table["location"].unique().tolist())}
        print(f"{task}: {task_summary[task]}", flush=True)

    scenarios = replay_samples(meta)
    summary = {"tasks": task_summary, "events": event_stats, "natural_class_counts": natural_counts,
               "selected_class_counts": selected_counts, "features": FEATURE_NAMES, "scenarios": len(scenarios),
               "history_seconds": 3, "horizon_seconds": 1, "frequencies": list(FREQUENCIES)}
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Datasets ready. Real replay scenarios: {len(scenarios)}", flush=True)
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(force=args.force)
