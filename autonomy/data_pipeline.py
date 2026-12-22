"""Clean and explore every NGSIM location while preserving real trajectories."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from split_source import CACHE, EXPECTED, split_source


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "processed" / "full"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "full"
HIGHWAYS = {"i-80": range(1, 7), "us-101": range(1, 6)}
LOCATIONS = list(EXPECTED)
KEY = ["Vehicle_ID", "Global_Time", "Frame_ID"]
FEET_TO_METRES = 0.3048
CITY_COLUMNS = ["O_Zone", "D_Zone", "Int_ID", "Section_ID", "Direction", "Movement"]
UNIT_COLUMNS = {
    "Local_X": "Local_X_m", "Local_Y": "Local_Y_m",
    "Global_X": "Global_X_m", "Global_Y": "Global_Y_m",
    "v_length": "v_length_m", "v_Width": "v_Width_m",
    "v_Vel": "v_Vel_mps", "v_Acc": "v_Acc_mps2", "Space_Headway": "Space_Headway_m",
}


def clean_location(location, track_offset, segment_offset):
    df = pd.read_parquet(CACHE / f"{location}.parquet")
    raw_rows = len(df)
    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates(ignore_index=True)
    conflicts = df.duplicated(subset=KEY, keep=False)
    conflict_rows = int(conflicts.sum())
    df = df.loc[~conflicts].copy()

    required = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time", "Local_X", "Local_Y", "Global_X", "Global_Y",
                "v_length", "v_Width", "v_Class", "v_Vel", "v_Acc", "Lane_ID", "Preceding", "Following"]
    invalid = df[required].isna().any(axis=1)
    for column in required:
        invalid |= ~np.isfinite(df[column])
    invalid |= (df["Vehicle_ID"] <= 0) | (df["Frame_ID"] <= 0) | (df["Global_Time"] <= 0)
    invalid |= (df["Total_Frames"] <= 0) | (df["v_length"] <= 0) | (df["v_Width"] <= 0) | (df["v_Vel"] < 0)
    invalid |= ~df["v_Class"].isin([1, 2, 3]) | df["Lane_ID"].lt(0)
    invalid |= df["Preceding"].lt(0) | df["Following"].lt(0)
    invalid_rows = int(invalid.sum())
    df = df.loc[~invalid].copy()

    has_leader = df["Preceding"].ne(0) & df["Preceding"].ne(df["Vehicle_ID"])
    has_follower = df["Following"].ne(0) & df["Following"].ne(df["Vehicle_ID"])
    special_time = df["Time_Headway"].eq(9999.99)
    df["Has_Preceding"] = has_leader.astype("int8")
    df["Has_Following"] = has_follower.astype("int8")
    df["Time_Headway_Sentinel"] = special_time.astype("int8")
    invalid_gap = ~has_leader | ~np.isfinite(df["Space_Headway"]) | df["Space_Headway"].le(0)
    invalid_time = ~has_leader | ~np.isfinite(df["Time_Headway"]) | df["Time_Headway"].le(0) | special_time | df["v_Vel"].eq(0)
    df.loc[invalid_gap, "Space_Headway"] = np.nan
    df.loc[invalid_time, "Time_Headway"] = np.nan

    df.rename(columns={**UNIT_COLUMNS, "Global_Time": "Global_Time_ms", "Time_Headway": "Time_Headway_s"}, inplace=True)
    for name in UNIT_COLUMNS.values():
        df[name] *= FEET_TO_METRES

    df["Recording_Start_ms"] = df["Global_Time_ms"] - 100 * df["Frame_ID"]
    origins = sorted(df["Recording_Start_ms"].unique())
    origin_map = {origin: i + 1 for i, origin in enumerate(origins)}
    df["Recording_ID"] = df["Recording_Start_ms"].map(origin_map).astype("int16")
    df.sort_values(["Recording_ID", "Vehicle_ID", "Global_Time_ms", "Frame_ID"], kind="stable", inplace=True, ignore_index=True)
    same_track = df["Recording_ID"].eq(df["Recording_ID"].shift()) & df["Vehicle_ID"].eq(df["Vehicle_ID"].shift())
    contiguous = same_track & df["Global_Time_ms"].diff().eq(100) & df["Frame_ID"].diff().eq(1)
    df["Track_ID"] = ((~same_track).cumsum() + track_offset).astype("int32")
    df["Segment_ID"] = ((~contiguous).cumsum() + segment_offset).astype("int32")
    df["Road_Type"] = "highway" if location in HIGHWAYS else "urban"
    for column in ["Vehicle_ID", "Frame_ID", "Total_Frames", "Lane_ID", "Preceding", "Following"]:
        df[column] = df[column].astype("int32")
    df["v_Class"] = df["v_Class"].astype("int8")
    if location in HIGHWAYS:
        df["Main_Lane"] = df["Lane_ID"].isin(HIGHWAYS[location]).astype("int8")
    else:
        df["Main_Lane"] = np.zeros(len(df), dtype=np.int8)

    assert len(df) == raw_rows - exact_duplicates - conflict_rows - invalid_rows
    assert not df.duplicated(["Vehicle_ID", "Global_Time_ms", "Frame_ID"]).any()
    segment_same = df["Segment_ID"].eq(df["Segment_ID"].shift())
    assert df["Global_Time_ms"].diff().loc[segment_same].eq(100).all()
    assert df["Frame_ID"].diff().loc[segment_same].eq(1).all()
    assert df["v_Vel_mps"].ge(0).all()
    assert df.loc[df["Has_Preceding"].eq(0), ["Space_Headway_m", "Time_Headway_s"]].isna().all().all()

    speed = df["v_Vel_mps"] * 3.6
    quartiles = speed.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist()
    tracks = int(df["Track_ID"].nunique())
    segments = int(df["Segment_ID"].nunique())
    summary = {
        "location": location, "road_type": "highway" if location in HIGHWAYS else "urban",
        "raw_rows": raw_rows, "exact_duplicates": exact_duplicates, "conflicting_rows": conflict_rows,
        "invalid_rows": invalid_rows, "clean_rows": len(df), "recordings": len(origins), "tracks": tracks,
        "segments": segments, "time_gaps": int((same_track & ~contiguous).sum()),
        "main_lane_rows": int(df["Main_Lane"].sum()), "mean_speed_kmh": float(speed.mean()),
        "median_speed_kmh": float(quartiles[2]), "stopped_percent": float((speed <= 1.8).mean() * 100),
        "missing_gap": int(df["Space_Headway_m"].isna().sum()),
        "missing_headway": int(df["Time_Headway_s"].isna().sum()),
        "sentinel_headway": int(special_time.sum()), "speed_quantiles": quartiles,
    }
    movement_counts = {str(int(key)): int(value) for key, value in df["Movement"].value_counts().items()}
    summary["movement_rows"] = movement_counts
    path = CLEAN_DIR / f"{location}.parquet"
    temp = path.with_suffix(".tmp.parquet")
    df.to_parquet(temp, engine="pyarrow", compression="zstd", index=False)
    temp.replace(path)
    return summary, track_offset + tracks, segment_offset + segments


def plot_eda(summaries):
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    names = [s["location"].upper() for s in summaries]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].bar(x - 0.18, [s["raw_rows"] / 1e6 for s in summaries], width=0.36, label="Ham", color="#AAB9C5")
    axes[0].bar(x + 0.18, [s["clean_rows"] / 1e6 for s in summaries], width=0.36, label="Temiz", color="#267E85")
    axes[0].set(xticks=x, xticklabels=names, ylabel="Milyon ölçüm", title="Dört bölgede veri temizleme")
    axes[0].legend()
    bars = axes[1].bar(names, [s["tracks"] for s in summaries], color="#356C91")
    axes[1].bar_label(bars, padding=3)
    axes[1].set(title="Araç yörüngeleri", ylabel="Yörünge sayısı")
    axes[1].set_ylim(0, max(s["tracks"] for s in summaries) * 1.16)
    fig.savefig(FIGURES / "01_veri_kapsami.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    box_stats = []
    for name, s in zip(names, summaries):
        q05, q25, q50, q75, q95 = s["speed_quantiles"]
        box_stats.append({"label": name, "med": q50, "q1": q25, "q3": q75, "whislo": q05, "whishi": q95, "fliers": []})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    artists = axes[0].bxp(box_stats, showfliers=False, patch_artist=True)
    for box in artists["boxes"]:
        box.set(facecolor="#A9D8D6", edgecolor="#267E85")
    axes[0].set(title="Hız dağılımı (P5–P95 bıyıkları)", ylabel="Hız (km/saat)")
    bars = axes[1].bar(names, [s["stopped_percent"] for s in summaries], color="#DA803E")
    axes[1].bar_label(bars, fmt="%.1f%%", padding=3)
    axes[1].set(title="Durmuş veya çok yavaş ölçümler", ylabel="Ölçüm oranı (%)")
    axes[1].set_ylim(0, max(s["stopped_percent"] for s in summaries) * 1.2)
    fig.savefig(FIGURES / "02_hiz_durma.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    urban = [s for s in summaries if s["road_type"] == "urban"]
    columns = ("1", "2", "3")
    colors = ("#356C91", "#267E85", "#DA803E")
    for i, (column, title) in enumerate(zip(columns, ("Düz", "Sola dönüş", "Sağa dönüş"))):
        counts = [s["movement_rows"].get(column, 0) / 1e3 for s in urban]
        ax.bar(np.arange(len(urban)) + (i - 1) * 0.23, counts, width=0.22, label=title, color=colors[i])
    ax.set(xticks=range(len(urban)), xticklabels=[s["location"].upper() for s in urban],
           ylabel="Bin ölçüm", title="Şehir içi hareket etiketleri (satır sayısı)")
    ax.legend()
    fig.savefig(FIGURES / "03_sehir_ici_hareketler.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run(force=False):
    split_source()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "data_summary.json"
    if not force and summary_path.is_file() and all((CLEAN_DIR / f"{location}.parquet").is_file() for location in LOCATIONS):
        with summary_path.open(encoding="utf-8") as file:
            return json.load(file)

    summaries, track_offset, segment_offset = [], 0, 0
    for location in LOCATIONS:
        record, track_offset, segment_offset = clean_location(location, track_offset, segment_offset)
        summaries.append(record)
        print(f"{location}: {record['raw_rows']:,} → {record['clean_rows']:,} | duplicates={record['exact_duplicates']:,} | tracks={record['tracks']:,}", flush=True)
    total = {"locations": summaries, "raw_rows": sum(s["raw_rows"] for s in summaries),
             "clean_rows": sum(s["clean_rows"] for s in summaries), "tracks": track_offset, "segments": segment_offset}
    summary_path.write_text(json.dumps(total, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{key: value for key, value in s.items() if key not in ("speed_quantiles", "movement_rows")} for s in summaries]).to_csv(
        RESULTS / "data_summary.csv", index=False, encoding="utf-8-sig")
    plot_eda(summaries)
    print(f"Full cleaning complete: {total['raw_rows']:,} → {total['clean_rows']:,} rows, {track_offset:,} trajectories.", flush=True)
    return total


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(force=args.force)
