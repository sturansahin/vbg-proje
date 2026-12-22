"""Split the full NGSIM export into four lossless numeric Parquet caches."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "original_data" / "export.csv"
CACHE = ROOT / "data" / "cache" / "source"
EXPECTED = {"i-80": 4_566_387, "us-101": 4_802_933, "lankershim": 1_607_319, "peachtree": 873_887}
CITY_COLUMNS = ["O_Zone", "D_Zone", "Int_ID", "Section_ID", "Direction", "Movement"]
CORE_INTS = ["Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time", "v_Class", "Lane_ID", "Preceding", "Following"]
DTYPES = {**{name: "int64" for name in CORE_INTS}, **{name: "float64" for name in CITY_COLUMNS}, "Location": "str"}
KEY = ["Vehicle_ID", "Global_Time", "Frame_ID"]


def split_source(force=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    if not force and all((CACHE / f"{name}.parquet").is_file() for name in EXPECTED):
        counts = {name: pq.ParquetFile(CACHE / f"{name}.parquet").metadata.num_rows for name in EXPECTED}
        if counts == EXPECTED:
            print("All four source caches are already available.", flush=True)
            return
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Full NGSIM source missing: {SOURCE}")

    writers = {}
    counts = {name: 0 for name in EXPECTED}
    try:
        for index, chunk in enumerate(pd.read_csv(SOURCE, chunksize=400_000, thousands=",", dtype=DTYPES, low_memory=False), 1):
            for location, subset in chunk.groupby("Location", sort=False):
                if location not in EXPECTED:
                    raise ValueError(f"Unexpected location in source: {location}")
                table = pa.Table.from_pandas(subset, preserve_index=False)
                if location not in writers:
                    writers[location] = pq.ParquetWriter(CACHE / f"{location}.tmp.parquet", table.schema, compression="zstd")
                writers[location].write_table(table.cast(writers[location].schema))
                counts[location] += len(subset)
            if index % 5 == 0:
                print(f"Source rows scanned: {sum(counts.values()):,}", flush=True)
    finally:
        for writer in writers.values():
            writer.close()

    if counts != EXPECTED:
        raise ValueError(f"Full-file count mismatch: {counts}, expected {EXPECTED}")
    for location in EXPECTED:
        (CACHE / f"{location}.tmp.parquet").replace(CACHE / f"{location}.parquet")
    print(f"Source split complete: {counts}", flush=True)


def diagnose():
    for location in EXPECTED:
        df = pd.read_parquet(CACHE / f"{location}.parquet")
        print(f"\n{location}: {df.shape}", flush=True)
        print("Missing:", df.isna().sum().to_dict(), flush=True)
        duplicate_count = int(df.duplicated().sum())
        unique = df.drop_duplicates()
        conflicts = unique.duplicated(subset=KEY, keep=False)
        print("Exact duplicates:", duplicate_count, "Conflicting key rows:", int(conflicts.sum()), flush=True)
        origin = unique["Global_Time"] - 100 * unique["Frame_ID"]
        print("Recording origins:", origin.nunique(), origin.value_counts().head(10).to_dict(), flush=True)
        print("Lane counts:", unique["Lane_ID"].value_counts().sort_index().to_dict(), flush=True)
        print("Movement counts:", unique["Movement"].value_counts(dropna=False).to_dict(), flush=True)
        print("Intersection counts:", unique["Int_ID"].value_counts(dropna=False).head(15).to_dict(), flush=True)
        print("Speed range:", unique["v_Vel"].min(), unique["v_Vel"].max(), "Time range:", unique["Global_Time"].min(), unique["Global_Time"].max(), flush=True)
        if conflicts.any():
            print("Conflict example:", unique.loc[conflicts, KEY + ["Lane_ID", "Local_X", "Local_Y"]].head(4).to_dict("records"), flush=True)
        del df, unique, origin, conflicts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    split_source(force=args.force)
    if args.diagnose:
        diagnose()
