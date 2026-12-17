"""Offline DBSCAN exploration for recorded CTLRR-540 point clouds.

Each frame is clustered independently, and multi-radar recordings are kept
separate by source IP. Results are exploratory point groupings, not validated
object detections.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


ALIASES = {
    "x": ("x", "x_m", "pos_x", "raw_x"),
    "y": ("y", "y_m", "pos_y", "raw_y"),
    "z": ("z", "z_m", "pos_z", "raw_z"),
}
FRAME_ALIASES = ("capture_frame", "captureframe", "frame_id", "frameid", "frame")
SOURCE_ALIASES = ("source_ip", "sensor_id", "radar_id", "sensor")


def find_column(columns, names):
    return next((name for name in names if name in columns), None)


def parse_bool(values):
    normalized = values.astype(str).str.strip().str.lower()
    return normalized.isin(("1", "true", "yes", "valid"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="Recorded raw point CSV (for example raw_points_live_*.csv).")
    parser.add_argument("--output", type=Path, default=Path("dbscan_output"))
    parser.add_argument("--frame-col", default=None)
    parser.add_argument("--source-col", default=None)
    parser.add_argument("--source", default=None, help="Process one source IP; configured radars: 192.168.195.221, 192.168.195.22, 192.168.195.23.")
    parser.add_argument("--single-frame", action="store_true",
                        help="Treat rows without frame IDs as a single snapshot.")
    parser.add_argument("--eps", type=float, default=0.6,
                        help="DBSCAN neighbour radius in metres (default: 0.6).")
    parser.add_argument("--min-samples", type=int, default=3,
                        help="Neighbour count for a core point (default: 3).")
    parser.add_argument("--min-range", type=float, default=0.2)
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument("--dimensions", choices=("xy", "xyz"), default="xy",
                        help="Cluster in XY by default; XYZ adds measured height to the distance metric.")
    parser.add_argument("--valid-only", action="store_true",
                        help="Exclude frames marked invalid/provisional by the packet decoder.")
    parser.add_argument("--plot-frame", default=None,
                        help="Frame value for the saved plot (default: first processed frame).")
    parser.add_argument("--plot-source", default=None,
                        help="Source IP/sensor value to plot in multi-radar recordings.")
    args = parser.parse_args()

    if args.eps <= 0 or args.min_samples < 1:
        parser.error("Require --eps > 0 and --min-samples >= 1.")
    if args.min_range < 0 or args.max_range <= args.min_range:
        parser.error("Require 0 <= --min-range < --max-range.")
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    try:
        df = pd.read_csv(args.input)
    except Exception as exc:
        parser.error(f"Could not read CSV: {exc}")
    df.columns = [str(col).strip().lower() for col in df.columns]
    if df.empty:
        parser.error("Input CSV has a header but no points.")

    coord_cols = {axis: find_column(df.columns, names) for axis, names in ALIASES.items()}
    missing = [axis for axis, col in coord_cols.items() if col is None]
    if missing:
        parser.error(f"Missing XYZ coordinates {missing}. Found columns: {list(df.columns)}")
    df = df.rename(columns={column: axis for axis, column in coord_cols.items()})
    for col in ("x", "y", "z"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before_clean = len(df)
    df = df.dropna(subset=["x", "y", "z"]).copy()
    removed_nonfinite = before_clean - len(df)
    ranges = np.linalg.norm(df[["x", "y", "z"]].to_numpy(dtype=float), axis=1)
    df = df.loc[(ranges >= args.min_range) & (ranges <= args.max_range)].copy()
    if df.empty:
        parser.error("No finite XYZ points remain inside the requested range.")

    frame_col = args.frame_col.strip().lower() if args.frame_col else find_column(df.columns, FRAME_ALIASES)
    if frame_col and frame_col not in df.columns:
        parser.error(f"Frame column '{frame_col}' not found. Found columns: {list(df.columns)}")
    if frame_col is None:
        if not args.single_frame:
            parser.error("No frame column found. Specify --frame-col, or use --single-frame only for a true snapshot.")
        frame_col = "_single_frame"
        df[frame_col] = 0

    source_col = args.source_col.strip().lower() if args.source_col else find_column(df.columns, SOURCE_ALIASES)
    if source_col and source_col not in df.columns:
        parser.error(f"Source column '{source_col}' not found. Found columns: {list(df.columns)}")
    if source_col is None:
        source_col = "_source"
        df[source_col] = "radar"
    if args.source is not None:
        df = df.loc[df[source_col].astype(str) == str(args.source)].copy()
        if df.empty:
            parser.error(f"No rows found for source {args.source!r}.")

    valid_col = find_column(df.columns, ("frame_valid", "valid"))
    if valid_col:
        df["_frame_valid"] = parse_bool(df[valid_col])
        invalid_groups = df.loc[~df["_frame_valid"], [source_col, frame_col]].drop_duplicates()
        if len(invalid_groups):
            print(f"WARNING: {len(invalid_groups)} source/frame group(s) are marked invalid or provisional.")
        if args.valid_only:
            df = df.loc[df["_frame_valid"]].copy()
            if df.empty:
                parser.error("No valid frames remain. Inspect the receiver's frame validation before using --valid-only.")
    elif args.valid_only:
        parser.error("--valid-only requested, but input has no frame_valid column.")

    vendor_track = {"id", "distance", "speed", "angle"}.issubset(df.columns) and source_col == "_source"
    if vendor_track:
        print("WARNING: This resembles vendor tracked-target data. DBSCAN will group supplied track positions, not raw radar returns.")

    args.output.mkdir(parents=True, exist_ok=True)
    features = ["x", "y"] if args.dimensions == "xy" else ["x", "y", "z"]
    labels = pd.Series(-1, index=df.index, dtype="int64")
    summaries = []
    grouped = df.groupby([source_col, frame_col], sort=False, dropna=False)
    for (source_id, frame_id), group in grouped:
        xyz = group[["x", "y", "z"]].to_numpy(dtype=float)
        features_array = group[features].to_numpy(dtype=float)
        frame_labels = DBSCAN(
            eps=args.eps,
            min_samples=args.min_samples,
            algorithm="kd_tree",
        ).fit_predict(features_array)
        labels.loc[group.index] = frame_labels
        for cluster_id in sorted(set(frame_labels) - {-1}):
            points = xyz[frame_labels == cluster_id]
            center = np.median(points, axis=0)
            extent = np.quantile(points, 0.95, axis=0) - np.quantile(points, 0.05, axis=0)
            summary = {
                "source_id": source_id,
                "frame_id": frame_id,
                "cluster_id": int(cluster_id),
                "n_points": len(points),
                "x_m": center[0], "y_m": center[1], "z_m": center[2],
                "distance_m": float(np.linalg.norm(center)),
                "extent_x_m": extent[0], "extent_y_m": extent[1], "extent_z_m": extent[2],
            }
            if valid_col:
                summary["frame_valid"] = bool(group["_frame_valid"].iloc[0])
            summaries.append(summary)

    df["cluster_id"] = labels.astype(int)
    df.drop(columns=["_frame_valid"], errors="ignore").to_csv(args.output / "labeled_points.csv", index=False)
    summary_columns = ["source_id", "frame_id", "cluster_id", "n_points", "x_m", "y_m", "z_m",
                       "distance_m", "extent_x_m", "extent_y_m", "extent_z_m"]
    if valid_col:
        summary_columns.append("frame_valid")
    pd.DataFrame(summaries, columns=summary_columns).to_csv(args.output / "clusters.csv", index=False)

    chosen_frame = df[frame_col].iloc[0] if args.plot_frame is None else args.plot_frame
    chosen_source = args.plot_source if args.plot_source is not None else (args.source if args.source is not None else df[source_col].iloc[0])
    view = df[(df[frame_col].astype(str) == str(chosen_frame)) &
              (df[source_col].astype(str) == str(chosen_source))]
    if view.empty:
        parser.error(f"No rows for source={chosen_source!r}, frame={chosen_frame!r}; check --plot-source/--plot-frame.")
    fig, ax = plt.subplots(figsize=(10, 8))
    noise = view[view.cluster_id == -1]
    ax.scatter(noise.x, noise.y, c="lightgray", s=14, label="Noise")
    cluster_groups = view[view.cluster_id >= 0].groupby("cluster_id")
    cmap = plt.get_cmap("tab20")
    for cid, points in cluster_groups:
        ax.scatter(points.x, points.y, s=24, color=cmap(int(cid) % 20), label=f"Cluster {cid}")
        ax.text(points.x.median(), points.y.median(), f"C{cid}")
    ax.scatter([0], [0], marker="^", c="black", s=90, label="Radar origin")
    ax.set(xlabel="X lateral (m)", ylabel="Y forward (m)",
           title=f"DBSCAN | {chosen_source} | frame {chosen_frame} | {args.dimensions.upper()}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=.3)
    if len(cluster_groups) or len(noise):
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(args.output / "clusters_xy.png", dpi=180)
    plt.close(fig)

    frames_processed = grouped.ngroups
    cluster_count = len(summaries)
    noise_points = int((df["cluster_id"] == -1).sum())
    print(f"Processed {len(df)} points from {frames_processed} source/frame group(s); {cluster_count} clusters, {noise_points} noise points.")
    if removed_nonfinite:
        print(f"Dropped {removed_nonfinite} rows with non-finite coordinates.")
    print(f"Results: {args.output.resolve()}")
    print("Centers are median point locations; extents are 5th-95th percentile spreads, not physical object dimensions.")


if __name__ == "__main__":
    main()
