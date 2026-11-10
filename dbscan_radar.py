"""Frame-wise DBSCAN for radar point clouds and vendor tracked-target CSVs.

DBSCAN expects spatial detections from one frame. A vendor track table contains
already-tracked objects, so clustering it is only exploratory and must not be
described as raw-point object detection.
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


def find_column(df, names):
    return next((name for name in names if name in df.columns), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("track_points.csv"))
    parser.add_argument("--output", type=Path, default=Path("dbscan_output"))
    parser.add_argument("--frame-col", default=None)
    parser.add_argument("--single-frame", action="store_true",
                        help="Treat all rows as one snapshot. Only use for a true single frame.")
    parser.add_argument("--eps", type=float, default=0.6,
                        help="Neighbour radius in metres (default: 0.6).")
    parser.add_argument("--min-samples", type=int, default=2,
                        help="Minimum points for a core point (default: 2 for sparse radar).")
    parser.add_argument("--min-range", type=float, default=0.2)
    parser.add_argument("--max-range", type=float, default=30.0)
    parser.add_argument("--dimensions", choices=("xy", "xyz"), default="xy",
                        help="XY is robust to noisy/sparse elevation; choose xyz when z is reliable.")
    parser.add_argument("--plot-frame", default=None)
    args = parser.parse_args()

    if args.eps <= 0 or args.min_samples < 1 or args.min_range < 0 or args.max_range <= args.min_range:
        parser.error("Require eps > 0, min-samples >= 1, and 0 <= min-range < max-range.")
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    try:
        df = pd.read_csv(args.input)
    except Exception as exc:
        parser.error(f"Could not read CSV: {exc}")
    df.columns = [str(c).strip().lower() for c in df.columns]
    if df.empty:
        parser.error("Input contains no rows. Capture radar data first; the supplied CSV is header-only.")

    coord_cols = {axis: find_column(df, aliases) for axis, aliases in ALIASES.items()}
    missing = [axis for axis, col in coord_cols.items() if col is None]
    if missing:
        parser.error(f"Missing coordinate columns {missing}; accepted aliases: {ALIASES}. Found: {list(df.columns)}")
    df = df.rename(columns={col: axis for axis, col in coord_cols.items()})
    for col in ("x", "y", "z"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["x", "y", "z"]).copy()
    ranges = np.linalg.norm(df[["x", "y", "z"]].to_numpy(), axis=1)
    df = df.loc[(ranges >= args.min_range) & (ranges <= args.max_range)].copy()
    if df.empty:
        parser.error("No finite points remain inside the requested range.")

    vendor_track = {"id", "distance", "speed", "angle"}.issubset(df.columns)
    if vendor_track:
        print("WARNING: Input resembles vendor tracked-target output. DBSCAN groups target positions; it does not detect objects from raw radar points.")

    if args.frame_col:
        frame_col = args.frame_col.strip().lower()
        if frame_col not in df.columns:
            parser.error(f"Frame column '{frame_col}' not found in {list(df.columns)}")
    else:
        frame_col = next(
            (c for c in ("frame_id", "frameid", "capture_frame", "captureframe", "frame", "timestamp", "time")
             if c in df.columns),
            None,
        )
    if frame_col is None:
        if not args.single_frame:
            parser.error(
                "No frame/timestamp column found. Capture new data with radar_data_output.py "
                "to include CaptureFrame, or use --single-frame only for a true single snapshot."
            )
        frame_col = "_frame_id"
        df[frame_col] = 0

    args.output.mkdir(parents=True, exist_ok=True)
    labeled_frames, summaries = [], []
    feature_cols = ["x", "y"] if args.dimensions == "xy" else ["x", "y", "z"]
    for frame_id, group in df.groupby(frame_col, sort=False, dropna=False):
        points = group[["x", "y", "z"]].to_numpy(dtype=float)
        labels = DBSCAN(eps=args.eps, min_samples=args.min_samples, algorithm="kd_tree").fit_predict(group[feature_cols].to_numpy(dtype=float))
        labeled = group.copy()
        labeled["cluster_id"] = labels
        labeled_frames.append(labeled)
        for cluster_id in sorted(set(labels) - {-1}):
            pts = points[labels == cluster_id]
            center = np.median(pts, axis=0)  # less sensitive to outlying returns
            extent = np.quantile(pts, .95, axis=0) - np.quantile(pts, .05, axis=0)
            summaries.append({"frame_id": frame_id, "cluster_id": int(cluster_id), "n_points": len(pts),
                              "x_m": center[0], "y_m": center[1], "z_m": center[2],
                              "distance_m": float(np.linalg.norm(center)),
                              "extent_x_m": extent[0], "extent_y_m": extent[1], "extent_z_m": extent[2]})

    result = pd.concat(labeled_frames, ignore_index=True)
    result.to_csv(args.output / "labeled_points.csv", index=False)
    columns = ["frame_id", "cluster_id", "n_points", "x_m", "y_m", "z_m", "distance_m", "extent_x_m", "extent_y_m", "extent_z_m"]
    pd.DataFrame(summaries, columns=columns).to_csv(args.output / "clusters.csv", index=False)

    chosen = result[frame_col].iloc[0] if args.plot_frame is None else args.plot_frame
    view = result[result[frame_col].astype(str) == str(chosen)]
    if view.empty:
        parser.error(f"Selected frame {chosen!r} contains no points.")
    fig, ax = plt.subplots(figsize=(10, 8))
    noise = view[view.cluster_id == -1]
    ax.scatter(noise.x, noise.y, c="lightgray", s=14, label="Noise")
    for cid, points in view[view.cluster_id >= 0].groupby("cluster_id"):
        ax.scatter(points.x, points.y, s=28, label=f"Cluster {cid}")
        ax.text(points.x.median(), points.y.median(), f"C{cid}")
    ax.scatter([0], [0], marker="^", c="black", s=100, label="Radar origin")
    ax.set(xlabel="X (m)", ylabel="Y (m)", title=f"Radar DBSCAN | Frame {chosen}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "clusters_xy.png", dpi=180)
    plt.close(fig)
    print(f"Processed {len(result)} points across {len(labeled_frames)} frame(s); found {len(summaries)} clusters.")
    print(f"Outputs: {args.output.resolve()}")
    print("Cluster extent is observed radar point spread, not verified object size.")


if __name__ == "__main__":
    main()
