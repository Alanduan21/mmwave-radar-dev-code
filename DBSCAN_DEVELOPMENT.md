# Offline DBSCAN work branch

This branch is `feature/dbscan-offline`, based on `dev/import_recording`. It keeps the DBSCAN experiments separate from `feature/multiradar-camera`, where live recording, replay, multi-radar intake, and USB camera recording are developed.

Configured radar source IPs:

- Radar 1: `192.168.195.221`
- Radar 2: `192.168.195.22`
- Radar 3: `192.168.195.23`
Run the detector against one of the saved raw point CSV recordings:

```powershell
python dbscan_radar.py --input "C:\path\to\raw_points_live.csv" --eps 0.6 --min-samples 3 --dimensions xy
```

The script processes each source IP and frame independently. It writes `labeled_points.csv`, `clusters.csv`, and an XY plot into `dbscan_output`. Add `--dimensions xyz` to include height in the DBSCAN distance metric. Use `--source 192.168.195.221`, `--source 192.168.195.22`, or `--source 192.168.195.23` to analyze one radar at a time.

`frame_valid=0` rows are retained for exploratory analysis and reported in a warning. `--valid-only` excludes them if the recording has frames validated by the receiver. Do not combine different radar sources in clustering until their sensor poses have been measured and transformed into a shared coordinate frame.

The saved recording at `raw points/raw_points_live.csv` is from an earlier single-radar run. It is useful for parameter exploration, but its provisional frame labels must be considered when interpreting clusters. Review per-frame plots and compare clusters with the recorded scene before carrying any setting into live processing.

An initial exploratory pass with `eps=0.6`, `min_samples=3`, and XY distance processed 151,463 points in 1,575 source/frame groups and produced 13,619 clusters. All 1,575 groups carried `frame_valid=0`, so these counts describe parameter behavior on provisional frames, not detector performance or object count. The first-frame plot is saved locally under `dbscan_output/clusters_xy.png`.

The integration rule is deliberate: validate offline first, then bring the detector into the live branch behind an explicit option. A DBSCAN cluster represents grouped returns; its observed spread is not physical object size.
