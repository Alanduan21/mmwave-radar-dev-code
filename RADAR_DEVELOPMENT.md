# Radar development branches

This repository now has two local work branches based on the saved `dev/import_recording` work:

- `feature/dbscan-offline` develops clustering against saved point clouds. It stays independent of the live viewer until results are reviewed.
- `feature/multiradar-camera` extends the live recorder with multiple radar source IPs and USB camera recording.

The recording/replay branch is the common base, so the existing named CSV recordings, replay controls, draggable 3D plot, and top/side/front plots remain available.

## Live multi-radar and camera

The receiver joins one multicast group and port and identifies each sender by UDP source IP. If all radars publish to the same multicast group and port, the viewer can receive them together. Without `--radar-ip`, it accepts every sender and assigns a display color. The configured radars are `192.168.195.221`, `192.168.195.22`, and `192.168.195.23`. Use `--radar-ip` more than once to filter to these sources, for example:

```powershell
python live_ctlrr540_viewer.py --interface 192.168.195.5 --radar-ip 192.168.195.221 --radar-ip 192.168.195.22 --radar-ip 192.168.195.23 --camera-index 1
```

Camera selection tries OpenCV indexes `1`, `0`, `2`, then `3` by default, preferring index 1 for an external camera while falling back to the laptop camera. OpenCV does not identify devices by name, so use `--camera-index N` to force an index. Close other camera apps before starting if they may hold the USB camera. Install `opencv-python` in the viewer's Python environment for preview and video recording. Use `--no-camera` to disable camera capture.

Start recording in the viewer to create a named folder under `raw points`. The folder contains the per-point radar CSV, `camera.mp4` (or `camera.avi` if MP4 encoding is unavailable), and `camera_frames.csv` mapping video frame numbers to host timestamps in nanoseconds. The CSV includes source IP, capture frame, vendor radar frame ID, validity flag, and XYZ for each point.

CSV replay continues to animate the radar frames. The saved camera clip is not shown during replay yet; use `camera_frames.csv` to align it with the radar timestamps.

Multiple radars are shown in distinct colors. For configured sources, live and replay points are transformed into a vessel frame using radar_layout.json; the default poses are illustrative until replaced with measured positions and headings. Unconfigured sources remain in local coordinates and are flagged in the viewer. The source IP stays on every recorded point, and CSV coordinates remain in each radar's local frame.

## Vessel-centred radar layout

The top XY plot transforms points from each configured sensor pose into one vessel frame and draws a 120-degree coverage sector for each configured radar. The default radar_layout.json is illustrative: Radar 1 is shown on the port side facing outward, and Radar 2 on the starboard side facing outward. These positions and headings are not surveyed installation data.

Edit radar_layout.json with each radar's measured x_m, y_m, z_m, and yaw_deg. Yaw is in degrees; positive yaw rotates the radar's local forward (+Y) direction toward negative X. Set the vessel length and beam to the actual platform. The saved CSV remains in each radar's local coordinates; the viewer applies the layout on both live display and replay. A source without a configured pose is shown untransformed and reported in the status line. Set poses_calibrated to true only after entering measured poses.

Two 120-degree sectors do not guarantee 360-degree coverage. The plot shows sector overlap and uncovered angles for the configured poses. The 3D and side views also use the vessel-frame transforms. Click Edit radar positions, then drag a radar marker onto the hull edge; the marker snaps to the outline and the position is saved to radar_layout.json when released. The radar heading is unchanged by dragging.

## Offline DBSCAN before live integration

Run the separate detection branch against a saved raw point recording:

```powershell
python dbscan_radar.py --input "C:\path\to\raw_points_live.csv" --eps 0.6 --min-samples 3 --dimensions xy
```

The script clusters each `(source IP, capture frame)` independently and writes `labeled_points.csv`, `clusters.csv`, and `clusters_xy.png` under `dbscan_output`. XY is the initial metric; compare it with `--dimensions xyz` on labeled scenes. Tune `eps` and `min-samples` against targets and clutter before considering a live mode.

Decoder rows marked `frame_valid=0` remain included by default so provisional captures can be explored, and the script prints a warning. Add `--valid-only` only after the packet/frame checks are understood. A DBSCAN cluster is a group of radar returns; its extent is not verified object size.

When clustering is repeatable on representative saved frames, merge or cherry-pick the detection work into the live integration branch and keep live DBSCAN behind an explicit option until performance is measured.
