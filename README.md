# CTLRR-540 mmWave Radar Viewer

A Python tool for receiving CTLRR-540 radar point clouds over UDP, viewing live and recorded frames, and recording synchronized radar and USB camera data.

## Configured radar addresses

| Radar | Source IP |
| --- | --- |
| 1 | `192.168.195.221` |
| 2 | `192.168.195.22` |
| 3 | `192.168.195.23` |

## Requirements

Install Python and the live viewer packages:

```powershell
python -m pip install numpy matplotlib opencv-python
```

OpenCV is used for the optional USB camera preview and video recording. The radar viewer can run without it by adding `--no-camera`.

## Run the live viewer

From this repository folder:

```powershell
python .\live_ctlrr540_viewer.py
```

The viewer listens on multicast group `224.0.2.6`, UDP port `51277`, and accepts radar senders by default. The three configured radar source IPs are listed above. To limit the viewer to those radars, pass each IP with a repeated `--radar-ip` option:

```powershell
python .\live_ctlrr540_viewer.py --radar-ip 192.168.195.221 --radar-ip 192.168.195.22 --radar-ip 192.168.195.23
```

If needed, set the local network interface explicitly with `--interface <computer-IP>`.

The live view includes a draggable 3D plot and XY, YZ, and XZ projections. Each radar source is shown in a distinct color. The coordinates from different radars are still in their own sensor frames; they are not transformed into one shared coordinate system.

## USB camera

In live mode, the viewer tries OpenCV camera indexes in this order: `1`, `0`, `2`, `3`. This prefers a second camera such as a USB camera and falls back to the laptop camera. OpenCV indexes are not device names, so this is best-effort. The status message shows the index that opened.

To force an index, use `--camera-index N`, for example:

```powershell
python .\live_ctlrr540_viewer.py --camera-index 1
```

Close other camera applications before starting the viewer if they may be using the USB camera. Use `--no-camera` to disable camera capture. Camera capture is disabled during CSV replay.

## Record and replay

Click **Start CSV + camera recording** in the live viewer and enter a recording name. Recordings are saved in a named folder under `raw points`, containing:

- A radar point CSV with capture frame, source IP, radar frame information, validity, and XYZ values.
- `camera.mp4` (or `camera.avi` if MP4 encoding is unavailable).
- `camera_frames.csv`, mapping video frame numbers to host timestamps.

To replay a recording, pass its radar CSV:

```powershell
python .\live_ctlrr540_viewer.py --replay ".\raw points\<recording-name>\<recording-name>.csv"
```

CSV replay animates the radar frames. It does not display the recorded camera video yet; use `camera_frames.csv` to align camera frames with radar timestamps.

## Offline DBSCAN

DBSCAN development is kept on `feature/dbscan-offline` until the clustering settings are validated on representative scenes. Switch to that branch and install its packages:

```powershell
git switch feature/dbscan-offline
python -m pip install numpy pandas matplotlib scikit-learn
python .\dbscan_radar.py --input ".\raw points\<recording-name>\<recording-name>.csv" --eps 0.6 --min-samples 3 --dimensions xy
```

The script clusters each radar source and capture frame separately. It writes labeled points, cluster summaries, and an XY plot to `dbscan_output`. Use `--dimensions xyz` to include height, or `--source <radar-IP>` to process one radar.

DBSCAN groups nearby radar returns; a cluster is not a verified object detection. Some available recordings contain frames marked `frame_valid=0`, so treat results from those recordings as provisional. Return to the live branch with `git switch main`.

## Branches

- `main`: live radar viewer, multi-radar intake, and camera recording.
- `dev/import_recording`: recording and replay development, merged into `main`.
- `feature/multiradar-camera`: multi-radar and camera changes, merged into `main`.
- `feature/dbscan-offline`: independent offline clustering work.

## Data interpretation

The viewer reconstructs XYZ from vendor point fields. Frame tail-ID semantics remain provisional, and the live viewer does not run DBSCAN or vendor target tracking. Validate frame integrity and clustering against known scenes before relying on cluster counts or object dimensions.