"""CTLRR-540 experimental live point-cloud visualizer and recorder.

WARNING: XYZ is reconstructed from vendor range/angle fields (radians).
Raw-frame tail ID semantics remain unverified. Frames with matching point/packet
counts but mismatched tail IDs are displayed as PROVISIONAL, never as valid.
No vendor tracking or DBSCAN is performed.
Multi-radar points are identified by source IP and transformed into a vessel
frame using radar_layout.json when a pose is configured. Default poses are
illustrative, not surveyed installation data; unconfigured sources remain local.
"""
import argparse
from array import array
import csv
import json
import math
import queue
import re
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from matplotlib.patches import Polygon, Wedge

MAGIC = 0x4354
ENVELOPE = struct.Struct('<HIHH')
POINT_PREFIX = struct.Struct('<BBbbHH7f')  # first 36 bytes of 72-byte record
RAW_HEADER_MIN = 28
RAW_TAIL_MIN = 11
DEFAULT_3D_ELEVATION = 90
DEFAULT_3D_AZIMUTH = -90
HORIZONTAL_FOV_DEGREES = 60
VERTICAL_FOV_DEGREES = 15
MAX_2D_DISPLAY_POINTS = 5000
MAX_3D_DISPLAY_POINTS = 1500
RADAR_COLORS = ('#1769aa', '#e4572e', '#28a879', '#8a63d2', '#d49b00',
                '#00a6a6', '#bb3e8c', '#637381', '#72a841', '#cc6f00')
CSV_COLUMNS = [
    'host_time_ns', 'source_ip', 'frame_id', 'radar_frame_id', 'frame_valid',
    'x', 'y', 'z', 'range_m', 'azimuth_deg', 'elevation_deg', 'velocity_mps',
    'snr', 'rcs', 'using',
]


def load_radar_layout(path):
    with path.open("r", encoding="utf-8") as layout_file:
        layout = json.load(layout_file)
    if not isinstance(layout, dict) or not isinstance(layout.get("radars"), dict):
        raise ValueError("layout must contain a 'radars' object")

    default_fov = float(layout.get("default_fov_deg", 120.0))
    if not math.isfinite(default_fov) or not 0 < default_fov <= 360:
        raise ValueError("default_fov_deg must be in (0, 360]")

    for key, default in (
        ("vessel_length_m", 10.5),
        ("vessel_beam_m", 3.0),
        ("coverage_range_m", 40.0),
    ):
        value = float(layout.get(key, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number")
        layout[key] = value

    poses = {}
    for source_ip, values in layout["radars"].items():
        if not isinstance(values, dict):
            raise ValueError(f"pose for {source_ip} must be an object")
        pose = {
            "x_m": float(values["x_m"]),
            "y_m": float(values["y_m"]),
            "z_m": float(values.get("z_m", 0.0)),
            "yaw_deg": float(values["yaw_deg"]),
            "fov_deg": float(values.get("fov_deg", default_fov)),
        }
        if not all(math.isfinite(value) for value in pose.values()):
            raise ValueError(f"pose for {source_ip} contains a non-finite value")
        if not 0 < pose["fov_deg"] <= 360:
            raise ValueError(f"fov_deg for {source_ip} must be in (0, 360]")
        poses[str(source_ip)] = pose

    layout["poses_calibrated"] = layout.get("poses_calibrated") is True
    return layout, poses


def transform_points_to_vessel(points, pose):
    points = np.asarray(points, dtype=float)
    if pose is None or points.size == 0:
        return points

    transformed = points.copy()
    yaw = math.radians(pose["yaw_deg"])
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    local_x = points[:, 0]
    local_y = points[:, 1]
    transformed[:, 0] = pose["x_m"] + cosine * local_x - sine * local_y
    transformed[:, 1] = pose["y_m"] + sine * local_x + cosine * local_y
    transformed[:, 2] = pose["z_m"] + points[:, 2]
    return transformed


def nearest_point_on_polygon_boundary(point, vertices):
    point = np.asarray(point, dtype=float)
    starts = vertices
    ends = np.roll(vertices, -1, axis=0)
    segments = ends - starts
    lengths_squared = np.einsum("ij,ij->i", segments, segments)
    safe_lengths = np.where(lengths_squared > 0, lengths_squared, 1.0)
    offsets = point - starts
    fractions = np.clip(
        np.einsum("ij,ij->i", offsets, segments) / safe_lengths,
        0.0,
        1.0,
    )
    candidates = starts + fractions[:, None] * segments
    distances_squared = np.einsum(
        "ij,ij->i", candidates - point, candidates - point
    )
    closest = candidates[int(np.argmin(distances_squared))]
    return float(closest[0]), float(closest[1])


def parse_envelope(packet):
    if len(packet) < ENVELOPE.size:
        return None
    magic, seq, kind, length = ENVELOPE.unpack_from(packet)
    if magic != MAGIC or ENVELOPE.size + length > len(packet):
        return None
    return seq, kind, packet[ENVELOPE.size:ENVELOPE.size + length]


def decode_points(payload, stride, max_range):
    if stride < POINT_PREFIX.size or len(payload) % stride:
        raise ValueError(f'payload length {len(payload)} incompatible with stride {stride}')
    points = []
    rejected = 0
    for offset in range(0, len(payload), stride):
        using, txch, cidx, cdiidx, fftmag, doamag, rng, vel, az, el, snr, rcs, firstvel = POINT_PREFIX.unpack_from(payload, offset)
        # Vendor SDK sample confirms angular fields are radians.
        if not all(math.isfinite(v) for v in (rng, vel, az, el, snr, rcs)) or not (0 < rng <= max_range) or abs(az) > math.pi or abs(el) > math.pi/2:
            rejected += 1
            continue
        # Vendor convention: X lateral, Y forward, Z vertical.
        x = rng * math.cos(el) * math.sin(az)
        y = rng * math.cos(el) * math.cos(az)
        z = rng * math.sin(el)
        points.append((x, y, z, rng, math.degrees(az), math.degrees(el), vel, snr, rcs, using))
    return points, rejected


def index_replay_csv(path, stop, cancel):
    with path.open('rb') as csv_file:
        header_line = csv_file.readline()
        if not header_line:
            raise ValueError('CSV is empty or has no header row.')
        try:
            columns = [name.strip().lower() for name in
                       next(csv.reader([header_line.decode('utf-8-sig')]))]
        except (UnicodeError, csv.Error, StopIteration) as exc:
            raise ValueError(f'Could not read CSV header: {exc}') from exc

        def find_column(names):
            return next((name for name in names if name in columns), None)

        coord_cols = [find_column(names) for names in (
            ('x', 'x_m', 'pos_x', 'raw_x'),
            ('y', 'y_m', 'pos_y', 'raw_y'),
            ('z', 'z_m', 'pos_z', 'raw_z'),
        )]
        if any(column is None for column in coord_cols):
            raise ValueError('CSV must contain X, Y, and Z coordinate columns.')
        coord_indices = tuple(columns.index(column) for column in coord_cols)
        frame_col = find_column(('capture_frame', 'captureframe', 'frame_id', 'frameid', 'frame'))
        timestamp_col = find_column(('host_time_ns',))
        source_col = find_column(('source_ip',))
        valid_col = find_column(('frame_valid',))
        frame_index = columns.index(frame_col) if frame_col else None
        timestamp_index = columns.index(timestamp_col) if timestamp_col else None
        source_index = columns.index(source_col) if source_col else None
        valid_index = columns.index(valid_col) if valid_col else None

        frames = []
        current_frame_key = None
        last_timestamp_ns = 0
        row_number = 1
        while True:
            if stop.is_set() or cancel.is_set():
                return None, None
            row_offset = csv_file.tell()
            raw_line = csv_file.readline()
            if not raw_line:
                break
            row_number += 1
            try:
                row = next(csv.reader([raw_line.decode('utf-8')]))
                if not row or all(not value.strip() for value in row):
                    continue
                required_index = max(
                    coord_indices + tuple(index for index in
                                          (frame_index, timestamp_index, source_index, valid_index)
                                          if index is not None)
                )
                if len(row) <= required_index:
                    raise ValueError('row has fewer fields than the CSV header')
                frame_id = row[frame_index].strip() if frame_index is not None else '1'
                if not frame_id:
                    frame_id = '1'
                source = (row[source_index].strip()
                          if source_index is not None and row[source_index] else 'CSV replay')
                if timestamp_index is not None and row[timestamp_index]:
                    timestamp_ns = int(row[timestamp_index])
                else:
                    timestamp_ns = len(frames) * 50_000_000
                valid_text = (row[valid_index].strip().lower()
                              if valid_index is not None and row[valid_index] else '1')
                if valid_text not in ('1', 'true', 'yes', 'valid', '0', 'false', 'no', 'invalid'):
                    raise ValueError(f'unrecognized frame_valid value {valid_text!r}')
            except (UnicodeError, csv.Error, IndexError, ValueError) as exc:
                raise ValueError(f'invalid CSV data on row {row_number}: {exc}') from exc

            frame_key = (source, frame_id)
            if current_frame_key != frame_key:
                if frames:
                    frames[-1][5] = row_offset
                timestamp_ns = max(timestamp_ns, last_timestamp_ns)
                last_timestamp_ns = timestamp_ns
                valid = valid_text in ('1', 'true', 'yes', 'valid')
                frames.append([timestamp_ns, source, frame_id, valid, row_offset, None])
                current_frame_key = frame_key

        if frames:
            frames[-1][5] = csv_file.tell()
    if not frames:
        raise ValueError('CSV contains no point rows.')
    return frames, coord_indices


def read_replay_frame(csv_file, frame, coord_indices, stop, cancel):
    csv_file.seek(frame[4])
    points = array('d')
    row_number = 0
    while csv_file.tell() < frame[5]:
        if stop.is_set() or cancel.is_set():
            return None
        raw_line = csv_file.readline()
        if not raw_line:
            break
        row_number += 1
        try:
            row = next(csv.reader([raw_line.decode('utf-8')]))
            if not row or all(not value.strip() for value in row):
                continue
            coordinates = [float(row[index]) for index in coord_indices]
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError('coordinates are not finite')
        except (UnicodeError, csv.Error, IndexError, ValueError) as exc:
            raise ValueError(f'invalid point data in frame {frame[2]!r}, row {row_number}: {exc}') from exc
        points.extend(coordinates)
    if not points:
        raise ValueError(f'frame {frame[2]!r} contains no point rows.')
    return np.frombuffer(points, dtype=np.float64).reshape((-1, 3))


def replay_reader(path, events, commands, stop, cancel):
    def publish(event):
        while not stop.is_set() and not cancel.is_set():
            try:
                events.put(event, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    try:
        frames, coord_indices = index_replay_csv(path, stop, cancel)
        if frames is None or stop.is_set() or cancel.is_set() or not publish(('ready', frames)):
            return
        generation = 0
        next_index = 0
        with path.open('rb') as csv_file:
            while not stop.is_set() and not cancel.is_set():
                while True:
                    try:
                        generation, next_index = commands.get_nowait()
                    except queue.Empty:
                        break
                if next_index >= len(frames):
                    stop.wait(0.05)
                    continue
                frame_index = next_index
                frame_meta = frames[frame_index]
                points = read_replay_frame(csv_file, frame_meta, coord_indices, stop, cancel)
                if points is None:
                    return
                frame = (frame_meta[0], frame_meta[1], frame_meta[2], frame_meta[3], points)
                while not stop.is_set() and not cancel.is_set():
                    try:
                        generation, next_index = commands.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        break
                    if publish(('frame', generation, frame_index, frame)):
                        next_index = frame_index + 1
                        break
                else:
                    return
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        publish(('error', str(exc)))


def receiver(args, out_queue, stop, recording, status_queue):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    membership = None
    frames = {}
    csv_file = None
    csv_writer = None
    capture_frame = 0
    counters = {'published': 0, 'mismatch': 0, 'decode_errors': 0}
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('0.0.0.0', args.port))
        membership = struct.pack('=4s4s', socket.inet_aton(args.group), socket.inet_aton(args.interface))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        sock.settimeout(0.3)
        print(f'[READY] {args.group}:{args.port} via {args.interface}; '
              f'CSV recordings folder: {args.recordings_root}', flush=True)
        while not stop.is_set():
            if recording.is_set() and csv_file is None:
                try:
                    args.csv.parent.mkdir(parents=True, exist_ok=True)
                    csv_file = args.csv.open('x', newline='', encoding='utf-8')
                    csv_writer = csv.writer(csv_file)
                    csv_writer.writerow(CSV_COLUMNS)
                    csv_file.flush()
                    status_queue.put(('recording', str(args.csv)))
                    print(f'[CSV] recording to {args.csv}', flush=True)
                except (OSError, UnicodeError) as exc:
                    recording.clear()
                    if csv_file is not None:
                        csv_file.close()
                        csv_file = None
                        csv_writer = None
                    status_queue.put(('error', str(exc)))
                    print(f'[CSV ERROR] {exc}', flush=True)
            elif not recording.is_set() and csv_file is not None:
                csv_file.close()
                csv_file = None
                csv_writer = None
                status_queue.put(('stopped', str(args.csv)))
                print(f'[CSV] recording stopped: {args.csv}', flush=True)
            try:
                packet, address = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                if stop.is_set():
                    break
                raise
            parsed = parse_envelope(packet)
            if parsed is None:
                continue
            seq, kind, payload = parsed
            src = address[0]
            if args.radar_ip and src not in args.radar_ip:
                continue
            if kind == 0x10:
                if len(payload) < RAW_HEADER_MIN:
                    continue
                count = struct.unpack_from('<I', payload, 3)[0]
                packet_count = struct.unpack_from('<H', payload, 7)[0]
                fid = struct.unpack_from('<I', payload, 9)[0]
                frame_time_us = struct.unpack_from('<I', payload, 13)[0]
                frames[src] = dict(id=fid, expected=count, packets_expected=packet_count,
                                   packets=0, decoded=[], rejected=0, frame_time_us=frame_time_us,
                                   errors=0)
            elif kind == 0x11:
                frame = frames.get(src)
                if frame is None:
                    continue
                frame['packets'] += 1
                try:
                    pts, rejected = decode_points(payload, args.point_stride, args.max_range)
                    frame['decoded'].extend(pts)
                    frame['rejected'] += rejected
                except ValueError as exc:
                    frame['errors'] += 1
                    counters['decode_errors'] += 1
                    if counters['decode_errors'] <= 3:
                        print(f'[DECODE] {exc}', flush=True)
            elif kind == 0x1F:
                frame = frames.pop(src, None)
                if frame is None or len(payload) < RAW_TAIL_MIN:
                    continue
                tail_count = struct.unpack_from('<I', payload, 3)[0]
                tail_id = struct.unpack_from('<I', payload, 7)[0]
                counts_ok = (frame['expected'] == tail_count and
                             frame['packets'] == frame['packets_expected'] and
                             len(frame['decoded']) + frame['rejected'] == tail_count and
                             frame['errors'] == 0)
                id_ok = frame['id'] == tail_id
                valid = counts_ok and id_ok
                if not valid:
                    counters['mismatch'] += 1
                    if counters['mismatch'] <= 3 or counters['mismatch'] % 100 == 0:
                        print(f'[FRAME WARNING] id={frame["id"]} tail_id={tail_id} '
                              f'counts={frame["expected"]}/{tail_count} '
                              f'points={len(frame["decoded"])} rejected={frame["rejected"]} '
                              f'packets={frame["packets"]}/{frame["packets_expected"]} '
                              f'tail_hex={payload.hex(" ") if counters["mismatch"] <= 3 else "(suppressed)"}', flush=True)
                if not counts_ok and not args.show_incomplete:
                    continue
                # Temporary visual-only allowance for known tail-ID discrepancy.
                if not id_ok and not args.allow_tail_mismatch:
                    continue
                capture_frame += 1
                host_ns = time.time_ns()
                if csv_writer is not None and csv_file is not None:
                    for pt in frame['decoded']:
                        csv_writer.writerow([host_ns, src, capture_frame, frame['id'], int(valid), *pt])
                    csv_file.flush()
                item = (time.monotonic(), src, frame['id'], frame['decoded'], valid)
                try:
                    out_queue.put_nowait(item)
                except queue.Full:
                    try:
                        out_queue.get_nowait()
                    except queue.Empty:
                        pass
                    out_queue.put_nowait(item)
                counters['published'] += 1
                if counters['published'] % 40 == 0:
                    print(f'[FRAME] published={counters["published"]} last_id={frame["id"]} '
                          f'points={len(frame["decoded"])} valid={valid}', flush=True)
    except Exception as exc:
        recording.clear()
        status_queue.put(('error', f'{type(exc).__name__}: {exc}'))
        print(f'[RECEIVER ERROR] {type(exc).__name__}: {exc}', flush=True)
    finally:
        if csv_file is not None:
            try:
                csv_file.close()
            except OSError as exc:
                status_queue.put(('error', f'Could not close CSV: {exc}'))
                print(f'[CSV ERROR] Could not close CSV: {exc}', flush=True)
        if membership is not None:
            try:
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_DROP_MEMBERSHIP, membership)
            except OSError:
                pass
        sock.close()
        print('[RECEIVER] stopped', flush=True)


def camera_capture_loop(camera_index, stop, recording, args, preview_queue, camera_status_queue):
    """Show an optional USB camera and record a timestamp sidecar with each video frame."""
    try:
        import cv2
    except ImportError:
        camera_status_queue.put(('error', 'OpenCV is not installed; USB camera is disabled.'))
        return

    backend = getattr(cv2, 'CAP_DSHOW', 0) if hasattr(cv2, 'CAP_DSHOW') else 0
    camera_indices = [camera_index] if camera_index is not None else [1, 0, 2, 3]
    cap = None
    selected_index = None
    for index in camera_indices:
        candidate = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if not candidate.isOpened() and backend:
            candidate.release()
            candidate = cv2.VideoCapture(index)
        if candidate.isOpened():
            cap = candidate
            selected_index = index
            break
        candidate.release()

    if cap is None:
        tried = ', '.join(str(index) for index in camera_indices)
        camera_status_queue.put(('error', f'Could not open any camera at index {tried}. Use --camera-index N to choose one.'))
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and fps >= 1 else 20.0
    video_writer = None
    timestamp_file = None
    timestamp_writer = None
    recorded_dir = None
    recorded_frames = 0
    recording_failed = False
    camera_status_queue.put(('ready', f'Camera index {selected_index} connected at {fps:g} fps'))

    def close_recording():
        nonlocal video_writer, timestamp_file, timestamp_writer, recorded_dir, recorded_frames, recording_failed
        if video_writer is not None:
            video_writer.release()
            video_writer = None
        if timestamp_file is not None:
            timestamp_file.close()
            timestamp_file = None
            timestamp_writer = None
        if recorded_dir is not None:
            camera_status_queue.put(('saved', f'Camera video saved ({recorded_frames} frames): {recorded_dir}'))
            recorded_dir = None
            recorded_frames = 0
        recording_failed = False

    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                stop.wait(0.02)
                continue
            host_time_ns = time.time_ns()
            preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                preview_queue.put_nowait(preview)
            except queue.Full:
                try:
                    preview_queue.get_nowait()
                except queue.Empty:
                    pass
                preview_queue.put_nowait(preview)

            if recording.is_set() and not recording_failed:
                output_dir = args.csv.parent
                if video_writer is None:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    video_path = output_dir / 'camera.mp4'
                    video_writer = cv2.VideoWriter(
                        str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height)
                    )
                    if not video_writer.isOpened():
                        video_writer.release()
                        video_path = output_dir / 'camera.avi'
                        video_writer = cv2.VideoWriter(
                            str(video_path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (width, height)
                        )
                    if not video_writer.isOpened():
                        video_writer.release()
                        video_writer = None
                        camera_status_queue.put(('error', f'Could not create camera video in {output_dir}'))
                        recording_failed = True
                        continue
                    timestamp_file = (output_dir / 'camera_frames.csv').open(
                        'w', newline='', encoding='utf-8'
                    )
                    timestamp_writer = csv.writer(timestamp_file)
                    timestamp_writer.writerow(['video_frame', 'host_time_ns'])
                    timestamp_file.flush()
                    recorded_dir = output_dir
                    recorded_frames = 0
                    camera_status_queue.put(('recording', f'Camera recording to {video_path}'))
                video_writer.write(frame)
                timestamp_writer.writerow([recorded_frames, host_time_ns])
                timestamp_file.flush()
                recorded_frames += 1
            elif not recording.is_set():
                if video_writer is not None:
                    close_recording()
                else:
                    recording_failed = False
    except Exception as exc:
        camera_status_queue.put(('error', f'Camera stopped: {type(exc).__name__}: {exc}'))
    finally:
        close_recording()
        cap.release()
        camera_status_queue.put(('closed', 'Camera closed'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--interface', default='0.0.0.0',
                   help='Multicast interface IP (default: let the OS choose).')
    p.add_argument('--group', default='224.0.2.6')
    p.add_argument('--port', type=int, default=51277)
    p.add_argument('--radar-ip', action='append', default=None,
                   help=('Accept only this radar source IP; repeat for multiple radars. Known IPs: '
                         '192.168.195.221, 192.168.195.22, 192.168.195.23. Default discovers all sources.'))
    p.add_argument('--layout', type=Path, default=Path(__file__).with_name('radar_layout.json'),
                   help='JSON vessel-frame radar poses and coverage angles.')
    p.add_argument('--point-stride', type=int, default=72)
    p.add_argument('--max-range', type=float, default=50.0)
    p.add_argument('--history-ms', type=int, default=250)
    p.add_argument('--csv', type=Path, default=None,
                   help='Base output path; named recordings are saved in subfolders under its parent.')
    p.add_argument('--replay', type=Path, default=None,
                   help='Replay a point-cloud CSV instead of listening for live UDP data.')
    p.add_argument('--camera-index', type=int, default=None,
                   help='Force a camera index. By default, try indexes 1, 0, 2, then 3.')
    p.add_argument('--no-camera', action='store_true',
                   help='Disable camera preview and video recording.')
    p.add_argument('--show-incomplete', action='store_true')
    p.add_argument('--allow-tail-mismatch', action=argparse.BooleanOptionalAction, default=True,
                   help='PROVISIONAL: display frames with matching counts but mismatched tail ID')
    p.add_argument('--lateral-limit', type=float, default=40.0)
    p.add_argument('--forward-limit', type=float, default=40.0)
    p.add_argument('--height-limit', type=float, default=20.0)
    args = p.parse_args()
    try:
        radar_layout, radar_poses = load_radar_layout(args.layout)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        p.error(f'Could not load radar layout {args.layout}: {exc}')
    if args.csv is None:
        args.csv = (Path(__file__).resolve().parent / 'raw points' /
                    f'raw_points_live_{time.strftime("%Y%m%d_%H%M%S")}.csv')
    args.recordings_root = args.csv.parent
    q = queue.Queue(maxsize=16)
    stop = threading.Event()
    receiver_stop = threading.Event()
    recording = threading.Event()
    status_queue = queue.Queue()
    camera_status_queue = queue.Queue()
    camera_preview_queue = queue.Queue(maxsize=1)
    camera_stop = threading.Event()
    camera_worker = None
    camera_enabled = not args.no_camera and args.replay is None
    if camera_enabled:
        camera_worker = threading.Thread(
            target=camera_capture_loop,
            args=(args.camera_index, camera_stop, recording, args,
                  camera_preview_queue, camera_status_queue),
            daemon=True,
        )
        camera_worker.start()
    replaying = args.replay is not None
    display_lateral_limit = max(args.lateral_limit, args.max_range) if replaying else args.lateral_limit
    display_forward_limit = max(args.forward_limit, args.max_range) if replaying else args.forward_limit
    replay_path = args.replay
    replay_frames = []
    replay_events = queue.Queue(maxsize=4)
    replay_commands = queue.Queue(maxsize=1)
    replay_cancel = threading.Event()
    replay_worker = None
    worker = None

    def start_live_receiver():
        nonlocal worker, receiver_stop
        if worker is None or not worker.is_alive():
            receiver_stop = threading.Event()
            worker = threading.Thread(
                target=receiver,
                args=(args, q, receiver_stop, recording, status_queue),
                daemon=True,
            )
            worker.start()

    if not replaying:
        start_live_receiver()
    history = deque()
    replay_pending = None
    replay_ready = False
    replay_loading = replaying
    replay_error = ''
    replay_generation = 0
    replay_index = 0
    replay_last_index = -1
    replay_speed = 1.0
    replay_playing = args.replay is not None
    replay_elapsed = 0.0
    replay_started = time.monotonic()
    replay_base_ns = 0
    radar_color_indices = {
        source: index % len(RADAR_COLORS)
        for index, source in enumerate(radar_poses)
    }

    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor('white')
    grid = fig.add_gridspec(2, 3, width_ratios=(1.45, 1.45, 0.65), height_ratios=(1.65, 1.0))
    ax_3d = fig.add_subplot(grid[0, :2], projection='3d')
    ax_camera = fig.add_subplot(grid[0, 2])
    ax_xy = fig.add_subplot(grid[1, 0])
    ax_yz = fig.add_subplot(grid[1, 1])
    ax_xz = fig.add_subplot(grid[1, 2])
    fig.subplots_adjust(left=0.035, right=0.985, top=0.92, bottom=0.105, wspace=0.28, hspace=0.32)
    radar_cmap = ListedColormap(RADAR_COLORS)
    sc_xy = ax_xy.scatter([], [], s=12, c=[], cmap=radar_cmap, vmin=-0.5, vmax=9.5)
    sc_xy.set_zorder(4)
    sc_yz = ax_yz.scatter([], [], s=12, c=[], cmap=radar_cmap, vmin=-0.5, vmax=9.5)
    sc_xz = ax_xz.scatter([], [], s=12, c=[], cmap=radar_cmap, vmin=-0.5, vmax=9.5)
    sc_3d = ax_3d.scatter([], [], [], s=12, c=np.empty(0), cmap=radar_cmap, vmin=-0.5, vmax=9.5)
    camera_image = None
    camera_placeholder = ax_camera.text(
        0.5, 0.5, 'Camera disabled during replay' if args.replay else ('Camera disabled' if args.no_camera else 'Opening USB camera...'),
        ha='center', va='center', transform=ax_camera.transAxes, color='#555555',
    )
    camera_status = 'disabled' if not camera_enabled else 'connecting'
    ax_camera.set_title('USB camera', color='#111111')
    ax_camera.set_facecolor('#161b20')
    ax_camera.set_xticks([])
    ax_camera.set_yticks([])
    ax_3d.set(title='3D point cloud', xlabel='X lateral (m)',
              ylabel='Y forward (m)', zlabel='Z vertical (m)',
              xlim=(-display_lateral_limit, display_lateral_limit),
              ylim=(-display_forward_limit, display_forward_limit), zlim=(-args.height_limit, args.height_limit))
    ax_3d.set_box_aspect((2 * display_lateral_limit, 2 * display_forward_limit, 2 * args.height_limit))
    ax_3d.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
    ax_xy.set(title='Vessel-centred coverage - XY', xlabel='X lateral (m)', ylabel='Y forward (m)',
              xlim=(-display_lateral_limit, display_lateral_limit),
              ylim=(-display_forward_limit, display_forward_limit))
    ax_xy.set_aspect('equal', adjustable='box')
    ax_yz.set(title='YZ - side', xlabel='Y forward (m)', ylabel='Z vertical (m)',
              xlim=(-display_forward_limit, display_forward_limit), ylim=(-args.height_limit, args.height_limit))
    ax_xz.set(title='XZ - front', xlabel='X lateral (m)', ylabel='Z vertical (m)',
              xlim=(-display_lateral_limit, display_lateral_limit), ylim=(-args.height_limit, args.height_limit))
    for ax in (ax_3d, ax_xy, ax_yz, ax_xz):
        ax.set_facecolor('white')
        ax.tick_params(colors='#222222')
        ax.xaxis.label.set_color('#222222')
        ax.yaxis.label.set_color('#222222')
        ax.title.set_color('#111111')
        ax.grid(color='#a8a8a8', alpha=0.85, linewidth=0.8)
    for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
    ax_3d.zaxis.label.set_color('#222222')
    ax_3d.zaxis.set_tick_params(colors='#222222')
    coverage_range = min(
        float(radar_layout.get("coverage_range_m", args.max_range)),
        display_lateral_limit,
        display_forward_limit,
    )
    vessel_length = float(radar_layout.get("vessel_length_m", 10.5))
    vessel_beam = float(radar_layout.get("vessel_beam_m", 3.0))
    radar_wedge_artists = {}
    radar_marker_artists = {}
    radar_label_artists = {}
    for source, pose in radar_poses.items():
        color_index = radar_color_indices[source]
        color = RADAR_COLORS[color_index]
        heading_deg = 90.0 + pose["yaw_deg"]
        half_fov = pose["fov_deg"] / 2.0
        wedge = Wedge(
            (pose["x_m"], pose["y_m"]),
            coverage_range,
            heading_deg - half_fov,
            heading_deg + half_fov,
            facecolor=color,
            edgecolor=color,
            linewidth=1.2,
            alpha=0.14,
            zorder=0.8,
        )
        ax_xy.add_patch(wedge)
        radar_wedge_artists[source] = wedge
        marker = ax_xy.scatter(
            [pose["x_m"]], [pose["y_m"]], marker="o", s=82,
            c=[color], edgecolors="white", linewidths=1.5, zorder=6,
        )
        radar_marker_artists[source] = marker
        label = ax_xy.annotate(
            f"R{color_index + 1}",
            (pose["x_m"], pose["y_m"]),
            xytext=(8, 7), textcoords="offset points",
            color=color, fontsize=10, fontweight="bold", zorder=7,
        )
        radar_label_artists[source] = label

    hull_vertices = np.asarray([
        (-vessel_beam / 2, -vessel_length * 0.45),
        (vessel_beam / 2, -vessel_length * 0.45),
        (vessel_beam / 2, vessel_length * 0.28),
        (vessel_beam * 0.32, vessel_length * 0.42),
        (0.0, vessel_length * 0.5),
        (-vessel_beam * 0.32, vessel_length * 0.42),
        (-vessel_beam / 2, vessel_length * 0.28),
    ], dtype=float)
    hull = Polygon(
        hull_vertices,
        closed=True,
        facecolor="#dbe5ed",
        edgecolor="#50687a",
        linewidth=1.5,
        zorder=3,
    )
    ax_xy.add_patch(hull)
    ax_xy.text(
        0.0, 0.0, "VESSEL",
        ha="center", va="center", fontsize=8, color="#334b5c",
        fontweight="bold", zorder=7,
    )
    ax_3d.scatter([0], [0], [0], marker="^", s=65, c="black")
    if replaying:
        initial_status = (f'CSV replay | {replay_path.name} | '
                          'Space: pause/resume | Left/Right: step | +/-: speed')
    else:
        initial_status = f'CTLRR-540 raw | waiting for frames | source IPs: auto | CSV: {args.csv}'
    status = fig.suptitle(initial_status, color='#111111')
    reset_button_ax = fig.add_axes([0.02, 0.025, 0.13, 0.045])
    reset_button = Button(reset_button_ax, 'Reset 3D view',
                          color='#e8e8e8', hovercolor='#d0d0d0')
    replay_button_ax = fig.add_axes([0.16, 0.025, 0.16, 0.045])
    replay_button = Button(replay_button_ax, 'Return to live' if replaying else 'Open CSV replay...',
                           color='#e8e8e8', hovercolor='#d0d0d0')
    fov_button_ax = fig.add_axes([0.33, 0.025, 0.15, 0.045])
    fov_button = Button(fov_button_ax, 'Show FOV grid',
                        color='#e8e8e8', hovercolor='#d0d0d0')
    layout_edit_button_ax = fig.add_axes([0.49, 0.025, 0.18, 0.045])
    layout_edit_button = Button(layout_edit_button_ax, 'Edit radar positions',
                                color='#e8e8e8', hovercolor='#d0d0d0')
    record_button_ax = fig.add_axes([0.68, 0.025, 0.30, 0.045])
    record_start_label = 'Start CSV recording' if not camera_enabled else 'Start CSV + camera recording'
    record_button = Button(record_button_ax, record_start_label,
                           color='#e8e8e8', hovercolor='#d0d0d0')
    record_button.label.set_fontsize(8)
    if replaying:
        record_button_ax.set_visible(False)
    recording_label = 'CSV replay' if replaying else 'not recording'
    status_message = ''
    layout_message = ''
    layout_edit_mode = False
    dragging_radar_source = None
    fov_artists = []
    fov_visible = False

    def toggle_recording(_):
        nonlocal status_message
        if recording.is_set():
            recording.clear()
            record_button.label.set_text(record_start_label)
            return

        try:
            import tkinter as tk
            from tkinter import simpledialog
        except ImportError as exc:
            status_message = f'Could not open recording name prompt: {exc}'
            print(status_message, flush=True)
            return

        root = None
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            bag_name = simpledialog.askstring(
                'Name recording',
                'Enter a name for this recording:',
                initialvalue=f'radar_capture_{time.strftime("%Y%m%d_%H%M%S")}',
                parent=root,
            )
        except tk.TclError as exc:
            status_message = f'Could not open recording name prompt: {exc}'
            print(status_message, flush=True)
            return
        finally:
            if root is not None:
                root.destroy()

        if bag_name is None:
            return
        bag_name = bag_name.strip()
        if bag_name.lower().endswith('.csv'):
            bag_name = bag_name[:-4]
        bag_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', bag_name).rstrip(' .')
        if not bag_name or bag_name in ('.', '..'):
            status_message = 'Recording name must contain at least one valid filename character.'
            print(status_message, flush=True)
            return
        if bag_name.upper().split('.')[0] in {
            'CON', 'PRN', 'AUX', 'NUL',
            *(f'COM{i}' for i in range(1, 10)),
            *(f'LPT{i}' for i in range(1, 10)),
        }:
            status_message = f'"{bag_name}" is reserved by Windows; choose another recording name.'
            print(status_message, flush=True)
            return

        output_directory = args.recordings_root / bag_name
        output_path = output_directory / f'{bag_name}.csv'
        if output_directory.exists():
            status_message = f'Recording folder already exists: {output_directory}'
            print(status_message, flush=True)
            return
        args.csv = output_path
        recording.set()
        record_button.label.set_text('Starting recording...')
        status_message = ''

    def reset_3d_view(_):
        ax_3d.set_xlim(-display_lateral_limit, display_lateral_limit)
        ax_3d.set_ylim(-display_forward_limit, display_forward_limit)
        ax_3d.set_zlim(-args.height_limit, args.height_limit)
        ax_3d.set_box_aspect((2 * display_lateral_limit, 2 * display_forward_limit, 2 * args.height_limit))
        ax_3d.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
        ax_xy.set_xlim(-display_lateral_limit, display_lateral_limit)
        ax_xy.set_ylim(-display_forward_limit, display_forward_limit)
        ax_yz.set_xlim(-display_forward_limit, display_forward_limit)
        ax_yz.set_ylim(-args.height_limit, args.height_limit)
        ax_xz.set_xlim(-display_lateral_limit, display_lateral_limit)
        ax_xz.set_ylim(-args.height_limit, args.height_limit)
        if fov_visible:
            draw_fov_grid()
        fig.canvas.draw_idle()

    def draw_fov_grid():
        nonlocal fov_artists
        for artist in fov_artists:
            artist.remove()
        fov_artists = []
        if not fov_visible:
            return

        max_range = args.max_range
        az_limit = math.radians(HORIZONTAL_FOV_DEGREES)
        el_limit = math.radians(VERTICAL_FOV_DEGREES)
        radial = np.linspace(0, max_range, 100)
        azimuths = np.linspace(-az_limit, az_limit, 121)
        elevations = np.linspace(-el_limit, el_limit, 61)
        grid_color = '#606060'
        x_limits = ax_3d.get_xlim()
        y_limits = ax_3d.get_ylim()
        z_limits = ax_3d.get_zlim()

        def plot_3d_fov_line(x, y, z):
            in_view = (
                (x_limits[0] <= x) & (x <= x_limits[1]) &
                (y_limits[0] <= y) & (y <= y_limits[1]) &
                (z_limits[0] <= z) & (z <= z_limits[1])
            )
            fov_artists.append(ax_3d.plot(
                np.where(in_view, x, np.nan),
                np.where(in_view, y, np.nan),
                np.where(in_view, z, np.nan),
                color=grid_color, alpha=0.48, linewidth=0.8,
            )[0])

        for azimuth in np.radians(np.arange(
                -HORIZONTAL_FOV_DEGREES, HORIZONTAL_FOV_DEGREES + 1, 15)):
            for elevation in (-el_limit, 0.0, el_limit):
                horizontal_range = radial * math.cos(elevation)
                x = horizontal_range * math.sin(azimuth)
                y = horizontal_range * math.cos(azimuth)
                z = radial * math.sin(elevation)
                plot_3d_fov_line(x, y, z)
            x = radial * math.sin(azimuth)
            y = radial * math.cos(azimuth)
            fov_artists.append(ax_xy.plot(
                x, y, color=grid_color, alpha=0.65, linewidth=0.8
            )[0])

        for distance in np.arange(10.0, max_range + 0.1, 10.0):
            for elevation in (-el_limit, 0.0, el_limit):
                x = distance * math.cos(elevation) * np.sin(azimuths)
                y = distance * math.cos(elevation) * np.cos(azimuths)
                z = np.full_like(azimuths, distance * math.sin(elevation))
                plot_3d_fov_line(x, y, z)
            x = distance * np.sin(azimuths)
            y = distance * np.cos(azimuths)
            fov_artists.append(ax_xy.plot(
                x, y, color=grid_color, alpha=0.65, linewidth=0.8
            )[0])

        for elevation in np.radians(np.arange(
                -VERTICAL_FOV_DEGREES, VERTICAL_FOV_DEGREES + 1, 5)):
            y = radial * math.cos(elevation)
            z = radial * math.sin(elevation)
            fov_artists.append(ax_yz.plot(
                y, z, color=grid_color, alpha=0.65, linewidth=0.8
            )[0])
        for distance in np.arange(10.0, max_range + 0.1, 10.0):
            y = distance * np.cos(elevations)
            z = distance * np.sin(elevations)
            fov_artists.append(ax_yz.plot(
                y, z, color=grid_color, alpha=0.65, linewidth=0.8
            )[0])

    def toggle_fov_grid(_):
        nonlocal fov_visible
        fov_visible = not fov_visible
        fov_button.label.set_text('Hide FOV grid' if fov_visible else 'Show FOV grid')
        draw_fov_grid()
        fig.canvas.draw_idle()

    def on_scroll(event):
        key = str(getattr(event, 'key', '')).lower()
        modifiers = getattr(event, 'modifiers', ()) or ()
        control_pressed = (
            'ctrl' in key or 'control' in key or
            any(str(modifier).lower() in ('ctrl', 'control') for modifier in modifiers)
        )
        if not control_pressed or event.inaxes not in (ax_3d, ax_xy, ax_yz, ax_xz):
            return
        step = getattr(event, 'step', 0)
        if not step:
            step = 1 if event.button == 'up' else -1
        scale = 0.8 ** abs(step) if step > 0 else 1.25 ** abs(step)

        if event.inaxes is ax_3d:
            for get_limits, set_limits in (
                (ax_3d.get_xlim, ax_3d.set_xlim),
                (ax_3d.get_ylim, ax_3d.set_ylim),
                (ax_3d.get_zlim, ax_3d.set_zlim),
            ):
                lower, upper = get_limits()
                set_limits(lower * scale, upper * scale)
        else:
            for get_limits, set_limits in (
                (event.inaxes.get_xlim, event.inaxes.set_xlim),
                (event.inaxes.get_ylim, event.inaxes.set_ylim),
            ):
                lower, upper = get_limits()
                anchor = 0.0
                set_limits(
                    anchor + (lower - anchor) * scale,
                    anchor + (upper - anchor) * scale,
                )
        if fov_visible:
            draw_fov_grid()
        fig.canvas.draw_idle()

    def toggle_replay(_):
        nonlocal replaying, replay_path, replay_cancel, replay_worker
        nonlocal replay_events, replay_commands, replay_frames, replay_ready
        nonlocal replay_loading, replay_error, replay_generation, replay_pending
        nonlocal replay_index, replay_last_index, replay_speed, replay_playing
        nonlocal replay_elapsed, replay_started, replay_base_ns, worker
        nonlocal recording_label, status_message
        nonlocal display_lateral_limit, display_forward_limit
        if replaying:
            replay_cancel.set()
            if replay_worker is not None:
                replay_worker.join(timeout=0.2)
            replay_worker = None
            replaying = False
            display_lateral_limit = args.lateral_limit
            display_forward_limit = args.forward_limit
            replay_path = None
            replay_events = queue.Queue(maxsize=4)
            replay_commands = queue.Queue(maxsize=1)
            replay_frames = []
            replay_ready = False
            replay_loading = False
            replay_error = ''
            replay_generation = 0
            replay_pending = None
            replay_index = 0
            replay_last_index = -1
            replay_speed = 1.0
            replay_playing = False
            replay_elapsed = 0.0
            replay_base_ns = 0
            replay_cancel = threading.Event()
            history.clear()
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            start_live_receiver()
            reset_3d_view(None)
            recording_label = 'not recording'
            record_button.label.set_text(record_start_label)
            record_button_ax.set_visible(True)
            replay_button.label.set_text('Open CSV replay...')
            status_message = ''
            status.set_text(f'CTLRR-540 raw | waiting for frames | CSV: {args.csv}')
            fig.canvas.draw_idle()
            return

        if recording.is_set():
            status_message = 'Stop recording before opening a replay.'
            return
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as exc:
            status_message = f'Could not open CSV picker: {exc}'
            return

        root = None
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            initial_directory = args.csv.parent
            if not initial_directory.is_dir():
                initial_directory = Path(__file__).resolve().parent
            selected = filedialog.askopenfilename(
                parent=root,
                title='Select point-cloud CSV to replay',
                initialdir=str(initial_directory),
                filetypes=(('CSV files', '*.csv'), ('All files', '*.*')),
            )
        except tk.TclError as exc:
            status_message = f'Could not open CSV picker: {exc}'
            return
        finally:
            if root is not None:
                root.destroy()
        if not selected:
            return

        replay_cancel.set()
        replay_cancel = threading.Event()
        if worker is not None:
            receiver_stop.set()
            worker.join(timeout=1)
            worker = None
        replay_path = Path(selected)
        replay_events = queue.Queue(maxsize=4)
        replay_commands = queue.Queue(maxsize=1)
        replay_frames = []
        replay_ready = False
        replay_loading = True
        replay_error = ''
        replay_generation = 0
        replay_pending = None
        replay_index = 0
        replay_last_index = -1
        replay_speed = 1.0
        replay_playing = False
        replay_elapsed = 0.0
        replay_started = time.monotonic()
        replay_base_ns = 0
        history.clear()
        replaying = True
        display_lateral_limit = max(args.lateral_limit, args.max_range)
        display_forward_limit = max(args.forward_limit, args.max_range)
        reset_3d_view(None)
        record_button_ax.set_visible(False)
        replay_button.label.set_text('Return to live')
        status_message = ''
        replay_worker = threading.Thread(
            target=replay_reader,
            args=(replay_path, replay_events, replay_commands, stop, replay_cancel),
            daemon=True,
        )
        replay_worker.start()
        status.set_text(f'REPLAY | indexing {replay_path.name} in background...')
        fig.canvas.draw_idle()

    def update(_):
        nonlocal sc_3d, recording_label, camera_image, camera_status
        nonlocal replay_index, replay_last_index, replay_elapsed, replay_playing
        nonlocal replay_frames, replay_ready, replay_loading, replay_error
        nonlocal replay_base_ns, replay_pending, replay_started
        while True:
            try:
                state, message = status_queue.get_nowait()
            except queue.Empty:
                break
            if state == 'recording':
                recording_label = f'recording to {message}'
                record_button.label.set_text('Stop recording')
            elif state == 'stopped':
                recording_label = 'not recording'
                record_button.label.set_text(record_start_label)
            else:
                recording_label = f'CSV error: {message}'
                record_button.label.set_text(record_start_label)
        while True:
            try:
                camera_state, camera_message = camera_status_queue.get_nowait()
            except queue.Empty:
                break
            if camera_state in ('ready', 'recording', 'saved'):
                camera_status = 'recording' if camera_state == 'recording' else 'connected'
                if camera_state == 'saved':
                    print(f'[CAMERA] {camera_message}', flush=True)
            elif camera_state == 'error':
                camera_status = 'unavailable'
                camera_placeholder.set_text(camera_message)
                print(f'[CAMERA ERROR] {camera_message}', flush=True)
            elif camera_state == 'closed':
                if camera_status != 'unavailable':
                    camera_status = 'closed'
        latest_camera_frame = None
        while True:
            try:
                latest_camera_frame = camera_preview_queue.get_nowait()
            except queue.Empty:
                break
        if latest_camera_frame is not None:
            if camera_image is None:
                camera_image = ax_camera.imshow(latest_camera_frame)
                camera_placeholder.set_visible(False)
            else:
                camera_image.set_data(latest_camera_frame)
            ax_camera.set_title(f'USB camera · {camera_status}', color='#111111')
        elif camera_status == 'unavailable':
            ax_camera.set_title('USB camera · unavailable', color='#111111')
        now = time.monotonic()
        if not replaying:
            while True:
                try:
                    history.append(q.get_nowait())
                except queue.Empty:
                    break
        else:
            while replay_pending is None:
                try:
                    event = replay_events.get_nowait()
                except queue.Empty:
                    break
                if event[0] == 'ready':
                    replay_frames = event[1]
                    replay_base_ns = replay_frames[0][0]
                    replay_ready = True
                    replay_loading = False
                    replay_started = now
                    replay_playing = True
                elif event[0] == 'error':
                    replay_error = event[1]
                    replay_loading = False
                elif event[1] == replay_generation:
                    replay_pending = (event[2], event[3])
            elapsed = replay_elapsed
            if replay_playing:
                elapsed += (now - replay_started) * replay_speed
            if replay_ready and replay_pending is not None:
                frame_index, frame = replay_pending
                frame_elapsed = max(0, frame[0] - replay_base_ns) / 1_000_000_000
                if frame_elapsed <= elapsed:
                    history.clear()
                    history.append((now, frame[1], frame[2], frame[4], frame[3]))
                    replay_last_index = frame_index
                    replay_index = frame_index + 1
                    replay_pending = None
            if replay_ready and replay_playing:
                last_elapsed = max(0, replay_frames[-1][0] - replay_base_ns) / 1_000_000_000
                if replay_last_index == len(replay_frames) - 1 and elapsed >= last_elapsed:
                    replay_elapsed = last_elapsed
                    replay_playing = False
        if not replaying:
            cutoff = now - args.history_ms / 1000.0
            while history and history[0][0] < cutoff:
                history.popleft()
        transformed_frames = []
        for _, source, _, frame_points, _ in history:
            block = np.asarray(frame_points, dtype=float)
            if block.size == 0:
                continue
            if block.ndim == 1:
                block = block.reshape(1, -1)
            transformed_frames.append(
                transform_points_to_vessel(block, radar_poses.get(source))
            )
        empty_columns = 3 if replaying else 10
        arr = (np.concatenate(transformed_frames, axis=0)
               if transformed_frames else np.empty((0, empty_columns)))
        point_sources = [source for _, source, _, frame_points, _ in history
                         for _ in range(len(frame_points))]
        source_indices = np.empty(0, dtype=int)
        if point_sources:
            for source in point_sources:
                if source not in radar_color_indices:
                    radar_color_indices[source] = len(radar_color_indices) % len(RADAR_COLORS)
            source_indices = np.fromiter(
                (radar_color_indices[source] for source in point_sources),
                dtype=int,
                count=len(point_sources),
            )
        point_count = len(arr)
        if point_count:
            if len(arr) > MAX_2D_DISPLAY_POINTS:
                display_indices = np.linspace(0, len(arr) - 1, MAX_2D_DISPLAY_POINTS, dtype=int)
                display_arr = arr[display_indices]
                display_colors = source_indices[display_indices]
            else:
                display_arr = arr
                display_colors = source_indices
            if len(display_arr) > MAX_3D_DISPLAY_POINTS:
                plot_indices = np.linspace(0, len(display_arr) - 1, MAX_3D_DISPLAY_POINTS, dtype=int)
                plot_arr = display_arr[plot_indices]
                plot_colors = display_colors[plot_indices]
            else:
                plot_arr = display_arr
                plot_colors = display_colors
            sc_3d._offsets3d = (plot_arr[:, 0], plot_arr[:, 1], plot_arr[:, 2])
            sc_3d.set_array(plot_colors)
            sc_xy.set_offsets(display_arr[:, [0, 1]])
            sc_yz.set_offsets(display_arr[:, [1, 2]])
            sc_xz.set_offsets(display_arr[:, [0, 2]])
            for scatter in (sc_xy, sc_yz, sc_xz, sc_3d):
                scatter.set_clim(-0.5, len(RADAR_COLORS) - 0.5)
            sc_xy.set_array(display_colors)
            sc_yz.set_array(display_colors)
            sc_xz.set_array(display_colors)
        else:
            empty = np.empty((0, 2))
            empty_1d = np.empty(0)
            sc_3d._offsets3d = (empty_1d, empty_1d, empty_1d)
            sc_3d.set_array(empty_1d)
            for sc in (sc_xy, sc_yz, sc_xz):
                sc.set_offsets(empty)
                sc.set_array(empty_1d)
        active_sources = list(dict.fromkeys(point_sources))
        source_legend = ', '.join(
            f'R{radar_color_indices[source] + 1}={source}' for source in active_sources
        ) or 'no radar source'
        unconfigured_sources = [source for source in active_sources if source not in radar_poses]
        if unconfigured_sources:
            source_note = (
                "POSE REQUIRED (untransformed): " + ", ".join(unconfigured_sources)
            )
        elif active_sources:
            pose_state = (
                "CALIBRATED VESSEL FRAME"
                if radar_layout["poses_calibrated"]
                else "ILLUSTRATIVE VESSEL FRAME - calibrate radar_layout.json"
            )
            source_note = f"{pose_state} | {source_legend}"
        else:
            source_note = "waiting for radar sources"
        if replaying:
            if replay_error:
                status.set_text(f'REPLAY ERROR | {replay_error}')
            elif replay_loading:
                status.set_text(f'REPLAY | indexing {replay_path.name} in background...')
            elif replay_ready and replay_last_index >= 0:
                playback_state = 'PLAYING' if replay_playing else 'PAUSED'
                if replay_last_index == len(replay_frames) - 1 and not replay_playing:
                    playback_state = 'ENDED'
                latest = replay_frames[replay_last_index]
                status.set_text(
                    f'REPLAY | frame {replay_last_index + 1}/{len(replay_frames)} '
                    f'({latest[2]}) | {point_count} points | {playback_state} at {replay_speed:g}x '
                    f'| {source_note} | Space pause/resume | Left/Right step | +/- speed'
                )
            elif replay_ready:
                status.set_text(f'REPLAY | ready: {replay_path.name}')
            else:
                status.set_text(f'REPLAY | opening {replay_path.name}')
        elif history:
            latest = history[-1]
            status.set_text(f'CTLRR-540 raw | frame {latest[2]} | {point_count} points | '
                            f'{args.history_ms} ms accumulation | valid={latest[4]} | {source_note} | {recording_label}')
        else:
            status.set_text(f'CTLRR-540 raw | waiting for frames | {recording_label}')
        if status_message:
            status.set_text(f'{status.get_text()} | {status_message}')
        if layout_message:
            status.set_text(f'{status.get_text()} | {layout_message}')
        artists = [sc_xy, sc_yz, sc_xz, sc_3d, status]
        if camera_image is not None:
            artists.append(camera_image)
        return artists

    def toggle_layout_edit(_):
        nonlocal layout_edit_mode, layout_message
        layout_edit_mode = not layout_edit_mode
        if layout_edit_mode:
            layout_edit_button.label.set_text("Finish position edit")
            ax_xy.set_title("Drag radar markers along the hull edge; release to save")
            layout_message = "Position editing enabled"
        else:
            layout_edit_button.label.set_text("Edit radar positions")
            ax_xy.set_title("Vessel-centred coverage - XY")
            layout_message = ""
        fig.canvas.draw_idle()

    def save_radar_layout():
        raw_radars = radar_layout.setdefault("radars", {})
        for source, pose in radar_poses.items():
            raw_pose = raw_radars.setdefault(source, {})
            raw_pose.update({
                "x_m": pose["x_m"],
                "y_m": pose["y_m"],
                "z_m": pose["z_m"],
                "yaw_deg": pose["yaw_deg"],
            })
        temporary_path = args.layout.with_suffix(args.layout.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8", newline="") as layout_file:
            json.dump(radar_layout, layout_file, indent=2)
            layout_file.write("\n")
        temporary_path.replace(args.layout)

    def on_close(_):
        stop.set()
        receiver_stop.set()
        replay_cancel.set()
        camera_stop.set()

    fig.canvas.mpl_connect('close_event', on_close)
    reset_button.on_clicked(reset_3d_view)
    fov_button.on_clicked(toggle_fov_grid)
    layout_edit_button.on_clicked(toggle_layout_edit)
    record_button.on_clicked(toggle_recording)
    replay_button.on_clicked(toggle_replay)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    animation = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    dragging_3d = False

    def request_replay_frame(frame_index):
        nonlocal replay_generation, replay_pending, replay_index
        nonlocal replay_last_index, replay_elapsed, replay_playing
        replay_generation += 1
        while True:
            try:
                replay_commands.get_nowait()
            except queue.Empty:
                break
        replay_commands.put_nowait((replay_generation, frame_index))
        replay_pending = None
        replay_index = frame_index
        replay_last_index = -1
        replay_elapsed = max(
            0, replay_frames[frame_index][0] - replay_base_ns
        ) / 1_000_000_000
        replay_playing = False
        history.clear()

    def on_key_press(event):
        nonlocal replay_index, replay_last_index, replay_speed
        nonlocal replay_elapsed, replay_started, replay_playing
        if not replaying or not replay_ready:
            return
        now = time.monotonic()
        if event.key in (' ', 'space'):
            if replay_playing:
                replay_elapsed += (now - replay_started) * replay_speed
                replay_playing = False
            else:
                if replay_last_index == len(replay_frames) - 1:
                    request_replay_frame(0)
                replay_started = now
                replay_playing = True
        elif event.key in ('left', 'right'):
            current_index = replay_last_index if replay_last_index >= 0 else replay_index
            step = -1 if event.key == 'left' else 1
            target_index = min(max(current_index + step, 0), len(replay_frames) - 1)
            request_replay_frame(target_index)
        elif event.key in ('+', '=', 'up'):
            position = replay_elapsed
            if replay_playing:
                position += (now - replay_started) * replay_speed
            replay_speed = min(4.0, replay_speed * 2.0)
            replay_elapsed = position
            replay_started = now
        elif event.key in ('-', 'down'):
            position = replay_elapsed
            if replay_playing:
                position += (now - replay_started) * replay_speed
            replay_speed = max(0.25, replay_speed / 2.0)
            replay_elapsed = position
            replay_started = now

    fig.canvas.mpl_connect('key_press_event', on_key_press)

    def on_mouse_press(event):
        nonlocal dragging_3d, dragging_radar_source
        if event.button != 1:
            return
        if layout_edit_mode and event.inaxes is ax_xy:
            if event.x is None or event.y is None:
                return
            candidates = []
            for source, pose in radar_poses.items():
                marker_x, marker_y = ax_xy.transData.transform((pose["x_m"], pose["y_m"]))
                candidates.append((
                    math.hypot(event.x - marker_x, event.y - marker_y),
                    source,
                ))
            if candidates:
                distance, source = min(candidates)
                if distance <= 18:
                    dragging_radar_source = source
                    animation.event_source.stop()
                    return
        if event.inaxes is ax_3d:
            dragging_3d = True
            animation.event_source.stop()

    def on_mouse_motion(event):
        nonlocal layout_message
        if dragging_radar_source is None or event.inaxes is not ax_xy:
            return
        if event.xdata is None or event.ydata is None:
            return
        source = dragging_radar_source
        x_m, y_m = nearest_point_on_polygon_boundary(
            (event.xdata, event.ydata), hull_vertices
        )
        pose = radar_poses[source]
        pose["x_m"] = x_m
        pose["y_m"] = y_m
        radar_marker_artists[source].set_offsets(np.asarray([[x_m, y_m]]))
        radar_label_artists[source].set_position((x_m, y_m))

        old_wedge = radar_wedge_artists[source]
        wedge = Wedge(
            (x_m, y_m),
            coverage_range,
            90.0 + pose["yaw_deg"] - pose["fov_deg"] / 2.0,
            90.0 + pose["yaw_deg"] + pose["fov_deg"] / 2.0,
            facecolor=RADAR_COLORS[radar_color_indices[source]],
            edgecolor=RADAR_COLORS[radar_color_indices[source]],
            linewidth=1.2,
            alpha=0.14,
            zorder=0.8,
        )
        old_wedge.remove()
        ax_xy.add_patch(wedge)
        radar_wedge_artists[source] = wedge
        layout_message = f"Moving R{radar_color_indices[source] + 1}; release to save"
        fig.canvas.draw_idle()

    def on_mouse_release(_event):
        nonlocal dragging_3d, dragging_radar_source, status_message, layout_message
        if dragging_radar_source is not None:
            source = dragging_radar_source
            dragging_radar_source = None
            try:
                save_radar_layout()
                status_message = ""
                layout_message = f"Saved R{radar_color_indices[source] + 1} position to {args.layout.name}"
            except OSError as exc:
                layout_message = f"Could not save radar layout: {exc}"
            animation.event_source.start()
        elif dragging_3d:
            dragging_3d = False
            animation.event_source.start()

    layout_edit_button.on_clicked(toggle_layout_edit)
    fig.canvas.mpl_connect('button_press_event', on_mouse_press)
    fig.canvas.mpl_connect('motion_notify_event', on_mouse_motion)
    fig.canvas.mpl_connect('button_release_event', on_mouse_release)
    if replaying:
        replay_worker = threading.Thread(
            target=replay_reader,
            args=(replay_path, replay_events, replay_commands, stop, replay_cancel),
            daemon=True,
        )
        replay_worker.start()
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        receiver_stop.set()
        replay_cancel.set()
        camera_stop.set()
        plt.close(fig)
        if worker is not None:
            worker.join(timeout=2)
        if replay_worker is not None:
            replay_worker.join(timeout=2)
        if camera_worker is not None:
            camera_worker.join(timeout=2)
        del animation


if __name__ == '__main__':
    main()
