"""CTLRR-540 experimental live point-cloud visualizer and recorder.

WARNING: XYZ is reconstructed from vendor range/angle fields (radians).
Raw-frame tail ID semantics remain unverified. Frames with matching point/packet
counts but mismatched tail IDs are displayed as PROVISIONAL, never as valid.
No vendor tracking or DBSCAN is performed.
"""
import argparse
import csv
import math
import queue
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

MAGIC = 0x4354
ENVELOPE = struct.Struct('<HIHH')
POINT_PREFIX = struct.Struct('<BBbbHH7f')  # first 36 bytes of 72-byte record
RAW_HEADER_MIN = 28
RAW_TAIL_MIN = 11
DEFAULT_3D_ELEVATION = 30
DEFAULT_3D_AZIMUTH = -60
CSV_COLUMNS = [
    'host_time_ns', 'source_ip', 'frame_id', 'radar_frame_id', 'frame_valid',
    'x', 'y', 'z', 'range_m', 'azimuth_deg', 'elevation_deg', 'velocity_mps',
    'snr', 'rcs', 'using',
]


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
              f'CSV recording target: {args.csv}', flush=True)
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--interface', default='192.168.195.5')
    p.add_argument('--group', default='224.0.2.6')
    p.add_argument('--port', type=int, default=51277)
    p.add_argument('--point-stride', type=int, default=72)
    p.add_argument('--max-range', type=float, default=50.0)
    p.add_argument('--history-ms', type=int, default=250)
    p.add_argument('--csv', type=Path, default=None,
                   help='CSV output path (default: raw points/raw_points_live_<timestamp>.csv)')
    p.add_argument('--show-incomplete', action='store_true')
    p.add_argument('--allow-tail-mismatch', action=argparse.BooleanOptionalAction, default=True,
                   help='PROVISIONAL: display frames with matching counts but mismatched tail ID')
    p.add_argument('--lateral-limit', type=float, default=10.0)
    p.add_argument('--forward-limit', type=float, default=20.0)
    p.add_argument('--height-limit', type=float, default=5.0)
    args = p.parse_args()
    if args.csv is None:
        args.csv = (Path(__file__).resolve().parent / 'raw points' /
                    f'raw_points_live_{time.strftime("%Y%m%d_%H%M%S")}.csv')
    q = queue.Queue(maxsize=16)
    stop = threading.Event()
    recording = threading.Event()
    status_queue = queue.Queue()
    worker = threading.Thread(target=receiver, args=(args, q, stop, recording, status_queue), daemon=True)
    worker.start()
    history = deque()

    fig = plt.figure(figsize=(17, 10))
    fig.patch.set_facecolor('#171717')
    grid = fig.add_gridspec(3, 2, width_ratios=(2.4, 1))
    ax_3d = fig.add_subplot(grid[:, 0], projection='3d')
    ax_xy = fig.add_subplot(grid[0, 1])
    ax_yz = fig.add_subplot(grid[1, 1])
    ax_xz = fig.add_subplot(grid[2, 1])
    fig.subplots_adjust(left=0.05, right=0.97, top=0.92, bottom=0.1, wspace=0.28, hspace=0.38)
    sc_xy = ax_xy.scatter([], [], s=12, c=[], cmap='viridis', vmin=-args.height_limit, vmax=args.height_limit)
    sc_yz = ax_yz.scatter([], [], s=12, color='#3167A0')
    sc_xz = ax_xz.scatter([], [], s=12, color='#3167A0')
    sc_3d = None
    ax_3d.set(title='3D point cloud', xlabel='X lateral (m)',
              ylabel='Y forward (m)', zlabel='Z vertical (m)',
              xlim=(-args.lateral_limit, args.lateral_limit),
              ylim=(0, args.forward_limit), zlim=(-args.height_limit, args.height_limit))
    ax_3d.set_box_aspect((2 * args.lateral_limit, args.forward_limit, 2 * args.height_limit))
    ax_3d.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
    ax_xy.set(title='XY - top', xlabel='X lateral (m)', ylabel='Y forward (m)',
              xlim=(-args.lateral_limit, args.lateral_limit), ylim=(0, args.forward_limit))
    ax_yz.set(title='YZ - side', xlabel='Y forward (m)', ylabel='Z vertical (m)',
              xlim=(0, args.forward_limit), ylim=(-args.height_limit, args.height_limit))
    ax_xz.set(title='XZ - front', xlabel='X lateral (m)', ylabel='Z vertical (m)',
              xlim=(-args.lateral_limit, args.lateral_limit), ylim=(-args.height_limit, args.height_limit))
    for ax in (ax_3d, ax_xy, ax_yz, ax_xz):
        ax.set_facecolor('#101010')
        ax.tick_params(colors='#dddddd')
        ax.xaxis.label.set_color('#dddddd')
        ax.yaxis.label.set_color('#dddddd')
        ax.title.set_color('#eeeeee')
        ax.grid(color='#52645b', alpha=0.65)
    ax_3d.zaxis.label.set_color('#dddddd')
    ax_3d.zaxis.set_tick_params(colors='#dddddd')
    ax_xy.scatter([0], [0], marker='^', s=65, c='black', zorder=5)
    ax_3d.scatter([0], [0], [0], marker='^', s=65, c='black')
    status = fig.suptitle(f'CTLRR-540 raw | waiting for frames | CSV: {args.csv}', color='#eeeeee')
    reset_button_ax = fig.add_axes([0.12, 0.025, 0.16, 0.045])
    reset_button = Button(reset_button_ax, 'Reset 3D view',
                          color='#303030', hovercolor='#505050')
    save_button_ax = fig.add_axes([0.32, 0.025, 0.21, 0.045])
    save_button = Button(save_button_ax, 'Save diagram...',
                         color='#303030', hovercolor='#505050')
    record_button_ax = fig.add_axes([0.58, 0.025, 0.27, 0.045])
    record_button = Button(record_button_ax, 'Start CSV + diagram recording',
                           color='#303030', hovercolor='#505050')
    recording_label = 'not recording'
    save_status = ''
    diagram_directory = args.csv.parent / f'{args.csv.stem}_diagrams'
    diagram_recording = False
    diagram_count = 0
    last_diagram_time = 0.0

    def toggle_recording(_):
        if recording.is_set():
            recording.clear()
            record_button.label.set_text('Start CSV + diagram recording')
        else:
            recording.set()
            record_button.label.set_text('Starting recording...')

    def reset_3d_view(_):
        ax_3d.set_xlim(-args.lateral_limit, args.lateral_limit)
        ax_3d.set_ylim(0, args.forward_limit)
        ax_3d.set_zlim(-args.height_limit, args.height_limit)
        ax_3d.set_box_aspect((2 * args.lateral_limit, args.forward_limit, 2 * args.height_limit))
        ax_3d.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
        fig.canvas.draw_idle()

    def save_diagram(_):
        nonlocal save_status
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as exc:
            save_status = f'Diagram save error: {exc}'
            print(save_status, flush=True)
            return

        root = None
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            initial_directory = args.csv.parent
            if not initial_directory.is_dir():
                initial_directory = Path(__file__).resolve().parent
            output = filedialog.asksaveasfilename(
                parent=root,
                title='Save point cloud diagram',
                initialdir=str(initial_directory),
                initialfile=f'point_cloud_{time.strftime("%Y%m%d_%H%M%S")}.png',
                defaultextension='.png',
                filetypes=(('PNG image', '*.png'),),
                confirmoverwrite=True,
            )
        except tk.TclError as exc:
            save_status = f'Diagram save error: {exc}'
            print(save_status, flush=True)
            return
        finally:
            if root is not None:
                root.destroy()

        if not output:
            return
        save_path = Path(output)
        if save_path.suffix.lower() != '.png':
            save_path = save_path.with_suffix('.png')
        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, format='png', dpi=100, facecolor=fig.get_facecolor())
            save_status = f'Diagram saved: {save_path}'
            print(save_status, flush=True)
        except OSError as exc:
            save_status = f'Diagram save error: {exc}'
            print(save_status, flush=True)

    def update(_):
        nonlocal sc_3d, recording_label, diagram_recording, save_status
        nonlocal diagram_count, last_diagram_time
        while True:
            try:
                state, message = status_queue.get_nowait()
            except queue.Empty:
                break
            if state == 'recording':
                try:
                    diagram_directory.mkdir(parents=True, exist_ok=True)
                    diagram_recording = True
                    recording_label = f'recording to {message}; PNG diagrams: {diagram_directory}'
                    record_button.label.set_text('Stop recording')
                    print(f'[DIAGRAM] saving one PNG/second to {diagram_directory}', flush=True)
                except OSError as exc:
                    recording.clear()
                    diagram_recording = False
                    recording_label = f'Diagram error: {exc}'
                    record_button.label.set_text('Start CSV + diagram recording')
                    print(f'[DIAGRAM ERROR] {exc}', flush=True)
            elif state == 'stopped':
                diagram_recording = False
                if not recording_label.startswith('Diagram error:'):
                    recording_label = 'not recording'
                record_button.label.set_text('Start CSV + diagram recording')
            else:
                recording_label = f'CSV error: {message}'
                diagram_recording = False
                record_button.label.set_text('Start CSV + diagram recording')
        while True:
            try:
                history.append(q.get_nowait())
            except queue.Empty:
                break
        cutoff = time.monotonic() - args.history_ms / 1000.0
        while history and history[0][0] < cutoff:
            history.popleft()
        points = [pt for _, _, _, frame_points, _ in history for pt in frame_points]
        if points:
            arr = np.asarray(points, dtype=float)
            if sc_3d is not None:
                sc_3d.remove()
            sc_3d = ax_3d.scatter(arr[:, 0], arr[:, 1], arr[:, 2], s=12,
                                  c=arr[:, 2], cmap='viridis',
                                  vmin=-args.height_limit, vmax=args.height_limit)
            sc_xy.set_offsets(arr[:, [0, 1]])
            sc_yz.set_offsets(arr[:, [1, 2]])
            sc_xz.set_offsets(arr[:, [0, 2]])
            sc_xy.set_array(arr[:, 2])
        else:
            empty = np.empty((0, 2))
            if sc_3d is not None:
                sc_3d.remove()
                sc_3d = None
            for sc in (sc_xy, sc_yz, sc_xz):
                sc.set_offsets(empty)
            sc_xy.set_array(np.array([]))
        if history:
            latest = history[-1]
            status.set_text(f'CTLRR-540 raw | frame {latest[2]} | {len(points)} points | '
                            f'{args.history_ms} ms accumulation | valid={latest[4]} | {recording_label}')
        else:
            status.set_text(f'CTLRR-540 raw | waiting for frames | {recording_label}')
        if save_status:
            status.set_text(f'{status.get_text()} | {save_status}')
        if diagram_recording and history and time.monotonic() - last_diagram_time >= 1.0:
            diagram_path = diagram_directory / f'point_cloud_{diagram_count:06d}.png'
            try:
                fig.savefig(diagram_path, dpi=100, facecolor=fig.get_facecolor())
                diagram_count += 1
                last_diagram_time = time.monotonic()
            except OSError as exc:
                recording.clear()
                diagram_recording = False
                recording_label = f'Diagram error: {exc}'
                record_button.label.set_text('Start CSV + diagram recording')
                status.set_text(f'CTLRR-540 raw | {recording_label}')
                print(f'[DIAGRAM ERROR] {exc}', flush=True)
        artists = [sc_xy, sc_yz, sc_xz, status]
        if sc_3d is not None:
            artists.append(sc_3d)
        return artists

    def on_close(_):
        stop.set()

    fig.canvas.mpl_connect('close_event', on_close)
    reset_button.on_clicked(reset_3d_view)
    save_button.on_clicked(save_diagram)
    record_button.on_clicked(toggle_recording)
    animation = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        plt.close(fig)
        worker.join(timeout=2)
        del animation


if __name__ == '__main__':
    main()
