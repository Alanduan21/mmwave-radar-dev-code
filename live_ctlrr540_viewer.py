"""Experimental CTLRR-540 RAW_TARGET_DATA live viewer.

Based on MRR_Ethernet_Matrix(2).xlsx, sheet '雷达数据结构'.
Only the stable prefix of each 0x11 record is decoded. The point stride and
angle units MUST be validated against a real capture before using measurements.
No vendor tracking, persistent tracking, or DBSCAN is performed here.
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

MAGIC = 0x4354
ENVELOPE = struct.Struct('<HIHH')
# All offsets below are relative to the 0x11 UDP payload (vendor positions are 1-based
# from the start of the UDP envelope; the envelope occupies 10 bytes).
# 0x11 point record: range at position 19 => offset 8, etc.
POINT_PREFIX = struct.Struct('<BBbbHH7f')  # 36 bytes: through firstvelocity
# Explicit stable offsets: range=8, velocity=12, azimuth=16, elevation=20,
# SNR=24, RCS=28, firstvelocity=32.
RAW_HEADER_MIN = 28  # bytes in payload (positions 11..38)
RAW_TAIL_MIN = 11    # bytes in payload (positions 11..21)


def parse_envelope(packet):
    if len(packet) < ENVELOPE.size:
        return None
    magic, seq, kind, n = ENVELOPE.unpack_from(packet)
    if magic != MAGIC or len(packet) < ENVELOPE.size + n:
        return None
    return seq, kind, packet[ENVELOPE.size:ENVELOPE.size + n]


def decode_points(payload, stride, angle_scale, max_range):
    if stride < POINT_PREFIX.size or len(payload) % stride:
        raise ValueError(f'0x11 payload={len(payload)} bytes incompatible with stride={stride}')
    result = []
    rejected = 0
    for off in range(0, len(payload), stride):
        using, txch, cidx, cdiidx, fftmag, doamag, rng, vel, az, el, snr, rcs, firstvel = POINT_PREFIX.unpack_from(payload, off)

        # Values unpacked from the radar record
        # Hypothesis: azimuth and elevation are in radians
        a = az
        e = el

        # Cartesian conversion
        x = rng * math.cos(e) * math.cos(a)
        y = rng * math.cos(e) * math.sin(a)
        z = rng * math.sin(e)

        # Convert to degrees only for CSV and display metadata
        az_deg = math.degrees(a)
        el_deg = math.degrees(e)

        result.append((
            x, y, z, rng,
            az_deg, el_deg,
            vel, snr, rcs, using
        ))

        if off == 0:
            print(
                f"[ANGLE DEBUG] "
                f"range={rng:.3f} m "
                f"az_rad={az:.6f} "
                f"az_deg={math.degrees(az):.2f} "
                f"el_rad={el:.6f} "
                f"el_deg={math.degrees(el):.2f}"
            )
    return result, rejected


def receiver(args, output, stop):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(('0.0.0.0', args.port))
    mreq = struct.pack('=4s4s', socket.inet_aton(args.group), socket.inet_aton(args.interface))
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
    sock.settimeout(0.5)
    current = {}  # source -> frame assembly
    counts = {}
    last_log = time.monotonic()
    with open(args.csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['host_time_ns','source_ip','frame_id','x','y','z','range_m','azimuth_deg','elevation_deg','velocity_mps','snr','rcs','using'])
        print(f'Listening on {args.group}:{args.port} via {args.interface}; CSV={args.csv}', flush=True)
        try:
            while not stop.is_set():
                try:
                    packet, addr = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                source = addr[0]
                envelope = parse_envelope(packet)
                if envelope is None:
                    continue
                seq, kind, payload = envelope
                counts[kind] = counts.get(kind, 0) + 1
                if kind == 0x10:
                    if len(payload) < RAW_HEADER_MIN:
                        print(f'[WARN] short 0x10 header {len(payload)} bytes')
                        continue
                    # Payload offsets based on vendor positions: count=3, udp count=7, frame_id=9, frame_time=13
                    npoints = struct.unpack_from('<I', payload, 3)[0]
                    npackets = struct.unpack_from('<H', payload, 7)[0]
                    frame_id = struct.unpack_from('<I', payload, 9)[0]
                    frame_time_us = struct.unpack_from('<I', payload, 13)[0]
                    if source in current:
                        print(f'[WARN] discarded unfinished frame {current[source]["id"]} from {source}')
                    current[source] = {'id': frame_id, 'expected_points': npoints, 'expected_packets': npackets,
                                       'frame_time_us': frame_time_us, 'packets': 0, 'points': [], 'bad': 0,
                                       'start_ns': time.monotonic_ns()}
                elif kind == 0x11:
                    frame = current.get(source)
                    if frame is None:
                        print(f'[WARN] 0x11 without 0x10 header from {source}, seq={seq}')
                        continue
                    frame['packets'] += 1
                    try:
                        pts, bad = decode_points(payload, args.point_stride, args.angle_scale, args.max_range)
                        frame['points'].extend(pts)
                        frame['bad'] += bad
                    except ValueError as e:
                        print(f'[WARN] {e}; check --point-stride against packet capture')
                        frame['bad'] += 1
                elif kind == 0x1F:
                    frame = current.pop(source, None)
                    if frame is None or len(payload) < RAW_TAIL_MIN:
                        continue
                    tail_count = struct.unpack_from('<I', payload, 3)[0]
                    tail_id = struct.unpack_from('<I', payload, 7)[0]
                    valid = (frame['id'] == tail_id and frame['expected_points'] == tail_count
                             and frame['packets'] == frame['expected_packets']
                             and len(frame['points']) + frame['bad'] == tail_count)
                    if not valid:
                        print(f'[WARN] incomplete/invalid frame {frame["id"]}: tail={tail_id}, '
                              f'header points={frame["expected_points"]}, tail points={tail_count}, '
                              f'decoded={len(frame["points"])}, rejected={frame["bad"]}, '
                              f'packets={frame["packets"]}/{frame["expected_packets"]}')
                        if not args.show_incomplete:
                            continue
                    host_ns = time.time_ns()
                    for p in frame['points']:
                        writer.writerow([host_ns, source, frame['id'], *p])
                    f.flush()
                    try:
                        output.put_nowait((time.monotonic(), source, frame['id'], frame['points'], valid))
                    except queue.Full:
                        try: output.get_nowait()
                        except queue.Empty: pass
                        output.put_nowait((time.monotonic(), source, frame['id'], frame['points'], valid))
                    if time.monotonic() - last_log > 2:
                        print(f'[FRAME] id={frame["id"]} points={len(frame["points"])} '
                              f'valid={valid} frame_time_us={frame["frame_time_us"]} types={counts}', flush=True)
                        last_log = time.monotonic()
        finally:
            try: sock.setsockopt(socket.IPPROTO_IP, socket.IP_DROP_MEMBERSHIP, mreq)
            except OSError: pass
            sock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--interface', default='192.168.195.5')
    p.add_argument('--group', default='224.0.2.6')
    p.add_argument('--port', type=int, default=51277)
    p.add_argument('--point-stride', type=int, default=72,help='0x11 record size inferred from captured payloads')
    p.add_argument('--angle-scale', type=float, default=0.1, help='Vendor table indicates 0.1 degrees per angle unit; verify with target')
    p.add_argument('--max-range', type=float, default=50)
    p.add_argument('--history-ms', type=int, default=250)
    p.add_argument('--csv', type=Path, default=Path('raw_points_live.csv'))
    p.add_argument('--show-incomplete', action='store_true')
    args = p.parse_args()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    q = queue.Queue(maxsize=8)
    stop = threading.Event()
    worker = threading.Thread(target=receiver, args=(args,q,stop), daemon=True)
    worker.start()
    history = deque()
    fig, ax = plt.subplots(figsize=(8, 7))
    scatter = ax.scatter([], [], s=12, c=[], cmap='viridis', vmin=-1, vmax=3)
    ax.scatter([0],[0], marker='^', s=90, c='black')
    # ax.set_xlim(-args.max_range, args.max_range)
    # ax.set_ylim(0, args.max_range)

    ### temp 

    ax.set_xlim(-10, 10)
    ax.set_ylim(0, 20)

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Y lateral (m) [provisional sign]')
    ax.set_ylabel('X forward (m) [provisional axis]')
    ax.grid(alpha=0.2)
    info = ax.set_title('Waiting for complete 0x10/0x11/0x1F frame ...')
    def update(_):
        while True:
            try: history.append(q.get_nowait())
            except queue.Empty: break
        cutoff = time.monotonic() - args.history_ms / 1000
        while history and history[0][0] < cutoff: history.popleft()
        points = [pt for _, _, _, arr, _ in history for pt in arr]
        if points:
            import numpy as np
            arr = np.asarray(points)
            scatter.set_offsets(arr[:, [1,0]])
            scatter.set_array(arr[:, 2])
        else:
            import numpy as np
            scatter.set_offsets(np.empty((0,2)))
            scatter.set_array(np.array([]))
        if history:
            latest = history[-1]
            info.set_text(f'CTLRR-540 raw points | frame {latest[2]} | {len(points)} pts | '
                          f'{args.history_ms} ms accumulation | valid={latest[4]}')
        return scatter, info
    ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop.set()
        worker.join(timeout=2)

if __name__ == '__main__':
    main()
