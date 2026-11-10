
import argparse
import socket
import struct
from typing import NamedTuple, List, Optional, Dict, Tuple

PORT = 51277
MULTICAST_GROUP = '224.0.2.6'
LOCAL_INTERFACE_IP = '192.168.195.5'

DATA_TYPE_STATUS = 0x01
DATA_TYPE_TRACKED_TARGETS = 0x11
# DATA_TYPE_TRACKED_TARGETS = 0x21
UDP_HEADER_VAL = 0x4354

UDP_FRAME_HEADER_FORMAT = "<HIHH"
TRACK_TARGET_FORMAT = "<QIB44fH6B"
STATUS_HEADER_FORMAT = "<BBHIQ"
STATUS_LENGTH = 88

LOG_FILE = 'raw_radar_data.bin'
TXT_LOG_FILE = 'radar_points.txt'
TRACK_CSV_FILE = 'track_points.csv'


class TrackedTarget(NamedTuple):
    track_id: int
    track_status: str
    object_type: str
    distance: float
    radial_speed: float
    pos_x: float
    pos_y: float
    yaw: float
    angle: float
    heigh_angle: float
    snr: float
    center_offset: float
    obj_length: float
    obj_width: float
    obj_height: float
    acc_x: float
    acc_y: float
    acc_z: float
    rcs: float
    vx: float
    vy: float
    vz: float
    handing_angle: float
    yawrate: float
    raw_x: float
    raw_y: float
    raw_z: float
    cx: float
    cy: float
    cz: float
    xlim0: float
    xlim1: float
    ylim0: float
    ylim1: float
    zlim0: float
    zlim1: float
    obj_obstacle_prob: float
    obj_exist_prob: float
    rms: List[float]
    weight: int
    motion_pattern: int
    raw_obj_type: int
    send_id: int
    priority: int
    chsn_num: int
    state_word: int
    tra_value_word: int
    tra_obj_class: int


class RadarStatus(NamedTuple):
    version: int
    operational_mode: int
    frame_id: int
    timestamp: int


OBJECT_TYPE_MAP: Dict[int, str] = {
    0: "UNKNOWN",
    1: "FOUR_WHEELER",
    2: "TWO_WHEELER",
    3: "PEDESTRIAN",
}


def parse_track_data(data_bytes: bytes) -> List[TrackedTarget]:
    track_size = struct.calcsize(TRACK_TARGET_FORMAT)
    tracks: List[TrackedTarget] = []

    if len(data_bytes) < track_size:
        return []

    num_tracks = len(data_bytes) // track_size
    remainder = len(data_bytes) - num_tracks * track_size
    if remainder != 0:
        print(
            f"[TRACK] payload len={len(data_bytes)}, elem_size={track_size}, "
            f"remainder={remainder} bytes -> tail ignored",
        )

    for i in range(num_tracks):
        start = i * track_size
        track_slice = data_bytes[start:start + track_size]

        try:
            unpacked = struct.unpack(TRACK_TARGET_FORMAT, track_slice)

            (
                state_word,
                tra_value_word,
                tra_obj_class,
                distance,
                speed,
                yaw,
                angle,
                heigh_angle,
                snr,
                center_offset,
                obj_length,
                obj_width,
                obj_height,
                acc_x,
                acc_y,
                acc_z,
                rcs,
                vx,
                vy,
                vz,
                handing_angle,
                yawrate,
                x,
                y,
                z,
                cx,
                cy,
                cz,
                xlim0,
                xlim1,
                ylim0,
                ylim1,
                zlim0,
                zlim1,
                obj_obstacle_prob,
                obj_exist_prob,
                *rms,
                weight,
                motion_pattern,
                obj_type,
                send_id,
                priority,
                chsn_num,
                trk_id,
            ) = unpacked

            if distance == 0.0:
                continue

            status_code = (state_word >> 55) & 0xF
            track_status = f"S{status_code}"

            pos_x = y
            pos_y = x
            radial_speed = speed

            track = TrackedTarget(
                track_id=trk_id,
                track_status=track_status,
                object_type=OBJECT_TYPE_MAP.get(obj_type, "Unknown"),
                distance=distance,
                radial_speed=radial_speed,
                pos_x=pos_x,
                pos_y=pos_y,
                yaw=yaw,
                angle=angle,
                heigh_angle=heigh_angle,
                snr=snr,
                center_offset=center_offset,
                obj_length=obj_length,
                obj_width=obj_width,
                obj_height=obj_height,
                acc_x=acc_x,
                acc_y=acc_y,
                acc_z=acc_z,
                rcs=rcs,
                vx=vx,
                vy=vy,
                vz=vz,
                handing_angle=handing_angle,
                yawrate=yawrate,
                raw_x=x,
                raw_y=y,
                raw_z=z,
                cx=cx,
                cy=cy,
                cz=cz,
                xlim0=xlim0,
                xlim1=xlim1,
                ylim0=ylim0,
                ylim1=ylim1,
                zlim0=zlim0,
                zlim1=zlim1,
                obj_obstacle_prob=obj_obstacle_prob,
                obj_exist_prob=obj_exist_prob,
                rms=list(rms),
                weight=weight,
                motion_pattern=motion_pattern,
                raw_obj_type=obj_type,
                send_id=send_id,
                priority=priority,
                chsn_num=chsn_num,
                state_word=state_word,
                tra_value_word=tra_value_word,
                tra_obj_class=tra_obj_class,
            )
            tracks.append(track)
        except struct.error as e:
            print(f"Error unpacking track slice: {e}")
            continue

    return tracks


def parse_status_data(data_bytes: bytes) -> Optional[RadarStatus]:
    if len(data_bytes) < STATUS_LENGTH:
        return None

    try:
        version, op_mode, _reserved, frame_id, timestamp = struct.unpack(
            STATUS_HEADER_FORMAT,
            data_bytes[:struct.calcsize(STATUS_HEADER_FORMAT)],
        )

        return RadarStatus(
            version=version,
            operational_mode=op_mode,
            frame_id=frame_id,
            timestamp=timestamp,
        )
    except struct.error as e:
        print(f"Error unpacking status data: {e}")
        return None


def parse_udp_packet(
    data: bytes,
) -> Tuple[Optional[List[TrackedTarget]], Optional[RadarStatus]]:
    header_size = struct.calcsize(UDP_FRAME_HEADER_FORMAT)
    if len(data) < header_size:
        return None, None

    try:
        udp_header, seq, d_type, d_len = struct.unpack(
            UDP_FRAME_HEADER_FORMAT, data[:header_size]
        )
    except struct.error as e:
        print(f"Error unpacking UDP frame header: {e}, len={len(data)}")
        return None, None

    if udp_header != UDP_HEADER_VAL:
        return None, None

    if header_size + d_len > len(data):
        print(f"Invalid DataLength: d_len={d_len}, total={len(data)}")
        return None, None

    payload = data[header_size:header_size + d_len]

    if d_type == DATA_TYPE_TRACKED_TARGETS:
        return parse_track_data(payload), None
    if d_type == DATA_TYPE_STATUS:
        return None, parse_status_data(payload)
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Receive and log radar UDP data.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after recording this many non-empty tracked-target packets; default is unlimited.",
    )
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be at least 1.")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)

    log_file_handle = None
    txt_file_handle = None
    csv_file_handle = None

    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('0.0.0.0', PORT))

        group = socket.inet_aton(MULTICAST_GROUP)
        interface = socket.inet_aton(LOCAL_INTERFACE_IP)
        mreq = struct.pack('=4s4s', group, interface)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)

        log_file_handle = open(LOG_FILE, 'ab')
        txt_file_handle = open(TXT_LOG_FILE, 'w', encoding='utf-8')
        print(f"DECODED TARGET DATA IS BEING WRITTEN TO: {TXT_LOG_FILE}")

        csv_file_handle = open(TRACK_CSV_FILE, 'w', encoding='utf-8')
        csv_header = "CaptureFrame,ID,Distance,Speed,Angle,HeighAngle,X,Y,Z\n"
        csv_file_handle.write(csv_header)
        print(f"TRACK CSV IS BEING WRITTEN TO: {TRACK_CSV_FILE}")

        print("--- Radar Listener Ready ---")
        print(
            f"Listening on port {PORT} for tracked targets (0x{DATA_TYPE_TRACKED_TARGETS:02X}) "
            f"and status (0x{DATA_TYPE_STATUS:02X}).",
        )
        print(f"RAW DATA IS BEING APPENDED TO: {LOG_FILE}")

    except Exception as e:
        print(f"FATAL SETUP ERROR: {e}")
        if log_file_handle:
            log_file_handle.close()
        if txt_file_handle:
            txt_file_handle.close()
        if csv_file_handle:
            csv_file_handle.close()
        return

    sock.settimeout(1.0)
    capture_frame = 0

    try:
        while True:
            try:
                # data, address = sock.recvfrom(bufsize)
                data, addr = sock.recvfrom(65535) 

                if log_file_handle:
                    log_file_handle.write(data)

                tracks, status = parse_udp_packet(data)

                if tracks:
                    capture_frame += 1

                if tracks:
                    print("\n" + "=" * 70)
                    print(
                        f"TRACK DATA RECEIVED from {addr[0]} - "
                        f"{len(tracks)} objects",
                    )
                    print("=" * 80)
                    print(
                        f"{'ID':<6} {'Distance':<12} {'Speed':<12} {'Angle':<12} "
                        f"{'HeighAngle':<12} {'X':<12} {'Y':<12} {'Z':<12}",
                    )
                    print("-" * 80)
                    if txt_file_handle:
                        txt_file_handle.write("\n" + "=" * 80 + "\n")
                        txt_file_handle.write(
                            f"TRACK DATA RECEIVED from {addr[0]} - "
                            f"{len(tracks)} objects\n",
                        )
                        txt_file_handle.write("=" * 80 + "\n")
                        txt_file_handle.write(
                            f"{'ID':<6} {'Distance':<12} {'Speed':<12} {'Angle':<12} "
                            f"{'HeighAngle':<12} {'X':<12} {'Y':<12} {'Z':<12}\n",
                        )
                        txt_file_handle.write("-" * 80 + "\n")

                    for t in tracks:
                        print(
                            f"{t.track_id:<6} {t.distance:<12.2f} {t.radial_speed:<12.2f} {t.angle:<12.2f} "
                            f"{t.heigh_angle:<12.2f} {t.raw_x:<12.2f} {t.raw_y:<12.2f} {t.raw_z:<12.2f}",
                        )
                        if txt_file_handle:
                            txt_file_handle.write(
                                f"{t.track_id:<6} {t.distance:<12.2f} {t.radial_speed:<12.2f} {t.angle:<12.2f} "
                                f"{t.heigh_angle:<12.2f} {t.raw_x:<12.2f} {t.raw_y:<12.2f} {t.raw_z:<12.2f}\n",
                            )
                        if csv_file_handle:
                            csv_row = (
                                f"{capture_frame},{t.track_id},{t.distance:.6f},{t.radial_speed:.6f},{t.angle:.6f},"
                                f"{t.heigh_angle:.6f},{t.raw_x:.6f},{t.raw_y:.6f},{t.raw_z:.6f}\n"
                            )
                            csv_file_handle.write(csv_row)

                    if txt_file_handle:
                        txt_file_handle.flush()
                    if csv_file_handle:
                        csv_file_handle.flush()

                    if args.max_frames is not None and capture_frame >= args.max_frames:
                        print(f"Captured {capture_frame} frame(s); stopping as requested.")
                        break

                if status:
                    print("\n" + "#" * 50)
                    print(f"RADAR STATUS RECEIVED from {addr[0]}")
                    print("#" * 50)
                    print(f"Frame ID: {status.frame_id}")
                    print(f"Version: {status.version}")
                    print(f"Op Mode: {status.operational_mode}")
                    print(f"Timestamp: {status.timestamp}")

            except socket.timeout:
                pass
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"\nUnhandled Error: {e}")
    finally:
        print("\nListener closed.")
        sock.close()
        if log_file_handle:
            log_file_handle.close()
            print(f"Successfully closed log file: {LOG_FILE}")
        if txt_file_handle:
            txt_file_handle.close()
            print(f"Successfully closed txt log file: {TXT_LOG_FILE}")
        if csv_file_handle:
            csv_file_handle.close()
            print(f"Successfully closed csv file: {TRACK_CSV_FILE}")


if __name__ == "__main__":
    main()
