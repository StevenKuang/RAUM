#!/usr/bin/env python3
"""Capture or replay the original iPhone PhoneStreamer protocol."""
import argparse
from datetime import datetime
from pathlib import Path
import socket

from streaming.phone import Recorder, receive, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record", help="Save RGB, raw/synchronized IMU and exact wire packets")
    record.add_argument("--host", default="0.0.0.0")
    record.add_argument("--port", type=int, default=9999)
    record.add_argument("--output", type=Path,
                        default=Path("data/iphone") / datetime.now().strftime("%Y%m%d_%H%M%S"))
    play = sub.add_parser("replay", help="Send a saved packets.bin to a capture/live receiver")
    play.add_argument("packets", type=Path)
    play.add_argument("--host", default="127.0.0.1")
    play.add_argument("--port", type=int, default=9999)
    play.add_argument("--speed", type=float, default=1.0, help="0: as fast as the receiver accepts")
    args = parser.parse_args()
    if args.command == "replay":
        if args.speed < 0:
            parser.error("--speed cannot be negative")
        replay(args.packets, args.host, args.port, args.speed)
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(f"Listening on {args.host}:{args.port}; waiting for PhoneStreamer", flush=True)
        try:
            conn, address = server.accept()
            recorder = Recorder(args.output)
            print(f"Connected: {address}; recording to {recorder.directory}", flush=True)
            with conn:
                receive(conn, recorder)
            print(f"Saved {recorder.counts}", flush=True)
        except KeyboardInterrupt:
            print("Stopped.", flush=True)


if __name__ == "__main__":
    main()
