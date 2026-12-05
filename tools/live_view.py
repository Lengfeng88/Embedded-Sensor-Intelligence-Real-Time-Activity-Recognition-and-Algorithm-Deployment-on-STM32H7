#!/usr/bin/env python3
"""Show the classifier's decision as it arrives: one line per result frame (one per 2 s window).

    python3 tools/live_view.py /dev/ttyAMA0            # until Ctrl-C
    python3 tools/live_view.py /dev/ttyAMA0 60         # for 60 s
    python3 tools/live_view.py --file capture.bin      # decode a raw byte capture (for testing)

Class names and the expected tree id are read from App/classify/imu_tree.h next to this repo; if that
header does not match the tree in the firmware (different tree_id) a warning is printed, because then the
names may be wrong.  The class names are only a label for the index sent by the board.
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imu_proto as P  # noqa: E402

CPU_HZ = 400e6  # cycles field is the DWT cycle counter of the window computation


def read_header():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "App", "classify", "imu_tree.h")
    try:
        text = open(path, encoding="utf-8").read()
    except OSError:
        return None, None
    m = re.search(r"imu_class_name\[[^\]]*\]\s*=\s*\{(.*?)\};", text, re.S)
    names = re.findall(r'"([^"]*)"', m.group(1)) if m else None
    t = re.search(r"#define\s+IMU_TREE_ID\s+0x([0-9A-Fa-f]+)u?", text)
    return names, (int(t.group(1), 16) if t else None)


def chunks(args):
    if args.file:
        with open(args.file, "rb") as f:
            yield f.read()
        return
    import serial  # pyserial
    with serial.Serial(args.port, 115200, timeout=0.2) as ser:
        while True:
            yield ser.read(512)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?")
    ap.add_argument("seconds", nargs="?", type=float, default=None)
    ap.add_argument("--file")
    args = ap.parse_args()
    if not args.port and not args.file:
        ap.error("give a serial port or --file")

    names, header_id = read_header()
    dec = P.FrameDecoder()
    seen = 0
    counts = {}
    warned = False
    t0 = time.time()
    print("waiting for result frames (one per 2 s window)...", flush=True)
    try:
        for data in chunks(args):
            for _ in dec.feed(data):  # sample frames are consumed, only the results are shown
                pass
            if len(dec.results) < seen:
                seen = 0
            for r in dec.results[seen:]:
                name = names[r.cls] if names and 0 <= r.cls < len(names) else "class %d" % r.cls
                counts[name] = counts.get(name, 0) + 1
                lat_us = (r.ts_done_us - r.ts_last_us) & 0xFFFFFFFF
                print("%s  window %5d  %-8s  latency %5.2f ms  compute %5.2f ms%s" % (
                    time.strftime("%H:%M:%S"), r.win_seq, name, lat_us / 1000.0, r.cycles / CPU_HZ * 1000.0,
                    "  [SIMULATED TREE]" if r.flags & P.RESULT_FLAG_SIMULATED_TREE else ""), flush=True)
                if header_id is not None and r.tree_id != header_id and not warned:
                    warned = True
                    print("WARNING: board tree_id 0x%04X, header says 0x%04X: class names may not match the "
                          "firmware (re-flash, or update App/classify/imu_tree.h)" % (r.tree_id, header_id),
                          flush=True)
            seen = len(dec.results)
            if args.file:
                break
            if args.seconds is not None and time.time() - t0 >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    print("windows: " + (", ".join("%s=%d" % kv for kv in sorted(counts.items())) or "none"))


if __name__ == "__main__":
    main()
