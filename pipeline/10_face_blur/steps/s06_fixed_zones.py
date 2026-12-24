#!/usr/bin/env python3
"""Stage 10 step 06: black out the image zones where a face can enter the frame.

The step 04 mask follows detected faces, and a face the detectors miss (cut by the frame edge, tilted)
stays visible while the scan still reports it clean. This step paints fixed solid zones on every frame,
on top of the step 04 output, for the cameras where that happened. Zones are x1,y1,x2,y2 at 1920x1080.

Where the head also crosses the keys, a larger zone all the time would hide the hand. --timed gives a
JSON file {stem: [[t1, t2, x1, y1, x2, y2], ...]} of zones painted between two clip times only.

    python s06_fixed_zones.py --src-dir IN --dst-dir OUT --list stems.txt [--timed t.json] [--jobs 5]
"""
import argparse, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZONES = {
    ("240828", "Left"): [(1200, 850, 1920, 1080)],
    ("240828", "Right"): [(0, 0, 490, 220)],
    ("240828", "RightLow"): [(280, 0, 880, 170)],
    ("240523", "Left"): [(1330, 690, 1920, 1080), (1560, 0, 1920, 700)],     # second: staff in the background
    ("240523", "Right"): [(0, 470, 330, 620), (0, 610, 480, 1080)],
}


def probe(f):
    """(width, height, start_time, duration) and the presentation time of every video packet."""
    q = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "csv=p=0", "-show_entries"]
    head = subprocess.run(q + ["stream=width,height,start_time,duration", str(f)], capture_output=True, text=True).stdout.split()
    pts = subprocess.run(q + ["packet=pts_time", str(f)], capture_output=True, text=True).stdout.replace(",", "").split()
    w, h, start, dur = head[0].split(",")[:4]
    return int(w), int(h), float(start), float(dur), sorted(map(float, pts))


def same_clock(a, b, tol=0.002) -> bool:
    return (len(a[4]) == len(b[4]) and abs(a[3] - b[3]) < tol
            and all(abs(x - y) < tol for x, y in zip(a[4], b[4])))


def one(src: Path, dst: Path, timed=()) -> str:
    """Encode the masked picture alone, then mux it back at the source's start time with the source audio.
    Ships only if every frame keeps its time stamp."""
    if dst.exists():
        return "skip"
    ds, view = src.name.split("_")[0], src.stem.rsplit("_", 1)[1]
    info = probe(src)
    if info[:2] != (1920, 1080):
        return f"FAIL {src.name}: {info[:2]}"
    boxes = ",".join(f"drawbox={a}:{b}:{c - a}:{d - b}:black:fill" for a, b, c, d in ZONES[ds, view])
    boxes += "".join(f",drawbox={a}:{b}:{c - a}:{d - b}:black:fill:enable='between(t,{t1:.3f},{t2:.3f})'"
                     for t1, t2, a, b, c, d in timed)                    # t runs from 0, after setpts
    pic, tmp = dst.with_suffix(".pic.mp4"), dst.with_suffix(".part.mp4")
    ff = ["ffmpeg", "-y", "-v", "error", "-nostdin"]
    r = subprocess.run(ff + ["-threads", "2", "-i", str(src), "-map", "0:v:0", "-vf", "setpts=PTS-STARTPTS," + boxes,
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "4",
                             "-pix_fmt", "yuv420p", str(pic)], capture_output=True, text=True)
    if not r.returncode:
        r = subprocess.run(ff + ["-itsoffset", f"{info[2]:.6f}", "-i", str(pic), "-i", str(src), "-map", "0:v:0",
                                 "-map", "1:a?", "-c", "copy", "-movflags", "+faststart", str(tmp)],
                           capture_output=True, text=True)
    pic.unlink(missing_ok=True)
    if r.returncode:
        return f"FAIL {src.name}: {r.stderr[-300:]}"
    out = probe(tmp)
    if not same_clock(info, out):
        return f"FAIL {src.name}: clock {info[2:4]} n={len(info[4])} -> {out[2:4]} n={len(out[4])}"
    tmp.rename(dst)
    return "ok"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--dst-dir", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True, help="one clip stem per line")
    ap.add_argument("--timed", type=Path, help="JSON of extra zones per clip and time interval")
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    a.dst_dir.mkdir(parents=True, exist_ok=True)
    stems = a.list.read_text().split()
    timed = json.loads(a.timed.read_text()) if a.timed else {}
    bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, m in enumerate(ex.map(lambda s: one(a.src_dir / f"{s}.mp4", a.dst_dir / f"{s}.mp4", timed.get(s, ())), stems), 1):
            bad += m.startswith("FAIL")
            if m.startswith("FAIL") or i % 50 == 0 or i == len(stems):
                print(i, len(stems), m, flush=True)
    sys.exit(bool(bad))
