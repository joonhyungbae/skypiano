#!/usr/bin/env python3
"""Stage 10 step 07: close the short gaps of the step 04 mosaic over time.

Step 04 cuts the head shape out of every frame on its own (--head-shape). The shape can shrink for a few
frames, and part of the head is then sharp although it is masked just before and just after. The coverage
check of step 04 looks at the detected face boxes only and still passes. This step reads the mosaic back
from the picture, cell by cell on the 24 px grid, by comparing the clip with the unmasked clip it was made
from. A cell masked within GAP frames before and within GAP frames after a frame is masked in that frame
too, and every masked cell is held for PAD more frames on both sides.

    python s07_hold_mask.py --raw-dir CUT --src-dir IN --dst-dir OUT --list stems.txt --report r.json [--jobs 12]
    ... --scan-only        report the gaps, write no clip

Report per clip: frames, and gaps = [frame, cells, x, y, w, h] of the largest exposed patch (>= MIN_CELLS).
"""
import argparse, json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s06_fixed_zones import probe, same_clock

CELL, GW, GH = 24, 80, 45
GAP, PAD, MIN_CELLS = 30, 4, 6
TEX, MIN_MASK = 2.0, 8          # least mean texture of a judged cell; least judged cells of one mosaic patch


def cells(x):
    return cv2.resize(x, (GW, GH), interpolation=cv2.INTER_AREA)


def state(raw, out):
    """Per cell: (mosaic, exposed, black). Judged only where the raw cell has texture (tex): a mosaic cell has lost
    it (the clip equals the cell mean), an exposed cell still has it. Encoder noise on flat cells is neither."""
    f, g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(cells(f), (GW * CELL, GH * CELL), interpolation=cv2.INTER_NEAREST)
    k = 1 / CELL ** 2
    m = lambda a: (lambda i: (i[1:, 1:] - i[:-1, 1:] - i[1:, :-1] + i[:-1, :-1]) * k)(cv2.integral(a)[::CELL, ::CELL].astype(np.float64))
    er, em, tex, lum = m(cv2.absdiff(g, f)), m(cv2.absdiff(g, big)), m(cv2.absdiff(f, big)), m(g)
    black = (lum < 3) & (er > 2)
    mosaic = (tex >= TEX) & (em < .45 * tex) & (er > .6 * tex) & ~black
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mosaic.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    big_enough = np.array([False] + [(mosaic & (lab == i)).sum() >= MIN_MASK for i in range(1, n)])
    return mosaic & big_enough[lab], (tex >= TEX) & (er < .4 * tex) & (em > .6 * tex) & ~black, black


def lead(raw, out):
    """1 if the clip has one more frame than the raw clip and it sits in front (a trimmed clip), else 0."""
    a, b = cv2.VideoCapture(str(raw)), cv2.VideoCapture(str(out))
    if b.get(cv2.CAP_PROP_FRAME_COUNT) - a.get(cv2.CAP_PROP_FRAME_COUNT) != 1:
        return 0
    F, G = [a.read()[1] for _ in range(120)], [b.read()[1] for _ in range(121)]
    d = [sum(float(cv2.absdiff(F[i], G[i + k]).mean()) for i in range(0, 120, 5)) for k in (0, 1)]
    return int(d[1] < d[0])


def scan(raw, out):
    a, b = cv2.VideoCapture(str(raw)), cv2.VideoCapture(str(out))
    C, X, B = [], [], []
    extra = b.get(cv2.CAP_PROP_FRAME_COUNT) - a.get(cv2.CAP_PROP_FRAME_COUNT) == 1
    front = lead(raw, out)
    if front:
        b.read()
    while True:
        (p, f), (q, g) = a.read(), b.read()
        if not (p and q):
            break
        c, x, k = state(f, g)
        C.append(c), X.append(x), B.append(k)
    if p != q and not extra:
        raise ValueError(f"frame counts differ: {out}")
    if extra:                                                    # the unpaired frame takes its neighbour's state
        for L in (C, X, B):
            L.insert(0, L[0]) if front else L.append(L[-1])
    return np.array(C), np.array(X), np.array(B), b.get(cv2.CAP_PROP_FPS)


def near(C, w, side):
    """True where C holds in one of the w frames before (side=-1) or after (side=1), or in the frame itself."""
    n = len(C)
    cs = np.concatenate([np.zeros((1, GH, GW), np.int32), np.cumsum(C, 0, dtype=np.int32)])
    t = np.arange(n)
    lo, hi = (np.maximum(0, t - w), t + 1) if side < 0 else (t, np.minimum(n, t + w + 1))
    return cs[hi] > cs[lo]


def closed(C):
    m = near(C, GAP, -1) & near(C, GAP, 1)                       # gaps between two masked moments
    m |= near(C, PAD, -1) | near(C, PAD, 1)
    k = np.ones((3, 3), np.uint8)                                 # flat cells read as neither: fill the holes
    return np.array([cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_CLOSE, k) for x in m]).astype(bool)


def gaps(C, X, B):
    A = C | B
    hold = near(A, GAP, -1) & near(A, GAP, 1) & X
    ev = []
    for t in np.flatnonzero(hold.any((1, 2))):
        n, _, st, _ = cv2.connectedComponentsWithStats(hold[t].astype(np.uint8), connectivity=8)
        j = 1 + int(st[1:, 4].argmax())
        if st[j, 4] >= MIN_CELLS:
            ev.append([int(t), int(st[j, 4])] + [int(v) * CELL for v in st[j, :4]])
    return ev


def write(src, dst, M, fps):
    info = probe(src)
    # Some cuts skip a few frame times at the very end. Those stamps are carried over one by one.
    odd = [(i, t) for i, t in enumerate(info[4]) if abs(t - info[4][0] - i / fps) > .002]
    expr = "PTS"
    for i, t in odd:
        expr = f"if(eq(N\\,{i})\\,round({t - info[4][0]:.6f}/TB)\\,{expr})"
    stamps = ["-vf", f"settb=1/60000,setpts={expr}", "-vsync", "0", "-enc_time_base", "1:60000"] if odd else []
    pic, tmp = dst.with_suffix(".pic.mp4"), dst.with_suffix(".part.mp4")
    ff = ["ffmpeg", "-y", "-v", "error", "-nostdin"]
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080",
                          "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                          "-threads", "2", *stamps, "-pix_fmt", "yuv420p", str(pic)], stdin=subprocess.PIPE)
    c = cv2.VideoCapture(str(src))
    for m in M:
        _, g = c.read()
        if m.any():
            big = cv2.resize(cells(g), (GW * CELL, GH * CELL), interpolation=cv2.INTER_NEAREST)
            k = cv2.resize(m.astype(np.uint8), (GW * CELL, GH * CELL), interpolation=cv2.INTER_NEAREST) > 0
            g[k] = big[k]
        p.stdin.write(g.tobytes())
    p.stdin.close()
    ok = p.wait() == 0
    if ok:
        r = subprocess.run(ff + ["-itsoffset", f"{info[2]:.6f}", "-i", str(pic), "-i", str(src), "-map", "0:v:0",
                                 "-map", "1:a?", "-c", "copy", "-movflags", "+faststart", str(tmp)])
        ok = r.returncode == 0
    pic.unlink(missing_ok=True)
    new = probe(tmp) if ok else None
    if odd and ok:                                               # the source's stream duration leaves the skipped time out
        new = (*new[:3], info[3], new[4])
    if not ok or not same_clock(info, new):
        raise ValueError(f"encode or clock failed: {dst.name}")
    tmp.rename(dst)


def one(a):
    stem, raw, src, dst = a
    cv2.setNumThreads(1)
    try:
        C, X, B, fps = scan(raw / f"{stem}.mp4", src / f"{stem}.mp4")
        r = {"frames": len(C), "fps": fps, "gaps": gaps(C, X, B)}
        if dst is not None:
            M = closed(C)
            r["cells_added"] = round(float((M & ~C).mean()), 4)
            write(src / f"{stem}.mp4", dst / f"{stem}.mp4", M, fps)
        return stem, r
    except Exception as e:
        return stem, {"error": repr(e)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--dst-dir", type=Path)
    ap.add_argument("--list", type=Path, required=True, help="one clip stem per line")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--scan-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if a.dst_dir is None and not a.scan_only:
        ap.error("--dst-dir or --scan-only")
    if a.dst_dir and not a.scan_only:
        a.dst_dir.mkdir(parents=True, exist_ok=True)
    stems, D = a.list.read_text().split(), {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (s, r) in enumerate(ex.map(one, [(s, a.raw_dir, a.src_dir, None if a.scan_only else a.dst_dir) for s in stems]), 1):
            D[s] = r
            if i % 50 == 0 or i == len(stems):
                print(i, len(stems), "with gaps", sum(bool(x.get("gaps")) for x in D.values()), "errors", sum("error" in x for x in D.values()), flush=True)
                a.report.write_text(json.dumps(D))
    sys.exit(any("error" in x for x in D.values()))
