"""
Stage 12: the clock offset of every released video clip.

A clip is cut by its own clock, not the audio / MIDI / motion one:

    video_offset_s = the time on the MIDI clock (= audio, = motion frame time)
                     shown by frame 0 of the clip;  MIDI t = clip t + video_offset_s

It is measured, never assumed: the clip's own audio track is cross-correlated
with the performance's audio.wav (cut on the MIDI clock) -- an onset envelope at
200 Hz over +-MAX_LAG_S, refined on the 8 kHz waveform within +-10 ms. A blurred
clip (Stage 10) carries no audio, so its unblurred Stage 04 twin, cut at the
same window, is measured. The camera's own audio-to-picture skew is not part of
the value.

240828 clips were cut by SMPTE timecode (04_piece_split/steps/s05_slice_piece_videos.py)
with the timecode difference used as seconds into the source file. The decks run
29.97 fps non-drop timecode, so a timecode second is 1.001 real seconds and the
cut lands 1 ms early per second into the source file, on top of a constant per
camera. Their offsets therefore follow

    video_offset_s = a(view) + b(view) * (seconds into the source file)

fitted per view on the clips whose measurement agrees with it (|residual| <=
AGREE_S, refit until stable). A clip keeps its measured value when it agrees
with the fit (method "audio"); where the correlation failed (short repetitive
drills, quiet passages) the fit stands in (method "model").

Elsewhere (220819, 240523 clips were placed by audio correlation) there is no
rule to fall back on, and a 240523 take can sit more than a second off, so only
measurements are used: a whole-clip peak >= MIN_PEAK ("audio"); for a weak one,
SEG_S pieces of a long clip measured on their own, kept when SEG_AGREE of them
agree within AGREE_S ("audio_segments"); or a weak measurement that another view
of the same performance confirms within AGREE_S ("audio_views"). A clip none of
these settles is left without a value ("unmeasured"; videos.csv leaves it
empty) rather than given a guess.

Output: Data/Pipeline/12_release/video_offsets.csv
    source_path      the released clip (as manifest.csv lists it)
    measured_path    the clip whose audio was measured
    view             Top | Left | Right | RightLow
    video_offset_s   see above
    method           audio | model | audio_segments | audio_views | unmeasured
    measured_s       the raw measurement (empty when it failed)
    ncc_peak         correlation peak over its mean level
    model_s          the 240828 fit at this clip (empty elsewhere)

Usage (from the repository root):
    python pipeline/12_release/measure_video_offsets.py --version 0.3.15 [--workers 6]
        [--only 240523 ...]   measure these sessions again, keep the other rows
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

OUT = Path("Data/Pipeline/12_release/video_offsets.csv")
SR = 8000
ENV_HZ = 200
MAX_LAG_S = 2.0
FINE_S = 0.010
MIN_PEAK = 6.0
AGREE_S = 0.030
SEG_S = 40.0                      # piece length for measure_segments
SEG_PEAK = 5.0
SEG_AGREE = 3
NDF_RATE = 1.001                  # real seconds per 29.97 fps non-drop timecode second
VIEW_OF = {"top.mp4": "Top", "left.mp4": "Left", "right.mp4": "Right", "right_low.mp4": "RightLow"}


# ── measurement ──

def _mp4_audio(path: str) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, np.float32).astype(float)


def _wav(path: str) -> np.ndarray:
    y, sr = sf.read(path, always_2d=True)
    g = gcd(SR, sr)
    return resample_poly(y.mean(1), SR // g, sr // g)


def _onset_env(y: np.ndarray, hop: int) -> np.ndarray:
    n = len(y) // hop
    e = np.log1p(1e3 * np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1)))
    d = np.diff(e, prepend=e[0]).clip(0)
    return (d - d.mean()) / (d.std() + 1e-9)


def measure(clip: str, wav: str) -> tuple[float, float] | None:
    """(video_offset_s, ncc_peak) of `clip` against `wav`, or None without audio."""
    v, w = _mp4_audio(clip), _wav(wav)
    if len(v) < SR or len(w) < SR:
        return None
    hop = SR // ENV_HZ
    a, b = _onset_env(w, hop), _onset_env(v, hop)
    c = fftconvolve(a, b[::-1], mode="full")
    zero, L = len(b) - 1, int(MAX_LAG_S * ENV_HZ)
    seg = c[max(0, zero - L):zero + L + 1]
    k = int(np.argmax(seg))
    peak = float(seg[k] / (np.abs(seg).mean() + 1e-9))
    coarse = (k + max(0, zero - L) - zero) * hop
    m = int(FINE_S * SR)
    cw = fftconvolve(w / (w.std() + 1e-9), (v / (v.std() + 1e-9))[::-1], mode="full")
    z = len(v) - 1
    lo = max(0, z + coarse - m)
    fine = lo - z + int(np.argmax(np.abs(cw[lo:z + coarse + m + 1])))
    return fine / SR, peak                       # wav(t) ~ clip(t - lag): clip time s shows MIDI time s + lag


def measure_segments(clip: str, wav: str) -> float | None:
    """For a long clip whose whole-clip peak is weak: the offset of each SEG_S piece of the
    clip's audio against the whole audio.wav; kept when at least SEG_AGREE pieces lie within
    AGREE_S of their median."""
    v, w = _mp4_audio(clip), _wav(wav)
    n = int(SEG_S * SR)
    if len(v) < 2 * n:
        return None
    hop = SR // ENV_HZ
    a = _onset_env(w, hop)
    L = int(MAX_LAG_S * ENV_HZ)
    found = []
    for s0 in range(0, len(v) - n + 1, n):
        b = _onset_env(v[s0:s0 + n], hop)
        c = fftconvolve(a, b[::-1], mode="full")
        zero = len(b) - 1 + s0 // hop                 # piece placed where it sits in the clip
        lo, hi = max(0, zero - L), min(len(c), zero + L + 1)
        seg = c[lo:hi]
        k = int(np.argmax(seg))
        if seg[k] / (np.abs(seg).mean() + 1e-9) >= SEG_PEAK:
            found.append((k + lo - zero) * hop / SR)
    if not found:
        return None
    med = float(np.median(found))
    return med if sum(abs(x - med) <= AGREE_S for x in found) >= SEG_AGREE else None


def _job(a):
    rp, src, clip, wav = a
    try:
        r = measure(clip, wav)
        seg = measure_segments(clip, wav) if (r is None or r[1] < MIN_PEAK) else None
    except Exception:                              # unreadable clip: counted as a failed measurement
        r, seg = None, None
    return rp, src, clip, r, seg


# ── 240828 cut arithmetic (as s05_slice_piece_videos.py did it) ──

def _timecoded(vdir: Path) -> list[tuple[float, float]]:
    out = []
    for f in sorted(vdir.glob("*.mp4")):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream_tags=timecode:stream=duration", "-of", "json", str(f)], capture_output=True, text=True)
        try:
            s = json.loads(r.stdout)["streams"][0]
            hh, mm, ss, ff = map(int, re.split("[:;]", s["tags"]["timecode"]))
            out.append((hh * 3600 + mm * 60 + ss + ff / 60, float(s["duration"])))
        except (KeyError, IndexError, ValueError):
            continue
    return out


def cut_positions_240828() -> dict[tuple[str, str], float]:
    """(piece stem, view) -> seconds into its source file where s05 cut it (timecode seconds)."""
    pieces = json.load(open("Data/Pipeline/04_piece_split/240828/_pieces.json", encoding="utf-8"))
    files: dict[tuple, list] = {}
    maps: dict[str, dict] = {}
    out = {}
    for t in pieces:
        ts = t["trial_stem"]
        cohort, node = ts.split("_")[1:3]
        sess = f"{cohort}_{node}"
        if sess not in maps:
            m = json.load(open(f"Data/Pipeline/01_ingest/Normalized/240828/{sess}/_mapping.json", encoding="utf-8"))
            maps[sess] = {x["trial_stem"]: x for x in m["trials"]}
        tr = maps[sess].get(ts)
        if not tr or tr.get("session_start_sec") is None:
            continue
        for p in t.get("pieces") or []:
            start = tr["session_start_sec"] + p["start_sec"]
            dur = p["end_sec"] - p["start_sec"]
            for view in VIEW_OF.values():
                key = (sess, view)
                if key not in files:
                    vdir = Path(f"Data/Raw/240828/{cohort}/{node}/Video/{view}")
                    files[key] = _timecoded(vdir) if vdir.is_dir() else []
                for st, d in files[key]:
                    if st <= start and start + dur <= st + d:
                        out[(f"{ts}_p{p['piece_idx']}", view)] = start - st
                        break
    return out


# ── main ──

def unblurred(src: str) -> str:
    if "/10_face_blur/" in src:
        ds = src.split("/")[3]
        return f"Data/Pipeline/04_piece_split/{ds}/videos/{os.path.basename(src)}"
    return src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="release whose manifest lists the clips")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None, help="sessions to measure again (others kept)")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(f"Data/Release/v{args.version}/manifest.csv", encoding="utf-8")))
    audio = {os.path.dirname(r["release_path"]): r["source_path"] for r in rows if r["release_path"].endswith("/audio.wav")}
    jobs = []
    for r in rows:
        name = os.path.basename(r["release_path"])
        perf = os.path.dirname(r["release_path"])
        if name in VIEW_OF and perf in audio and (args.only is None or r["source_path"].split("/")[3] in args.only):
            jobs.append((r["release_path"], r["source_path"], unblurred(r["source_path"]), audio[perf]))
    print(f"{len(jobs)} clips")
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (rp, src, clip, m, seg) in enumerate(ex.map(_job, jobs, chunksize=4)):
            res.append(dict(release_path=rp, source_path=src, measured_path=clip,
                            view=VIEW_OF[os.path.basename(rp)], session=src.split("/")[3],
                            measured=m[0] if m else None, peak=m[1] if m else 0.0, segments=seg))
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)

    pos = cut_positions_240828()
    fits = {}
    for view in VIEW_OF.values():
        pts = []
        for r in res:
            if r["session"] == "240828" and r["view"] == view and r["measured"] is not None:
                stem = os.path.basename(r["source_path"]).rsplit("_", 1)[0]
                if (stem, view) in pos:
                    pts.append((pos[(stem, view)], r["measured"]))
        if len(pts) < 20:
            continue
        x, y = np.array(pts).T
        keep = np.ones(len(x), bool)
        for _ in range(10):
            A = np.c_[np.ones(keep.sum()), x[keep]]
            coef = np.linalg.lstsq(A, y[keep], rcond=None)[0]
            new = np.abs(y - (coef[0] + coef[1] * x)) <= AGREE_S
            if (new == keep).all():
                break
            keep = new
        fits[view] = coef
        print(f"240828 {view}: offset = {coef[0] * 1000:.1f} ms {coef[1] * 1000:+.3f} ms/s; "
              f"{keep.sum()}/{len(x)} measurements agree (resid std {np.std((y - coef[0] - coef[1] * x)[keep]) * 1000:.1f} ms)")

    by_perf = defaultdict(list)
    for r in res:
        by_perf[os.path.dirname(r["release_path"])].append(r)
    out = []
    for r in res:
        model = None
        if r["session"] == "240828":
            stem = os.path.basename(r["source_path"]).rsplit("_", 1)[0]
            if r["view"] in fits and (stem, r["view"]) in pos:
                a, b = fits[r["view"]]
                model = a + b * pos[(stem, r["view"])]
        if model is not None:
            ok = r["measured"] is not None and abs(r["measured"] - model) <= AGREE_S
            val, method = (r["measured"], "audio") if ok else (model, "model")
        elif r["measured"] is not None and r["peak"] >= MIN_PEAK:
            val, method = r["measured"], "audio"
        elif r["segments"] is not None:
            val, method = r["segments"], "audio_segments"
        else:
            # another view of the same performance measured within AGREE_S of this one
            others = [o["measured"] for o in by_perf[os.path.dirname(r["release_path"])]
                      if o is not r and o["measured"] is not None]
            if r["measured"] is not None and any(abs(r["measured"] - x) <= AGREE_S for x in others):
                val, method = r["measured"], "audio_views"
            else:
                val, method = None, "unmeasured"
        out.append(dict(source_path=r["source_path"], measured_path=r["measured_path"], view=r["view"],
                        video_offset_s="" if val is None else f"{val:.4f}", method=method,
                        measured_s="" if r["measured"] is None else f"{r['measured']:.4f}",
                        ncc_peak=f"{r['peak']:.1f}", model_s="" if model is None else f"{model:.4f}"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.only is not None and OUT.exists():
        done = {o["source_path"] for o in out}
        kept = [o for o in csv.DictReader(open(OUT, encoding="utf-8")) if o["source_path"] not in done]
        out = kept + out
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    cnt = defaultdict(lambda: defaultdict(int))
    out_by = {o["source_path"]: o for o in out}
    for r in res:
        o = out_by[r["source_path"]]
        cnt[(r["session"], r["view"])][o["method"]] += 1
    for k, v in sorted(cnt.items()):
        vals = [float(out_by[r["source_path"]]["video_offset_s"]) for r in res
                if (r["session"], r["view"]) == k and out_by[r["source_path"]]["video_offset_s"]]
        if not vals:
            print(f"{k[0]} {k[1]}: {dict(v)}")
            continue
        print(f"{k[0]} {k[1]}: {dict(v)}  median {np.median(vals) * 1000:.0f} ms, "
              f"5-95% {np.percentile(vals, 5) * 1000:.0f}..{np.percentile(vals, 95) * 1000:.0f} ms")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
