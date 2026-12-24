"""
Stage 12: the clock offset of every released video clip.

A clip runs on its camera's clock, not on the audio / MIDI / motion one. Two numbers tie them:

    MIDI t = clip t * clock_rate + video_offset_s

    video_offset_s = the time on the MIDI clock (= audio, = motion frame time) shown by frame 0 of
                     the clip
    clock_rate     = MIDI seconds per clip second: 1 for 220819, 1 / 1.001 for the 2024 sessions

The 2024 decks run 29.97 fps (NDF) and the audio, MIDI and motion count timecode seconds, each 1.001
seconds of the video files. The clips therefore fall behind by 1 ms per second: measured on the 143
clips of 240828 long enough to show it, -1000 ppm in every view (5-95%: -1072 to -973), and on
every 240523 take.

Everything is measured from the clip's own audio track. A blurred clip (Stage 10) carries no audio,
so its unblurred Stage 04 twin, cut at the same window, is measured. The camera's own
audio-to-picture skew is not part of the value.

240828: the clip's audio, put on the MIDI clock by clock_rate, is cross-correlated with the
performance's audio.wav -- an onset envelope at 200 Hz over +-MAX_LAG_S, refined on the 8 kHz
waveform within +-10 ms. The clips were cut by SMPTE timecode (04_piece_split/steps/
s05_slice_piece_videos.py) with the timecode difference used as seconds into the source file, so

    video_offset_s = a(view) + b(view) * (seconds into the source file),  b close to -1 ms/s

fitted per view on the clips whose measurement agrees with it (|residual| <= AGREE_S, refit until
stable). A clip keeps its measured value when it agrees with the fit (method "audio"); where the
correlation failed (short repetitive drills, quiet passages) the fit stands in (method "model").

220819, 240523: the clips of a take and view were cut from one camera recording placed on the take
once, so the offset is measured on the whole take (take_video_offsets.py, method "take_audio").
Up to 0.4.0 it was measured clip by clip, which put about one in ten clips of repetitive drills
more than 30 ms off and left 93 without a value. A clip whose take does not settle is left without a
value ("unmeasured"; videos.csv leaves it empty) rather than given a guess.

Output: Data/Pipeline/12_release/video_offsets.csv
    source_path      the released clip (as manifest.csv lists it)
    measured_path    the clip whose audio was measured
    view             Top | Left | Right | RightLow
    video_offset_s, clock_rate   see above
    method           audio | model | take_audio | unmeasured
    measured_s       240828: the raw measurement (empty when it failed)
    ncc_peak         240828: correlation peak over its mean level
    model_s          240828: the fit at this clip
    windows          take_audio: windows of the take that agree on the value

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from take_video_offsets import measure_takes  # noqa: E402

OUT = Path("Data/Pipeline/12_release/video_offsets.csv")
SR = 8000
ENV_HZ = 200
MAX_LAG_S = 2.0
FINE_S = 0.010
AGREE_S = 0.020
NDF_RATE = 1.001                  # real seconds per 29.97 fps non-drop timecode second
CLOCK_RATE = {"220819": 1.0, "240523": 1 / NDF_RATE, "240828": 1 / NDF_RATE}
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


def measure(clip: str, wav: str, rate: float) -> tuple[float, float] | None:
    """(video_offset_s, ncc_peak) of `clip` against `wav`, or None without audio."""
    v, w = _mp4_audio(clip), _wav(wav)
    if rate != 1:                                 # onto the MIDI clock, frame 0 staying at 0
        v = np.interp(np.arange(int(len(v) * rate)) / rate, np.arange(len(v)), v)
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


def _job(a):
    clip, wav = a
    try:
        return measure(clip, wav, CLOCK_RATE["240828"])
    except Exception:                              # unreadable clip: counted as a failed measurement
        return None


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


def add_new(clips: list[str], workers: int) -> None:
    """Measure new 240828 clips and append them to the table (--new)."""
    old = [r for r in csv.DictReader(open(OUT, encoding="utf-8")) if r["source_path"] not in clips]
    pos = cut_positions_240828()
    key = lambda c: tuple(os.path.basename(c)[:-4].rsplit("_", 1))          # noqa: E731  (piece stem, view)
    fits = {}
    for view in {key(c)[1] for c in clips}:                 # the stored model_s is the fitted line itself
        pts = [(pos[key(r["source_path"])], float(r["model_s"])) for r in old
               if r["view"] == view and r["model_s"] and key(r["source_path"]) in pos]
        x, y = np.array(pts).T
        b, a = np.polyfit(x, y, 1)
        print(f"240828 {view}: offset = {a * 1000:.1f} ms {b * 1000:+.3f} ms/s "
              f"(stored line, {len(x)} clips, largest residual {np.abs(y - a - b * x).max() * 1000:.2f} ms)")
        fits[view] = a, b
    wavs = [f"Data/Pipeline/04_piece_split/240828/{key(c)[0]}.wav" for c in clips]
    with ProcessPoolExecutor(workers) as ex:
        measured = list(ex.map(_job, [(unblurred(c), w) for c, w in zip(clips, wavs)]))
    for c, m in zip(clips, measured):
        a, b = fits[key(c)[1]]
        model = a + b * pos[key(c)]
        ok = m is not None and abs(m[0] - model) <= AGREE_S
        old.append(dict(source_path=c, measured_path=unblurred(c), view=key(c)[1],
                        video_offset_s=f"{m[0] if ok else model:.4f}", clock_rate=f"{CLOCK_RATE['240828']:.6f}",
                        method="audio" if ok else "model", measured_s=f"{m[0]:.4f}" if m else "",
                        ncc_peak=f"{m[1]:.1f}" if m else "", model_s=f"{model:.4f}", windows=""))
        print(f"{os.path.basename(c)}: measured {m}, line {model:.4f} -> {old[-1]['method']}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(old[0].keys()))
        w.writeheader()
        w.writerows(old)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="release whose manifest lists the clips")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None, help="sessions to measure again (others kept)")
    ap.add_argument("--new", nargs="*", default=None, metavar="CLIP",
                    help="240828 clips (source paths) to measure and add; every stored row stays as it is, and "
                         "the per-camera line they are checked against is fitted to the stored measurements")
    args = ap.parse_args()
    if args.new is not None:
        return add_new(args.new, args.workers)
    rows = list(csv.DictReader(open(f"Data/Release/v{args.version}/manifest.csv", encoding="utf-8")))
    audio = {os.path.dirname(r["release_path"]): r["source_path"] for r in rows if r["release_path"].endswith("/audio.wav")}
    jobs = []
    for r in rows:
        name = os.path.basename(r["release_path"])
        perf = os.path.dirname(r["release_path"])
        if name in VIEW_OF and perf in audio and (args.only is None or r["source_path"].split("/")[3] in args.only):
            jobs.append((r["release_path"], r["source_path"], unblurred(r["source_path"]), audio[perf]))
    print(f"{len(jobs)} clips")
    jobs = [dict(source_path=src, clip=clip, audio=wav, view=VIEW_OF[os.path.basename(rp)], session=src.split("/")[3])
            for rp, src, clip, wav in jobs]
    takes = measure_takes([j for j in jobs if j["session"] != "240828"], args.workers)
    direct = [j for j in jobs if j["session"] == "240828"]
    with ProcessPoolExecutor(args.workers) as ex:
        for j, m in zip(direct, ex.map(_job, [(j["clip"], j["audio"]) for j in direct], chunksize=4)):
            j["measured"], j["peak"] = m if m else (None, 0.0)

    pos = cut_positions_240828() if direct else {}
    fits = {}
    for view in VIEW_OF.values():
        pts = []
        for r in direct:
            if r["view"] == view and r["measured"] is not None:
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

    out = []
    for r in jobs:
        row = dict(source_path=r["source_path"], measured_path=r["clip"], view=r["view"], video_offset_s="",
                   clock_rate=f"{CLOCK_RATE[r['session']]:.6f}", method="unmeasured", measured_s="", ncc_peak="",
                   model_s="", windows="")
        out.append(row)
        if r["session"] != "240828":
            t = takes.get(r["source_path"])
            if t:
                row.update(video_offset_s=f"{t['video_offset_s']:.4f}", method="take_audio", windows=t["windows"])
            continue
        stem = os.path.basename(r["source_path"]).rsplit("_", 1)[0]
        if r["measured"] is not None:
            row.update(measured_s=f"{r['measured']:.4f}", ncc_peak=f"{r['peak']:.1f}")
        if r["view"] in fits and (stem, r["view"]) in pos:
            a, b = fits[r["view"]]
            model = a + b * pos[(stem, r["view"])]
            ok = r["measured"] is not None and abs(r["measured"] - model) <= AGREE_S
            row.update(video_offset_s=f"{r['measured'] if ok else model:.4f}", method="audio" if ok else "model",
                       model_s=f"{model:.4f}")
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
    for r in jobs:
        o = out_by[r["source_path"]]
        cnt[(r["session"], r["view"])][o["method"]] += 1
    for k, v in sorted(cnt.items()):
        vals = [float(out_by[r["source_path"]]["video_offset_s"]) for r in jobs
                if (r["session"], r["view"]) == k and out_by[r["source_path"]]["video_offset_s"]]
        if not vals:
            print(f"{k[0]} {k[1]}: {dict(v)}")
            continue
        print(f"{k[0]} {k[1]}: {dict(v)}  median {np.median(vals) * 1000:.0f} ms, "
              f"5-95% {np.percentile(vals, 5) * 1000:.0f}..{np.percentile(vals, 95) * 1000:.0f} ms")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
