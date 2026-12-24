"""
Stage 12: clock offsets of the 220819 and 240523 video clips, measured over whole takes.

A clip of a few seconds of a repetitive drill often matches the performance's audio at a wrong
place. These clips were cut from a camera recording that was put on the take's clock with one
offset, so all clips of a take and view share it, and it can be measured on the whole take:

  1. The camera recording's audio against the take's audio, in WIN_S windows every HOP_S: onset
     strength in 24 frequency bands at 200 Hz, best lag within +-MAX_LAG_S. Windows whose best peak
     does not stand out (ratio to the next <= MIN_RATIO) are dropped.
  2. The lag along the take: the largest group of agreeing windows, with a line through it (the
     clocks drift). 240523 cameras run 1.001 of the audio clock (see measure_video_offsets.py).
  3. Where the clip sits in the recording and where the piece audio sits in the take: waveform
     correlation of the same signal, so exact.

    video_offset_s = take time shown by the clip's frame 0 - take time of the piece audio's start

Called by measure_video_offsets.py; returns nothing for a take whose windows do not agree.
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly, stft

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/
from _common import video_xcorr as vx  # noqa: E402

SR, HZ = 8000, 200
HOP = SR // HZ
WIN_S, HOP_S, MAX_LAG_S = 8.0, 4.0, 6.0
MIN_RATIO = 1.15
GROUP_S = 0.030
MIN_WINDOWS, MIN_SHARE = 3, 0.6
SESSIONS = {"220819": 0.0, "240523": 1e-3}      # nominal drift: recording seconds gained per take second
NORM = Path("Data/Pipeline/01_ingest/Normalized")
PIECES = Path("Data/Pipeline/04_piece_split")


def wav(path: str) -> np.ndarray:
    y, sr = sf.read(path, always_2d=True, dtype="float32")
    g = gcd(SR, sr)
    return resample_poly(y.mean(1), SR // g, sr // g)


def clip_audio(path: str) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32)


def onset_bands(y: np.ndarray) -> np.ndarray:
    f, _, z = stft(y, SR, nperseg=512, noverlap=512 - HOP, boundary="zeros", padded=True)
    p = np.abs(z) ** 2
    e = np.geomspace(80, 3800, 25)
    b = np.stack([p[(f >= a) & (f < max(c, a + 16))].sum(0) for a, c in zip(e[:-1], e[1:])])
    b = np.log(b + 1e-3 * np.median(b, 1, keepdims=True) + 1e-12)
    d = np.pad(np.clip(b[:, 3:] - b[:, :-3], 0, None), ((0, 0), (3, 0)))
    return (d - d.mean(1, keepdims=True)) / (d.std(1, keepdims=True) + 1e-9)


def window_lag(rec: np.ndarray, win: np.ndarray, at: int, half: int) -> tuple[float, float] | None:
    """(lag in frames of `win` in `rec` from index `at`, ratio of the peak to the next one)."""
    n = win.shape[1]
    lo, hi = max(0, at - half), min(rec.shape[1], at + n + half)
    if hi - lo < n + 30:
        return None
    c = sum(fftconvolve(rec[i, lo:hi], win[i][::-1], mode="valid") for i in range(len(win)))
    j = int(np.argmax(c))
    rest = np.delete(c, np.arange(max(0, j - 12), min(len(c), j + 13)))
    if not len(rest):
        return None
    q = c[j - 1] - 2 * c[j] + c[j + 1] if 0 < j < len(c) - 1 else 0
    d = 0.5 * (c[j - 1] - c[j + 1]) / q if q else 0.0
    return lo + j + d - at, float(c[j] / (rest.max() + 1e-9))


def locate(big: np.ndarray, small: np.ndarray, expected_s: float, half_s: float = 3.0) -> tuple[float, float]:
    """(start in seconds, correlation) of `small`, cut from `big`."""
    s = small[:30 * SR]
    o = int(expected_s * SR)
    lo = max(0, o - int(half_s * SR))
    seg = big[lo:o + len(s) + int(half_s * SR)]
    s = s[:min(len(s), len(seg) - SR // 2)]
    n = len(s)
    c = fftconvolve(seg, s[::-1], mode="valid")
    cs = np.r_[0, np.cumsum(seg.astype(float) ** 2)]
    c = c / np.sqrt(np.maximum(cs[n:] - cs[:-n], 1e-9) * float((s ** 2).sum()) + 1e-12)
    j = int(np.argmax(c))
    return (lo + j) / SR, float(c[j])


def fit_lags(t: np.ndarray, k: np.ndarray, drift: float) -> tuple[float, float, int, float] | None:
    """Lag along the take, k = d0 + slope * t: (d0, slope, windows used, their share)."""
    if len(k) < MIN_WINDOWS:
        return None
    r = k - drift * t
    a = np.array([0.0, r[max(range(len(r)), key=lambda i: (abs(r - r[i]) < GROUP_S).sum())]])
    tol = GROUP_S
    for _ in range(8):
        m = abs(r - np.polyval(a, t)) < tol
        a = np.polyfit(t[m], r[m], 1) if m.sum() >= 10 and np.ptp(t[m]) > 60 else np.array([0.0, np.median(r[m])])
        tol = max(0.012, 4 * float(np.median(abs(r - np.polyval(a, t))[m])))
    if m.sum() < MIN_WINDOWS or m.mean() < MIN_SHARE:
        return None
    return float(a[1]), float(drift + a[0]), int(m.sum()), float(m.mean())


def _take(job) -> list[dict]:
    take_wav, recs, offset, drift, clips = job
    take, rec = wav(take_wav), np.concatenate([wav(str(vx.extract_audio_mono(Path(r)))) for r in recs])
    ft, fr = onset_bands(take), onset_bands(rec)
    n, step = int(WIN_S * HZ), int(HOP_S * HZ)
    pts = []
    for i in range(0, ft.shape[1] - n + 1, step):
        r = window_lag(fr, ft[:, i:i + n], i + round(offset * HZ), int(MAX_LAG_S * HZ))
        if r and r[1] > MIN_RATIO:
            pts.append((i / HZ + WIN_S / 2, r[0] / HZ))
    fit = fit_lags(*np.array(pts).T, drift) if pts else None
    if fit is None:
        return []
    d0, slope, used, share = fit                      # recording time = take time * (1 + slope) + offset + d0
    out = []
    for c in clips:
        s0, q1 = locate(rec, clip_audio(c["clip"]), offset + c["start"])
        p0, q2 = locate(take, wav(c["audio"]), c["start"])
        if min(q1, q2) < 0.9:
            continue
        out.append(dict(source_path=c["source_path"], video_offset_s=(s0 - offset - d0) / (1 + slope) - p0,
                        windows=used, share=share))
    return out


def measure_takes(clips: list[dict], workers: int = 6) -> dict[str, dict]:
    """clips: dicts of source_path (as released), clip (unblurred), audio (the performance's audio.wav).
    Returns {source_path: {video_offset_s, windows, share}} for the clips that could be settled."""
    anchors = PIECES / "anchors_220819"
    align = {"220819": json.loads((anchors / "video_alignment.json").read_text(encoding="utf-8")),
             "240523": json.loads((PIECES / "240523" / "_video_alignment.json").read_text(encoding="utf-8"))}
    loc = {e["out_stem"]: e for e in json.loads((anchors / "locate_manifest.json").read_text(encoding="utf-8"))["entries"]
           if e.get("out_stem")}
    jobs = {}
    for c in clips:
        stem, view = Path(c["source_path"]).stem.rsplit("_", 1)
        ds = stem.split("_")[0]
        take, start = (loc[stem]["stage1_stem"], loc[stem]["t_start_sec"]) if ds == "220819" else (stem, 0.0)
        al = align[ds][take][view]
        if ds == "220819":
            recs = [f"Data/Raw/220819/{f}" for f in al["files"]]
            tw = NORM / ds / "_".join(take.split("_")[1:3]) / "audio" / f"{take}.wav"
        else:
            recs, tw = ["Data/Raw/" + al["file"]], PIECES / ds / f"{take}.wav"
        jobs.setdefault((take, view), (str(tw), recs, al["offset_sec"], SESSIONS[ds], []))[4].append({**c, "start": start})
    for f in sorted({f for j in jobs.values() for f in j[1]}):     # one at a time: several takes share a recording
        vx.extract_audio_mono(Path(f))
    with ProcessPoolExecutor(workers) as ex:
        return {r["source_path"]: r for rows in ex.map(_take, jobs.values()) for r in rows}
