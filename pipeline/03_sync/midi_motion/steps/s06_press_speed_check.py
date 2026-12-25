"""
Stage 03 check: a take's motion against its MIDI from fingertip speed alone.

The summed downward speed of the ten fingertips (above SPEED_MIN) is cross-correlated with the
note onsets over +-MAX_LAG_S. It needs neither the key positions nor which finger played a note, so it
settles takes where the finger-key distance is flat. The peak is not at 0 for a take in sync: a finger
moves down before the hammer strikes. The timecoded takes of 240828 peak at BASELINE_S, which is
taken off, so `off` is how late the motion is (positive: add it to shift_adjust_sec). A value counts
when the four quarters of the take agree; short drills and takes with little hand motion do not settle.

Input:  Data/Pipeline/12_release/trials/{ds}/{take}/hand.csv, midi.mid
Usage (from the repository root):
  python pipeline/03_sync/midi_motion/steps/s06_press_speed_check.py --dataset 221112 [--take STEM ...]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pretty_midi

TRIALS = Path("Data/Pipeline/12_release/trials")
FPS = 120
SPEED_MIN, SPEED_MAX = 60.0, 600.0        # mm/s
MAX_LAG_S = 0.6
BASELINE_S = -0.067
TIPS = [f"{s}{f}F_z" for s in "LR" for f in "TIMRL"]


def peak(a, b):
    """(lag in seconds, correlation) of the best match of a(t + lag) with b(t)."""
    a, b = a - a.mean(), b - b.mean()
    lags = np.arange(-int(MAX_LAG_S * FPS), int(MAX_LAG_S * FPS) + 1)
    r = np.array([a[max(0, k):len(a) + min(0, k)] @ b[max(0, -k):len(b) - max(0, k)] for k in lags])
    r = r / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    i = int(r.argmax())
    return lags[i] / FPS, float(r[i])


def check(d: Path):
    z = pd.read_csv(d / "hand.csv", usecols=lambda c: c in TIPS).interpolate(limit=6).to_numpy(float)
    v = np.clip(-np.gradient(z, axis=0) * FPS, 0, SPEED_MAX)
    speed = np.clip(np.where(np.isfinite(v), v, 0) - SPEED_MIN, 0, None).sum(1)
    on = np.zeros(len(speed))
    for inst in pretty_midi.PrettyMIDI(str(d / "midi.mid")).instruments:
        for n in inst.notes:
            f = int(round(n.start * FPS))
            if f < len(on):
                on[f] += 1
    w = np.hanning(9) / np.hanning(9).sum()
    speed, on = np.convolve(speed, w, "same"), np.convolve(on, w, "same")
    q = np.array_split(np.arange(len(on)), 4)
    lag, r = peak(speed, on)
    return d.name, lag - BASELINE_S, r, [round(peak(speed[i], on[i])[0] - BASELINE_S, 3) for i in q]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--take", nargs="*", help="take stems (default: every take)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dirs = [d for d in sorted((TRIALS / a.dataset).iterdir())
            if (not a.take or d.name in a.take) and (d / "hand.csv").exists() and (d / "midi.mid").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, off, r, quarters in ex.map(check, dirs):
            print(f"{name}  off {off:+.3f} s  corr {r:.2f}  quarters {quarters}")
