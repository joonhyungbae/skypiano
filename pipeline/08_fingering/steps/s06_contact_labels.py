"""
Stage 08 Step 06: frame-level contact labels, which finger holds which key.

One CSV per performance, one row per frame of its hand.csv (120 Hz, frame 0 =
time 0 of midi.mid). Written under the release path:
    Data/Pipeline/08_fingering/Contact/<release path>/contact.csv
        L1 .. L5, R1 .. R5   MIDI pitch of the key the finger holds down;
                             0 = holds no key; empty = not known
        keys_down            keys held down in this frame (MIDI)
        keys_unlabeled       of these, keys with no finger labeled here

The key state comes from the MIDI (key press to key release, without the
pedal), the finger from fingering.csv, and the measured fingertip confirms it
frame by frame. A finger holds a key in a frame when
  - the key is down and its note is measured (Tier A, or B; never Tier C),
  - the fingertip is over the key, within half a white key of its rectangle,
  - the fingertip is at most PRESS_MARGIN_MM above that finger's usual height
    on a pressed key in this performance (the marker sits on the nail, and its
    height over the key differs by session, person and finger).
Only observed markers count (hand.csv, never the imputed motion).

A cell is empty, not 0, when the finger may be holding a key: its note says so
but the marker is lost or fails the test above; or a key whose finger is not
settled (Tier C) is down and the fingertip is near it or its marker is lost.
One key has one finger: a second finger on the same key, or a silent change of
finger, is not labeled.

--audit makes the labels again from fingering_human.csv where it exists and
compares: this tests the finger assignment, not the height rule.

Usage (from the repository root):
  python pipeline/08_fingering/steps/s06_contact_labels.py --version 0.4.8
         [--workers N] [--audit] [--notes-tag NAME]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fingering_mocap import (FINGER_HAND, FINGER_NAMES, FINGER_NUMBERS,  # noqa: E402
                             HALF_KEY_TOLERANCE_MM, Z_RESCUE_DIST_MULT, FingeringMocap)
from s04_release_fingering import session_ends  # noqa: E402

RELEASE = Path("Data/Release")
OUT = Path("Data/Pipeline/08_fingering/Contact")
FPS = 120
PRESS_MARGIN_MM = 20.0
MIN_NOTES = 10          # notes a finger needs for its own press height
COLS = [f"{FINGER_HAND[n][0]}{FINGER_NUMBERS[n]}" for n in FINGER_NAMES]
UNKNOWN = -1


def labels(fm: FingeringMocap, notes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frames x 10 labels, keys down, keys unlabeled)."""
    n = fm.n_frames
    uwz = [fm._uwz[name] for name in FINGER_NAMES]
    spans = []
    for r in notes.itertuples():
        a, b = max(0, round(r.onset * FPS)), min(n, round(r.offset * FPS))
        if b > a and r.pitch in fm.keyboard.key_info:
            top = fm.keyboard.key_info[r.pitch]["top_z_rel"]
            finger = COLS.index(f"{r.hand}{int(r.finger)}") if r.tier != "C" else None
            spans.append((a, b, int(r.pitch), top, finger))

    # usual height of each fingertip marker above a key it holds
    heights: list[list[float]] = [[] for _ in COLS]
    for a, b, pitch, top, k in spans:
        if k is None:
            continue
        u, w, z = (x[a:b] for x in uwz[k])
        on = ~np.isnan(z)
        on[on] = fm._key_distance(u[on], w[on], pitch) < HALF_KEY_TOLERANCE_MM
        if on.any():
            heights[k].append(float(np.median(z[on])) - top)
    pooled = [h for hs in heights for h in hs]
    level = [float(np.median(hs if len(hs) >= MIN_NOTES else pooled)) if pooled else np.nan for hs in heights]

    lab = np.zeros((n, 10), int)
    dist = np.full((n, 10), np.inf)
    maybe = np.zeros((n, 10), bool)
    down, unlabeled = np.zeros(n, int), np.zeros(n, int)
    for a, b, pitch, top, k in spans:
        down[a:b] += 1
        if k is not None:
            u, w, z = (x[a:b] for x in uwz[k])
            seen = ~np.isnan(z)
            d = np.where(seen, fm._key_distance(u, w, pitch), np.inf)
            on = seen & (d < HALF_KEY_TOLERANCE_MM) & (z - top <= level[k] + PRESS_MARGIN_MM)
            maybe[a:b, k] |= ~on
            unlabeled[a:b] += ~on
            take = on & (d <= dist[a:b, k])     # two keys on one finger: the nearer, then the later
            lab[a:b, k][take] = pitch
            dist[a:b, k][take] = d[take]
            continue
        unlabeled[a:b] += 1
        for j in range(10):
            u, w, z = (x[a:b] for x in uwz[j])
            lost = np.isnan(z)
            near = np.where(lost, False, fm._key_distance(u, w, pitch)
                            <= Z_RESCUE_DIST_MULT * HALF_KEY_TOLERANCE_MM)
            maybe[a:b, j] |= lost | near
    lab[(lab == 0) & maybe] = UNKNOWN
    return lab, down, unlabeled


def one(job: dict) -> dict:
    warnings.simplefilter("ignore")
    fm = FingeringMocap(job["hand"], job["midi"], fallback_ends=job["ends"])
    fm.load()
    notes = pd.read_csv(job["fingering"])
    lab, down, unl = labels(fm, notes)
    out = OUT / job["path"] / "contact.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        f.write(",".join(COLS + ["keys_down", "keys_unlabeled"]) + "\n")
        for row, d, x in zip(lab.tolist(), down.tolist(), unl.tolist()):
            f.write(",".join("" if v == UNKNOWN else str(v) for v in row) + f",{d},{x}\n")
    tmp.replace(out)
    res = {"path": job["path"], "session": job["session"], "participant": job["participant"],
           "frames": len(lab), "key_frames": int(down.sum()), "unlabeled": int(unl.sum()),
           "cells_held": int((lab > 0).sum()), "cells_unknown": int((lab == UNKNOWN).sum())}
    if job.get("human"):
        h = pd.read_csv(job["human"])
        assert len(h) == len(notes) and (h.pitch.values == notes.pitch.values).all()
        ref = labels(fm, notes.assign(hand=h.hand.values, finger=h.finger.values, tier="A"))[0]
        both = (lab > 0) & (ref != UNKNOWN)
        res["audit"] = {"auto_held": int(both.sum()), "agree": int((both & (lab == ref)).sum()),
                        "human_held": int((ref > 0).sum()), "found": int(((ref > 0) & (lab == ref)).sum()),
                        "human_held_auto_zero": int(((ref > 0) & (lab == 0)).sum())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--audit", action="store_true", help="only the performances with human fingering")
    ap.add_argument("--notes-tag", help="read the fingering of Notes/raw/<tag>/ (s04 --tag) instead of the manifest's")
    args = ap.parse_args()
    rel = RELEASE / f"v{args.version}"
    with open(rel / "manifest.csv", newline="", encoding="utf-8") as f:
        src = {r["release_path"]: r["source_path"] for r in csv.DictReader(f)}
    with open(rel / "performances.csv", newline="", encoding="utf-8") as f:
        perfs = list(csv.DictReader(f))
    jobs, groups = [], {}
    for p in perfs:
        s = {k: src.get(f"{p['path']}/{k}") for k in ("hand.csv", "midi.mid", "fingering.csv",
                                                       "fingering_human.csv")}
        if not (s["hand.csv"] and s["midi.mid"] and s["fingering.csv"]):
            continue
        if args.notes_tag:
            f = Path(s["fingering.csv"])
            s["fingering.csv"] = (f.parent.parent / args.notes_tag / f.parent.name / f.name).as_posix()
        key = (p["session"], p["session_subject"])
        groups.setdefault(key, []).append(s["hand.csv"])
        jobs.append({"path": p["path"], "session": p["session"], "participant": p["participant_id"],
                     "key": key, "hand": s["hand.csv"], "midi": s["midi.mid"],
                     "fingering": s["fingering.csv"], "human": s["fingering_human.csv"]})
    if args.audit:
        jobs = [j for j in jobs if j["human"]]
    ends = {k: session_ends(v) for k, v in groups.items() if any(j["key"] == k for j in jobs)}
    for j in jobs:
        j["ends"] = ends[j["key"]]
    jobs.sort(key=lambda j: Path(j["hand"]).stat().st_ino)      # disk order
    with ProcessPoolExecutor(args.workers) as pool:
        res = sorted(pool.map(one, jobs), key=lambda r: r["path"])
    if not args.audit:
        (OUT / "_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    df = pd.DataFrame(res)
    g = df.groupby(["session", "participant"])[["frames", "key_frames", "unlabeled", "cells_held",
                                                "cells_unknown"]].sum()
    g["labeled_share"] = (1 - g.unlabeled / g.key_frames).round(3)
    g["unknown_share"] = (g.cells_unknown / (10 * g.frames)).round(3)
    print(len(res), "performances", round(1 - df.unlabeled.sum() / df.key_frames.sum(), 4), "of key frames labeled")
    print(g.to_string())
    for r in res:
        if "audit" in r:
            a = r["audit"]
            print(r["path"], f"precision {a['agree'] / a['auto_held']:.3f} recall {a['found'] / a['human_held']:.3f}", a)


if __name__ == "__main__":
    main()
