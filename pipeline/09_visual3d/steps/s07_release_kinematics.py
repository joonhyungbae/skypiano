#!/usr/bin/env python3
"""
Stage 09 step s07: the released body-segment kinematics (kinematics.csv), one file per performance.

Computed at 120 Hz from the released gap-filled motion, so it always agrees with body_imputed.csv and
hand_imputed.csv (same rows: frame k is k / 120 s). Replaces s01 / s04 / s05 for the release; those ran on
raw markers of 240828 and on 30 Hz explorer samples. Columns:

  <segment>_c_x|y|z   centre of the segment (mm), midpoint of its two end joints, for the 14 segments of
                      SEGMENTS (head, torso, and per side upper arm, forearm, hand, thigh, calf, foot)
  trunk_lean_deg      angle between pelvis -> neck and the vertical (0 = upright, any direction)
  neck_flexion_deg    angle between pelvis -> neck and head_base -> head_top (0 = head in line with the trunk)
  <side>_shoulder_elevation_deg   angle between neck -> pelvis and shoulder -> elbow (0 = arm along the trunk)
  <side>_elbow_flexion_deg, <side>_knee_flexion_deg   0 = straight
  <side>_hip_flexion_deg          angle between the trunk line continued down and hip -> knee (0 = thigh in line)
  <side>_fingertip_vel_mm_s       largest vertical fingertip speed over the hand's five fingers, central
                                  difference over +-4 frames (67 ms in all), unsmoothed
  <side>_hand_span_mm             thumb tip to little finger tip

The angles are included angles between joint lines, not the Euler / Cardan angles of a Visual3D segment
coordinate system, which needs three markers per segment. Hand markers that hand_suspect_mask.csv marks (ghosts, swapped
labels) are left out. A value is empty where a joint it needs is empty.
kinematics_mask.csv (same rows and columns): 1 = the value uses at least one filled joint or marker.

Usage (from the repository root):
  python pipeline/09_visual3d/steps/s07_release_kinematics.py --version 0.3.16 [--jobs 16]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FPS = 120.0
HALF = 4                                        # frames each side of the velocity difference
OUT = Path("Data/Pipeline/09_visual3d/Release")
SEGMENTS = {"head": ("head_base", "head_top"), "torso": ("pelvis", "neck")}
for _s in "rl":
    _n = {"r": "right", "l": "left"}[_s]
    SEGMENTS.update({f"{_n}_upper_arm": (f"{_s}_shoulder", f"{_s}_elbow"), f"{_n}_forearm": (f"{_s}_elbow", f"{_s}_wrist"),
                     f"{_n}_hand": (f"{_s}_wrist", f"{_s}_hand"), f"{_n}_thigh": (f"{_s}_hip", f"{_s}_knee"),
                     f"{_n}_calf": (f"{_s}_knee", f"{_s}_ankle"), f"{_n}_foot": (f"{_s}_ankle", f"{_s}_foot")})
FINGERS = "TIMRL"


def xyz(df: pd.DataFrame, p: str) -> np.ndarray:
    return df[[f"{p}_{a}" for a in "xyz"]].to_numpy(dtype=float)


def angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle between two vector tracks, degrees; atan2 form, exact near 0 and 180."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1)))


def compute(body: pd.DataFrame, hand: pd.DataFrame, bmask: pd.DataFrame, hmask: pd.DataFrame):
    """(values, mask) from the filled joints and markers and their masks."""
    J = {p[:-2]: xyz(body, p[:-2]) for p in body.columns if p.endswith("_x")}
    M = {p[:-2]: (xyz(bmask, p[:-2]) > 0).any(1) for p in bmask.columns if p.endswith("_x")}
    val, msk = {}, {}

    def put(name, v, joints):
        val[name], msk[name] = v, np.logical_or.reduce([M[j] for j in joints])

    for seg, (a, b) in SEGMENTS.items():
        c = (J[a] + J[b]) / 2
        for k, ax in enumerate("xyz"):
            put(f"{seg}_c_{ax}", c[:, k], (a, b))
    trunk = J["neck"] - J["pelvis"]
    put("trunk_lean_deg", angle(trunk, np.broadcast_to([0.0, 0.0, 1.0], trunk.shape)), ("neck", "pelvis"))
    put("neck_flexion_deg", angle(trunk, J["head_top"] - J["head_base"]), ("neck", "pelvis", "head_top", "head_base"))
    for s, n in (("r", "right"), ("l", "left")):
        g = lambda p: J[f"{s}_{p}"]  # noqa: E731
        put(f"{n}_shoulder_elevation_deg", angle(-trunk, g("elbow") - g("shoulder")),
            ("neck", "pelvis", f"{s}_shoulder", f"{s}_elbow"))
        put(f"{n}_elbow_flexion_deg", angle(g("elbow") - g("shoulder"), g("wrist") - g("elbow")),
            (f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist"))
        put(f"{n}_hip_flexion_deg", angle(-trunk, g("knee") - g("hip")), ("neck", "pelvis", f"{s}_hip", f"{s}_knee"))
        put(f"{n}_knee_flexion_deg", angle(g("knee") - g("hip"), g("ankle") - g("knee")),
            (f"{s}_hip", f"{s}_knee", f"{s}_ankle"))
        H = s.upper()
        z = hand[[f"{H}{f}F_z" for f in FINGERS]].to_numpy(dtype=float)
        zm = hmask[[f"{H}{f}F_z" for f in FINGERS]].to_numpy(dtype=float) > 0
        v, vm = np.full(z.shape, np.nan), np.zeros(z.shape, bool)
        if len(z) > 2 * HALF:
            v[HALF:-HALF] = np.abs(z[2 * HALF:] - z[:-2 * HALF]) * FPS / (2 * HALF)
            vm[HALF:-HALF] = zm[2 * HALF:] | zm[:-2 * HALF]
        some = np.isfinite(v).any(1)
        name = f"{n}_fingertip_vel_mm_s"
        val[name] = np.where(some, np.max(np.where(np.isfinite(v), v, -1.0), axis=1), np.nan)
        msk[name] = (vm & np.isfinite(v)).any(1)
        t, l = f"{H}TF", f"{H}LF"
        val[f"{n}_hand_span_mm"] = np.linalg.norm(xyz(hand, t) - xyz(hand, l), axis=1)
        msk[f"{n}_hand_span_mm"] = (xyz(hmask, t) > 0).any(1) | (xyz(hmask, l) > 0).any(1)
    V = pd.DataFrame(val)
    return V, pd.DataFrame(msk).where(V.notna(), False).astype(np.uint8)


def job(t: tuple[str, dict]) -> tuple[str, int, dict]:
    out, src = t
    d = {k: pd.read_csv(src[k]) for k in ("body_imputed", "hand_imputed", "body_imputed_mask", "hand_imputed_mask")}
    n = {len(x) for x in d.values()}
    if len(n) != 1:
        raise ValueError(f"{out}: frame counts differ {n}")
    sus = pd.read_csv(src["hand_suspect_mask"]).reindex(columns=d["hand_imputed"].columns, fill_value=0)
    if len(sus) not in n:
        raise ValueError(f"{out}: hand_suspect_mask has {len(sus)} frames, not {n}")
    d["hand_imputed"] = d["hand_imputed"].mask(sus.to_numpy() > 0)
    V, K = compute(d["body_imputed"], d["hand_imputed"], d["body_imputed_mask"], d["hand_imputed_mask"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    for frame, suffix, kw in ((V, "", {"float_format": "%.3f"}), (K, "_mask", {})):
        tmp = f"{out}_kinematics{suffix}.csv.part"
        frame.to_csv(tmp, index=False, **kw)
        os.replace(tmp, f"{out}_kinematics{suffix}.csv")
    return out, n.pop(), V.notna().mean().to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="release version whose filled motion is read")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only the first N performances (a test run)")
    a = ap.parse_args()
    by: dict[str, dict] = {}
    for r in csv.DictReader(open(f"Data/Release/v{a.version}/manifest.csv", encoding="utf-8")):
        base, name = r["release_path"].rsplit("/", 1)
        by.setdefault(base, {})[name.rsplit(".", 1)[0]] = r["source_path"]
    jobs = []
    for src in by.values():
        if "body_imputed" in src and "hand_imputed" in src:   # both masks and the suspect mask ship with them
            f = Path(src["body_imputed"])           # .../ReleaseV3D/<ds>/<stem>_v3d_imputed.csv
            jobs.append(((OUT / f.parent.name / f.name.replace("_v3d_imputed.csv", "")).as_posix(), src))
    jobs = jobs[:a.limit]
    frames, cover = 0, []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (_, n, c) in enumerate(ex.map(job, jobs, chunksize=2), 1):
            frames += n
            cover.append(c)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    m = pd.DataFrame(cover).mean()
    print(f"{len(jobs)} performances, {frames} frames ({frames / FPS / 3600:.2f} h) -> {OUT}")
    print("mean share of frames with a value:", m[[c for c in m.index if not c.endswith(("_c_y", "_c_z"))]].round(3).to_dict())


if __name__ == "__main__":
    sys.exit(main())
