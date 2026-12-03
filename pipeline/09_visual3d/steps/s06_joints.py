#!/usr/bin/env python3
"""
Stage 09 step s06: Visual3D-style body joints from a body marker CSV, vectorised and strict.

Same segment topology as s02.compute_segments_piano (13 segments, each an a/b endpoint pair), but a point
that averages several markers is NaN when any of them is missing: a partial mean would silently move the
point (e.g. the pelvis centre by centimetres when one ASIS/PSIS marker drops out), so the unfilled release
keeps such frames as gaps instead of biased values.

Unique points (mm, release frame of the input CSV):
  head_top HEADT, head_base mean(HEADR, HEADL), head_front HEADA (anterior reference only),
  neck mean(ACROR, ACROL), pelvis mean(ASISR, ASISL, PSISR, PSISL),
  {r,l}_shoulder ACRO, {r,l}_elbow ELBL, {r,l}_wrist LAW, {r,l}_hand HAND (220819 / 221112 only),
  {r,l}_hip hip joint centre from the four pelvis markers (Harrington et al. 2007, see harrington_hips),
  {r,l}_knee KNEEL, {r,l}_ankle ANKLEL, {r,l}_foot mean(HEEL, TOEM | TOEF).

The hip is a regression joint centre, not a marker mean: the functional centre (SCoRE) is unreliable in this
seated task (Stage 07 s11: hip motion 16-20 deg, split-half differences up to 100 mm), and the former
mean(ASIS, HIP) sat on the skin 6-13 cm from the joint. The regression needs only the pelvis markers, so every
frame with a full pelvis has both hips.

Usage:
  python s06_joints.py --in <piece>_body.csv --out <piece>_v3d.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

POINTS = {
    "head_top": ["HEADT"], "head_base": ["HEADR", "HEADL"], "head_front": ["HEADA"],
    "neck": ["ACROR", "ACROL"], "pelvis": ["ASISR", "ASISL", "PSISR", "PSISL"],
}
for _s, _S in (("r", "R"), ("l", "L")):
    POINTS.update({
        f"{_s}_shoulder": [f"ACRO{_S}"], f"{_s}_elbow": [f"{_S}ELBL"], f"{_s}_wrist": [f"{_S}LAW"],
        f"{_s}_hand": [f"{_S}HAND"], f"{_s}_hip": ["ASISR", "ASISL", "PSISR", "PSISL"], f"{_s}_knee": [f"{_S}KNEEL"],
        f"{_s}_ankle": [f"{_S}ANKLEL"], f"{_s}_foot": [f"{_S}HEEL", f"{_S}TOE*"],
    })
COLUMNS = [f"{p}_{a}" for p in POINTS for a in "xyz"]


def _marker(df: pd.DataFrame, m: str) -> np.ndarray:
    if m.endswith("*"):                                   # toe: TOEM, else TOEF (meta-2 placement)
        for alt in (m[:-1] + "M", m[:-1] + "F"):
            if f"{alt}_x" in df.columns:
                return _marker(df, alt)
        m = m[:-1] + "M"
    cols = [f"{m}_{a}" for a in "xyz"]
    if cols[0] not in df.columns:
        return np.full((len(df), 3), np.nan)
    return df[cols].to_numpy(dtype=float)


def harrington_hips(asis_r, asis_l, psis_r, psis_l):
    """Hip joint centres (right, left), Harrington et al. (2007) regression on pelvic width PW (inter-ASIS
    distance) and depth PD (ASIS midpoint to PSIS midpoint), in the pelvis frame (origin ASIS midpoint, x
    anterior, y superior, z to the right; mm): x = -0.24 PD - 9.9, y = -0.30 PW - 10.9, z = +-(0.33 PW + 7.3).
    NaN in a frame where any of the four markers is missing."""
    o = (asis_r + asis_l) / 2
    z = asis_r - asis_l
    pw = np.linalg.norm(z, axis=1)
    z = z / pw[:, None]
    xa = o - (psis_r + psis_l) / 2
    pdp = np.linalg.norm(xa, axis=1)
    x = xa - (xa * z).sum(1)[:, None] * z
    x = x / np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(z, x)
    base = o + (-0.24 * pdp - 9.9)[:, None] * x + (-0.30 * pw - 10.9)[:, None] * y
    lat = (0.33 * pw + 7.3)[:, None] * z
    return base + lat, base - lat


def joints(df: pd.DataFrame) -> pd.DataFrame:
    """Marker frame (one row per frame, <MARKER>_x|y|z in mm) -> joint frame (COLUMNS); strict means."""
    out = {}
    with np.errstate(invalid="ignore"):
        hips = dict(zip(("r_hip", "l_hip"), harrington_hips(*(_marker(df, m) for m in ("ASISR", "ASISL", "PSISR", "PSISL")))))
    for p, ms in POINTS.items():
        v = hips[p] if p in hips else np.mean(np.stack([_marker(df, m) for m in ms]), axis=0)   # NaN if any is NaN
        for k, a in enumerate("xyz"):
            out[f"{p}_{a}"] = v[:, k]
    return pd.DataFrame(out, columns=COLUMNS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    joints(pd.read_csv(a.inp)).to_csv(a.out, index=False, float_format="%.3f")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
