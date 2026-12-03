"""
Stage 07 Step 11: feasibility of functional joint centres for the released body joints (analysis only).

Per performer (cleaned pieces of s00, up to PIECES pieces, every STEP-th frame) and joint, the two adjacent
segments are tracked as technical marker clusters (CAST, Cappozzo et al. 1995): each cluster's reference shape
is the Procrustes mean over the frames where all of its markers are observed (optimal common shape, Taylor et
al. 2005), and its pose in a frame is the Kabsch fit of that shape onto the observed cluster markers (>= 3).

  SCoRE (Ehrig et al. 2006): the point fixed in both segments, from the stacked linear system
        R_A c_A + t_A = R_B c_B + t_B over all frames (least squares). Residual = RMS mismatch (mm); Ehrig et
        al. 2011 relate the centre error to about half the scaled residual.
  SARA  (Ehrig et al. 2007): for a hinge, the right singular vector of the smallest singular value of the
        same system is the axis (in segment A); the ratio of the two smallest singular values shows how
        hinge-like the motion is (small = well-defined axis).
  ROM   5-95 % range of the relative rotation angle about its principal axis (deg); functional methods
        need about 15-20 deg or more (Ehrig 2006, Piazza 2001/2004, Camomilla 2006).
  split the pieces in two halves (alternate pieces): distance between the two SCoRE centres in segment A (mm).
  hip   Harrington et al. (2007) regression centre from the pelvis markers (pelvic width PW = inter-ASIS
        distance, depth PD = ASIS-mid to PSIS-mid; x = -0.24 PD - 9.9, y = -0.30 PW - 10.9,
        z = +-(0.33 PW + 7.3) mm in the pelvis frame), and its distance to the SCoRE centre.
  marker the distance from the functional centre to today's released joint (Stage 09 s06), mean and SD over
        frames: an SD of a few mm means a fixed offset links the two.

Output: Data/Pipeline/07_body_imputation/Eval/functional_joints.csv and a printed summary.
"""
import functools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "09_visual3d" / "steps"))
import src.template_fill as TF
from src.fill import xyz
from s06_joints import joints

print = functools.partial(print, flush=True)

CLEAN = Path("Data/Pipeline/07_body_imputation/Clean")
EVAL = Path("Data/Pipeline/07_body_imputation/Eval")
PIECES = 40
STEP = 2
MIN_FRAMES = 500

PELVIS = ["ASISR", "ASISL", "PSISR", "PSISL"]
TRUNK = ["TRUNKAR", "TRUNKAL", "TRUNKPR", "TRUNKPL", "C7"]


def side(s):
    S = s.upper()
    return {
        "upper_arm": [f"{S}UPARM1", f"{S}UPARM2", f"{S}ELBL"],
        "forearm": [f"{S}LOWARM1", f"{S}LOWARM2", f"{S}LAW", f"{S}MEW", f"{S}MDW"],
        "thigh": [f"{S}THIGH1", f"{S}THIGH2", f"{S}KNEEL", f"HIP{S}"],
        "shank": [f"{S}SHANK1", f"{S}SHANK2", f"{S}ANKLEL", f"{S}ANKLEM"],
        "foot": [f"{S}HEEL", f"{S}TOEL", f"{S}TOEM", f"{S}TOEF"],
    }


# joint -> (segment A, segment B, kind, released joint column it would replace)
JOINTS = {}
for _s in "rl":
    g = side(_s)
    JOINTS[f"{_s}_shoulder"] = (TRUNK, g["upper_arm"], "ball")
    JOINTS[f"{_s}_elbow"] = (g["upper_arm"], g["forearm"], "hinge")
    JOINTS[f"{_s}_hip"] = (PELVIS, g["thigh"], "ball")
    JOINTS[f"{_s}_knee"] = (g["thigh"], g["shank"], "hinge")
    JOINTS[f"{_s}_ankle"] = (g["shank"], g["foot"], "hinge")


def stack(dfs, markers):
    return {m: np.concatenate([xyz(d, m) if f"{m}_x" in d.columns else np.full((len(d), 3), np.nan)
                               for d in dfs]) for m in markers}


def cluster_poses(P, names):
    names = [m for m in names if m in P and (~np.isnan(P[m][:, 0])).sum() >= MIN_FRAMES]
    if len(names) < 3:
        return None
    X = np.stack([P[m] for m in names], 1)
    w = (~np.isnan(X[..., 0])).astype(float)
    full = w.all(1)
    if full.sum() < MIN_FRAMES:
        return None
    idx = np.flatnonzero(full)
    idx = idx[np.linspace(0, len(idx) - 1, min(len(idx), 4000)).astype(int)]
    shape = TF._procrustes_mean(X[idx])
    ok = w.sum(1) >= 3
    R = np.full((len(X), 3, 3), np.nan); t = np.full((len(X), 3), np.nan)
    if ok.any():
        R[ok], t[ok] = TF._bkabsch(shape, X[ok], w[ok])
    return R, t, names


def solve(RA, tA, RB, tB):
    """SCoRE / SARA system over frames: rows [R_A, -R_B] x = t_B - t_A."""
    A = np.concatenate([RA, -RB], axis=2).reshape(-1, 6)
    b = (tB - tA).reshape(-1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    sv = np.linalg.svd(A, compute_uv=False)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    return x, sv, Vt[-1]


def rom_deg(RA, RB):
    from scipy.spatial.transform import Rotation as Rot
    rel = Rot.from_matrix(np.einsum("fji,fjk->fik", RA, RB))      # R_A^T R_B
    mean = rel.mean()
    rv = (mean.inv() * rel).as_rotvec()
    u, s, vt = np.linalg.svd(rv - rv.mean(0), full_matrices=False)
    proj = rv @ vt[0]
    return float(np.degrees(np.percentile(proj, 95) - np.percentile(proj, 5)))


def harrington(P):
    """Harrington et al. (2007) hip centres (right, left) per frame from the four pelvis markers."""
    ar, al, pr, pl = (P[m] for m in PELVIS)
    o = (ar + al) / 2
    z = (ar - al); pw = np.linalg.norm(z, axis=1); z = z / pw[:, None]          # to the right
    back = (pr + pl) / 2
    xa = o - back; pd_ = np.linalg.norm(xa, axis=1)
    x = xa - (xa * z).sum(1)[:, None] * z; x /= np.linalg.norm(x, axis=1)[:, None]  # anterior
    y = np.cross(z, x)                                                             # superior
    out = {}
    for s, sign in (("r", 1), ("l", -1)):
        out[s] = o + (-0.24 * pd_ - 9.9)[:, None] * x + (-0.30 * pw - 10.9)[:, None] * y \
            + (sign * (0.33 * pw + 7.3))[:, None] * z
    return out


def one(job):
    pid, items = job
    pick = items if len(items) <= PIECES else [items[i] for i in np.linspace(0, len(items) - 1, PIECES).astype(int)]
    dfs = [pd.read_csv(CLEAN / ds / f"{pp}_body.csv").iloc[::STEP].reset_index(drop=True) for ds, pp in pick]
    piece_id = np.concatenate([np.full(len(d), k) for k, d in enumerate(dfs)])
    allm = sorted({m for a, b, _ in JOINTS.values() for m in a + b})
    P = stack(dfs, allm)
    J = pd.concat([joints(d) for d in dfs], ignore_index=True)
    H = harrington(P) if all(m in P for m in PELVIS) else None
    rows = []
    for jn, (sa, sb, kind) in JOINTS.items():
        row = {"pid": pid, "joint": jn, "kind": kind}
        ca, cb = cluster_poses(P, sa), cluster_poses(P, sb)
        if ca is None or cb is None:
            row["status"] = "cluster missing: " + ("A" if ca is None else "B")
            rows.append(row); continue
        RA, tA, na = ca; RB, tB, nb = cb
        ok = ~np.isnan(tA[:, 0]) & ~np.isnan(tB[:, 0])
        row.update({"status": "ok", "markers_A": " ".join(na), "markers_B": " ".join(nb), "frames": int(ok.sum())})
        if ok.sum() < MIN_FRAMES:
            row["status"] = "too few frames"; rows.append(row); continue
        x, sv, v = solve(RA[ok], tA[ok], RB[ok], tB[ok])
        cA = np.einsum("fij,j->fi", RA[ok], x[:3]) + tA[ok]
        cB = np.einsum("fij,j->fi", RB[ok], x[3:]) + tB[ok]
        centre = (cA + cB) / 2
        row["rom_deg"] = round(rom_deg(RA[ok], RB[ok]), 1)
        row["score_residual_mm"] = round(float(np.sqrt((np.linalg.norm(cA - cB, axis=1) ** 2).mean())), 2)
        row["sv_ratio"] = round(float(sv[-1] / sv[-2]), 3)
        halves = []
        for par in (0, 1):
            sel = ok & (piece_id % 2 == par)
            if sel.sum() >= MIN_FRAMES // 2:
                halves.append(solve(RA[sel], tA[sel], RB[sel], tB[sel])[0][:3])
        if len(halves) == 2:
            row["split_half_mm"] = round(float(np.linalg.norm(halves[0] - halves[1])), 1)
        col = [f"{jn}_{a}" for a in "xyz"]
        if col[0] in J:
            d = np.linalg.norm(centre - J[col].to_numpy()[ok], axis=1)
            if np.isfinite(d).sum() > 50:
                row["to_marker_joint_mean_mm"] = round(float(np.nanmean(d)), 1)
                row["to_marker_joint_sd_mm"] = round(float(np.nanstd(d)), 1)
        if kind == "ball" and jn.endswith("_hip") and H is not None:
            h = H[jn[0]][ok]
            d = np.linalg.norm(centre - h, axis=1)
            if np.isfinite(d).sum() > 50:
                row["score_vs_harrington_mm"] = round(float(np.nanmedian(d)), 1)
        rows.append(row)
    print(f"  {pid}: {len(pick)} pieces, {len(P[allm[0]])} frames")
    return rows


def run(workers):
    by = {}
    for ds in ("220819", "221112", "240523", "240828"):
        for f in sorted((CLEAN / ds).glob("*_body.csv")):
            pp = f.name[:-len("_body.csv")]
            by.setdefault(TF.performer(pp), []).append((ds, pp))
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(one, sorted(by.items())) for r in part]
    e = pd.DataFrame(rows)
    EVAL.mkdir(parents=True, exist_ok=True)
    e.to_csv(EVAL / "functional_joints.csv", index=False)
    cols = ["rom_deg", "score_residual_mm", "sv_ratio", "split_half_mm", "to_marker_joint_mean_mm",
            "to_marker_joint_sd_mm", "score_vs_harrington_mm"]
    ok = e[e.status == "ok"]
    print("\nper joint, median over performers (n = performers with both clusters)\n" +
          ok.groupby("joint")[cols].median().round(1).assign(n=ok.groupby("joint").size()).to_string())
    print("\nnot computable\n" + e[e.status != "ok"].groupby(["joint", "status"]).size().to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    run(ap.parse_args().workers)
