"""
Stage 07: performer-template fill of body markers, for what the gap filling of src/fill.py cannot reach.

src/fill.py bridges a gap from the frames on both sides of it, so a marker that is missing for a whole piece,
or at the start or end of a piece, stays empty. Markers on one body segment keep their layout across the
pieces of a performer's session (same suit, same placement), so that layout is learned once per performer and
placed onto the segment's observed markers in every frame:

  template   per rigid segment of target marker m (src/fill.py SEGMENTS): up to MAX_DONORS markers of that
             segment most often observed together with m, and the Procrustes mean shape of m and those donors
             over up to TEMPLATE_FRAMES frames (of the performer's pieces) where all of them are observed.
  estimate   per segment with >= MIN_DONORS observed template donors: Kabsch fit of its template donors onto
             them, applied to the template position of m; per frame the segment that fits its donors best.
  continuity at a gap boundary the estimate is shifted onto the observed marker: interior runs take the
             linear blend of the two boundary offsets, runs at a piece end the one offset, fading out over
             EDGE_BLEND frames. A marker never observed in the piece takes the plain estimate.

A marker the performer never had observed (not placed on that suit, or always lost) takes a pooled template
instead: the same construction over pieces of the other performers (`build_templates` on their pieces; the
layout is then an average over people, so it is less precise). The body hand marker ({s}HAND) has an extra
segment with the hand capture's wrist and knuckle markers (HAND_SEGMENT), so it can be placed in sessions whose
body suit had no hand marker; the caller merges those hand-capture columns into the frames.

`build_templates(dfs, markers)` -> {marker: [(donors, shape) per segment]}; `fill_template(df, templates, markers)`
fills the NaN frames of each marker where an estimate exists (adding the marker's columns if df lacks them) and
returns (filled copy, mask of filled entries).
"""
import numpy as np
import pandas as pd

from src.fill import SEGMENTS, runs, xyz

MAX_DONORS = 6
MIN_DONORS = 3
MIN_COOBS = 0.3          # a donor must be observed in >= 30 % of the frames where the target is observed
TEMPLATE_FRAMES = 4000
MIN_TEMPLATE_FRAMES = 50
EDGE_BLEND = 120
# body hand marker with the hand capture's wrist and index / middle / ring / little knuckle (MCP) markers
HAND_SEGMENT = ["{s}HAND", "{s}LAW", "{s}Wrist", "{s}IM", "{s}MM", "{s}RM", "{s}LM"]
HAND_CAPTURE_DONORS = [m.format(s=s) for s in "RL" for m in HAND_SEGMENT[2:]]
TEMPLATE_SEGMENTS = SEGMENTS + [[m.format(s=s) for m in HAND_SEGMENT] for s in "RL"]


def _bkabsch(A, B, w):
    """Per frame f: R, t with R @ A[k] + t ~= B[f, k], weighted by w[f, k] (0 = unobserved)."""
    ws = w.sum(1, keepdims=True)
    Bz = np.where(w[..., None] > 0, B, 0.0)
    ca = (w @ A) / ws
    cb = (w[..., None] * Bz).sum(1) / ws
    H = np.einsum("fki,fkj->fij", (A[None] - ca[:, None]) * w[..., None], Bz - cb[:, None])
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.transpose(Vt, (0, 2, 1)) @ np.transpose(U, (0, 2, 1))))
    D = np.zeros((len(w), 3, 3)); D[:, 0, 0] = 1; D[:, 1, 1] = 1; D[:, 2, 2] = d
    R = np.transpose(Vt, (0, 2, 1)) @ D @ np.transpose(U, (0, 2, 1))
    return R, cb - np.einsum("fij,fj->fi", R, ca)


def _procrustes_mean(X, iters=3):
    """X (F, k, 3) fully observed shapes -> mean shape (k, 3) after rigid alignment."""
    ref = X[0] - X[0].mean(0)
    w = np.ones(X.shape[:2])
    for _ in range(iters):
        # align every frame onto ref: fit ref -> frame, then invert
        R, t = _bkabsch(ref, X, w)
        aligned = np.einsum("fji,fkj->fki", R, X - t[:, None])     # R^T (x - t)
        ref = aligned.mean(0)
        ref = ref - ref.mean(0)
    return ref


def build_templates(dfs, markers):
    cols = set().union(*(d.columns for d in dfs))
    P = {m: np.concatenate([xyz(d, m) if f"{m}_x" in d.columns else np.full((len(d), 3), np.nan) for d in dfs])
         for m in {x for seg in TEMPLATE_SEGMENTS for x in seg} | set(markers) if f"{m}_x" in cols}
    out = {}
    for m in markers:
        if m not in P:
            continue
        om = ~np.isnan(P[m][:, 0])
        if om.sum() < MIN_TEMPLATE_FRAMES:
            continue
        per_seg = []
        for seg in TEMPLATE_SEGMENTS:
            if m not in seg:
                continue
            cand = [d for d in seg if d != m and d in P]
            co = {d: (om & ~np.isnan(P[d][:, 0])).sum() / om.sum() for d in cand}
            donors = [d for d in sorted(co, key=co.get, reverse=True) if co[d] >= MIN_COOBS][:MAX_DONORS]
            full = None
            while len(donors) >= MIN_DONORS:
                full = om.copy()
                for d in donors:
                    full &= ~np.isnan(P[d][:, 0])
                if full.sum() >= MIN_TEMPLATE_FRAMES:
                    break
                donors = donors[:-1]
            if len(donors) < MIN_DONORS:
                continue
            idx = np.flatnonzero(full)
            if len(idx) > TEMPLATE_FRAMES:
                idx = idx[np.linspace(0, len(idx) - 1, TEMPLATE_FRAMES).astype(int)]
            X = np.stack([P[x][idx] for x in [m] + donors], 1)
            per_seg.append((donors, _procrustes_mean(X)))
        if per_seg:
            out[m] = per_seg
    return out


def estimate(df, m, templates):
    """Per frame, the estimate of the segment template whose observed donors (>= MIN_DONORS) it fits best
    (smallest RMS distance of the placed template donors to the observed ones)."""
    n = len(df)
    est = np.full((n, 3), np.nan)
    best = np.full(n, np.inf)
    for donors, shape in templates:
        B = np.stack([xyz(df, d) if f"{d}_x" in df.columns else np.full((n, 3), np.nan) for d in donors], 1)
        w = (~np.isnan(B[..., 0])).astype(float)
        ok = w.sum(1) >= MIN_DONORS
        if not ok.any():
            continue
        R, t = _bkabsch(shape[1:], B[ok], w[ok])
        placed = np.einsum("fij,kj->fki", R, shape[1:]) + t[:, None]
        d2 = np.nansum(np.where(w[ok][..., None] > 0, (placed - B[ok]) ** 2, 0), axis=(1, 2)) / w[ok].sum(1)
        rms = np.full(n, np.inf); rms[ok] = np.sqrt(d2)
        e = np.full((n, 3), np.nan); e[ok] = np.einsum("fij,j->fi", R, shape[0]) + t
        better = rms < best
        est[better] = e[better]; best[better] = rms[better]
    return est


def fill_template(df, templates, markers):
    out = df.copy()
    mask = pd.DataFrame(0, index=df.index, columns=df.columns, dtype=np.int8)
    n = len(df)
    for m in markers:
        if m not in templates:
            continue
        c = [f"{m}_x", f"{m}_y", f"{m}_z"]
        if c[0] not in out.columns:
            for k in c:
                out[k] = np.nan
                mask[k] = np.int8(0)
        P = xyz(out, m)
        miss = np.isnan(P[:, 0])
        if not miss.any():
            continue
        est = estimate(df, m, templates[m])          # donors: the input, not this pass's fills
        val = np.full((n, 3), np.nan)
        if miss.all():
            val = est
        else:
            spans = runs(miss) + _edge_runs(miss)
            for s, e in spans:
                o0 = P[s - 1] - est[s - 1] if s > 0 else None
                o1 = P[e] - est[e] if e < n else None
                k = np.arange(s, e)
                if o0 is not None and o1 is not None and np.isfinite(o0).all() and np.isfinite(o1).all():
                    a = ((k - s + 1) / (e - s + 1))[:, None]
                    off = (1 - a) * o0 + a * o1
                elif o0 is not None and np.isfinite(o0).all():
                    off = o0 * np.clip(1 - (k - s + 1) / EDGE_BLEND, 0, 1)[:, None]
                elif o1 is not None and np.isfinite(o1).all():
                    off = o1 * np.clip(1 - (e - k) / EDGE_BLEND, 0, 1)[:, None]
                else:
                    off = np.zeros((e - s, 3))
                val[s:e] = est[s:e] + off
        sel = miss & np.isfinite(val).all(1)
        if sel.any():
            out.loc[sel, c] = val[sel]
            mask.loc[sel, c] = 1
    return out, mask


def _edge_runs(missing):
    n = len(missing)
    out = []
    if missing[0]:
        e = np.argmin(missing) if not missing.all() else n
        out.append((0, int(e)))
    if missing[-1] and not missing.all():
        s = n - np.argmin(missing[::-1])
        out.append((int(s), n))
    return out


def performer(stem: str) -> str:
    """Template group of a piece or take stem: session and C/N code (e.g. 240828_C0_N4)."""
    return "_".join(stem.split("_")[:3])
