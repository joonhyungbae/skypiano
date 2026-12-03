"""
Stage 07 Step 09: released body motion as Visual3D joints (Stage 09 s06), unfilled and gap-filled.

Per piece (or whole take):
  {pp}_v3d.csv               joints of the released body markers (Stage 04 piece split / take), not cleaned
                             and not filled: a joint is empty in a frame where any of its markers is missing.
  {pp}_v3d_suspect_mask.csv  1 = that joint value uses a marker that s00 removed as an outlier.
  {pp}_v3d_imputed.csv       joints of the cleaned markers (s00) after filling, in three layers:
                             1. gap filling: method `rule` of src/fill.py with the hand-capture arm markers
                                (wrist, elbow, shoulder of the hand CSV) as extra Kabsch donors of the arm
                                segments (weight HAND_W), gaps up to 5 s for lower-body and 1 s for upper-body
                                markers (MAX_GAP_SEC); body, wrist (RLAW/LLAW) and hand (RHAND/LHAND) markers.
                             2. performer template (src/template_fill.py, templates from up to TEMPLATE_PIECES
                                of the performer's cleaned pieces) for what is left: longer gaps, gaps at the
                                piece ends and markers missing for the whole piece, wherever enough markers of
                                the segment are observed.
                             3. pooled template, for markers the performer never had observed: templates over
                                POOL_PIECES pieces of every other performer, only for the markers of POOLED_OK. The body hand marker also uses the
                                hand capture's wrist and knuckle markers (template_fill.HAND_SEGMENT), so the
                                sessions whose suit had no hand marker get hand joints.
                             4. hand-capture registration: shoulder, elbow and wrist markers from the hand
                                capture's shoulder / elbow / wrist plus a per-performer offset (CROSS_PAIRS),
                                where that held up on alternate pieces; reaches frames outside the body capture.
  {pp}_v3d_imputed_mask.csv  joint value present only because of the filling (empty in the joints of the
                             cleaned, unfilled markers): the highest layer (1-4) among the filled
                             markers it uses in that frame.
All four have the same rows as the released body CSV and the columns of Stage 09 s06 (mm).
Numbered cluster markers (thigh, shank, upper arm, forearm 1/2) are relabelled per piece to the performer's
majority labelling first (CLUSTER_PAIRS), since some takes swap them; the released joints do not use them.
Whole takes of the piece-level sessions (--takes) get the same four files: their markers are cleaned with the
s00 rules and the performer's s00 baselines, then filled the same way.

Held-out joint error of layer 1 (s08, 240828, 59 pieces; gaps 0.1 / 0.5 / 1 / 2 s): 0.10 / 1.41 / 3.67 /
9.6 mm, against 0.49 / 3.86 / 8.01 / 15.1 mm for linear interpolation of the markers. Layers 2 and 3: s10.

Input:  Data/Pipeline/07_body_imputation/Clean/{ds}/{pp}_body.csv, {pp}_outlier.csv, _baselines.json (s00)
        the released body CSV and the hand CSV of the piece (Stage 04 / 12_release trials), or with
        --raw-root: {raw_root}/{ds}/{pp}_body.csv and {pp}_hand.csv
Output: Data/Pipeline/07_body_imputation/ReleaseV3D/{ds}/
"""
import functools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "09_visual3d" / "steps"))
import src.fill as F
import src.template_fill as TF
from src.utils import BODY_MARKERS
from s06_joints import joints

print = functools.partial(print, flush=True)

CLEAN = Path("Data/Pipeline/07_body_imputation/Clean")
OUT = Path("Data/Pipeline/07_body_imputation/ReleaseV3D")
TRIALS = Path("Data/Pipeline/12_release/trials")
# Longest gap filled by layer 1, per body part: the longest held-out gap length (s08: 0.5 / 1 / 2 / 3 / 5 s) at
# which every joint built from that part's markers kept a mean error of about 10 mm or less. Lower body: pelvis,
# hip, knee, ankle and foot stay at 2-11 mm up to 5 s (not tested beyond). Upper body: head, neck, shoulder,
# elbow and wrist are 2-13 mm at 1 s but 8-32 mm at 2 s.
LOWER = ("ASIS", "PSIS", "HIP", "THIGH", "KNEE", "SHANK", "ANKLE", "HEEL", "TOE")
MAX_GAP_SEC = {"lower": 5.0, "upper": 1.0}
HAND_W = 0.1
EXTRA = ["RLAW", "LLAW", "RHAND", "LHAND"]
TEMPLATE_PIECES = 40
POOL_PIECES = 4
# Layer 3 only for markers whose pooled template kept every joint built from them at <= 10 mm mean error when
# the marker was hidden for a whole held-out piece (s10 --whole-only, 19 performers): PSIS 4.4-5.9, toes
# 6.5-8.8 (not LTOEF, 14.4), right heel 9.3 (not left, 11.1), body hand marker (with the hand capture) 7.6-8.9 mm. Other markers vary too much between
# people (knee 75-78, acromion 37-45, hip 26-33 mm) and stay empty when the performer never had them.
POOLED_OK = {"PSISR", "PSISL", "RTOEM", "LTOEM", "RTOEF", "RHEEL", "RHAND", "LHAND"}
# Layer 4: body arm markers from the hand capture's markers on the same landmarks (2022 suits: shoulder and elbow
# 1-4 mm apart; wrist markers differ by about 30 mm, a fixed offset brings them to 5-16 mm), so the arms exist in
# frames before / after the body capture ran. Per performer and marker, only offsets that held up to CROSS_MAX_MM
# on alternate pieces (cross_offsets).
CROSS_PAIRS = {"ACROR": "RSh", "ACROL": "LSh", "RELBL": "RElbow", "LELBL": "LElbow", "RLAW": "RWrist", "LLAW": "LWrist"}
CROSS_MAX_MM = 10.0
HAND_COLS = sorted(set(F.HAND_DONORS) | set(TF.HAND_CAPTURE_DONORS))
# Numbered cluster markers whose 1/2 labels the capture can swap from one take to the next (240523: left thigh
# and shank in takes P6, P7, P10), each with a marker of the same segment to tell them apart by distance.
CLUSTER_PAIRS = {(f"{s}{c}1", f"{s}{c}2"): anchor for s in "RL"
                 for c, anchor in (("THIGH", f"HIP{s}"), ("SHANK", f"{s}ANKLEL"),
                                   ("UPARM", f"{s}ELBL"), ("LOWARM", f"{s}LAW"))}
SWAP_MARGIN_MM = 20.0


def _med_dist(df, m, anchor):
    if f"{m}_x" not in df.columns or f"{anchor}_x" not in df.columns:
        return np.nan
    with np.errstate(invalid="ignore"):
        d = np.linalg.norm(F.xyz(df, m) - F.xyz(df, anchor), axis=1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan


def cluster_reference(dfs):
    """Per CLUSTER_PAIRS marker: median over pieces of its median distance to the pair's anchor (the
    performer's majority labelling)."""
    ref = {}
    for (a, b), anchor in CLUSTER_PAIRS.items():
        for m in (a, b):
            v = [x for x in (_med_dist(d, m, anchor) for d in dfs) if np.isfinite(x)]
            ref[m] = float(np.median(v)) if v else np.nan
    return ref


def canonical_labels(df, ref):
    """Swap the 1/2 labels of a cluster pair in this piece when its distances to the anchor match the
    performer's reference better swapped (by more than SWAP_MARGIN_MM)."""
    ren = {}
    for (a, b), anchor in CLUSTER_PAIRS.items():
        keep = swap = 0.0
        n = 0
        for m, own, other in ((a, ref.get(a), ref.get(b)), (b, ref.get(b), ref.get(a))):
            d = _med_dist(df, m, anchor)
            if np.isfinite(d) and own is not None and other is not None and np.isfinite(own) and np.isfinite(other):
                keep += abs(d - own); swap += abs(d - other); n += 1
        if n and swap + SWAP_MARGIN_MM < keep:
            ren.update({f"{a}_{x}": f"{b}_{x}" for x in "xyz"})
            ren.update({f"{b}_{x}": f"{a}_{x}" for x in "xyz"})
    return df.rename(columns=ren) if ren else df


def sources(ds, pp, raw_root):
    if raw_root:
        return Path(raw_root) / ds / f"{pp}_body.csv", Path(raw_root) / ds / f"{pp}_hand.csv"
    from src.performers import get_piece_body_path
    b = get_piece_body_path(ds, pp)
    return b, (b.with_name("hand.csv") if b.name == "body.csv" else b.with_name(f"{pp}_hand.csv"))


def with_hand(clean, hand_p):
    """The cleaned body frame with the hand capture's arm, wrist and knuckle markers (HAND_COLS) merged in."""
    if hand_p is None or not Path(hand_p).exists():
        return clean
    n = len(clean)
    h = pd.read_csv(hand_p)
    cols = [f"{m}_{a}" for m in HAND_COLS for a in "xyz" if f"{m}_x" in h.columns]
    return pd.concat([clean, h[cols].iloc[:n].reset_index(drop=True).reindex(range(n))], axis=1)


def templates_for(ds_pieces, markers=None, limit=TEMPLATE_PIECES, raw_root=None, ref=None):
    """Templates from up to `limit` of the given cleaned pieces (evenly spread), hand capture merged in,
    cluster labels made consistent with `ref` (cluster_reference of the same pieces when None).
    Returns (templates, ref)."""
    pick = ds_pieces if len(ds_pieces) <= limit else \
        [ds_pieces[i] for i in np.linspace(0, len(ds_pieces) - 1, limit).astype(int)]
    dfs = [with_hand(pd.read_csv(CLEAN / ds / f"{pp}_body.csv"), sources(ds, pp, raw_root)[1]) for ds, pp in pick]
    ref = cluster_reference(dfs) if ref is None else ref
    dfs = [canonical_labels(d, ref) for d in dfs]
    return TF.build_templates(dfs, markers or BODY_MARKERS + EXTRA), ref, cross_offsets(dfs)


def cross_offsets(dfs):
    """Layer 4: per CROSS_PAIRS body marker, the median offset from its hand-capture marker over the given pieces,
    kept only when, fitted on alternate pieces and applied to the others, it reproduces the body marker within
    CROSS_MAX_MM on average (so a performer whose two systems disagree is not filled)."""
    out = {}
    for b, h in CROSS_PAIRS.items():
        diffs = [d[[f"{b}_{a}" for a in "xyz"]].to_numpy(float) - d[[f"{h}_{a}" for a in "xyz"]].to_numpy(float)
                 for d in dfs if f"{b}_x" in d.columns and f"{h}_x" in d.columns]
        diffs = [x for x in diffs if np.isfinite(x).all(1).sum() >= 50]
        if len(diffs) < 4:
            continue
        err = []
        for k in (0, 1):
            fit = np.nanmedian(np.concatenate(diffs[k::2]), 0)
            test = np.concatenate(diffs[1 - k::2])
            err.append(np.nanmean(np.linalg.norm(test - fit, axis=1)))
        if max(err) <= CROSS_MAX_MM:
            out[b] = (h, np.nanmedian(np.concatenate(diffs), 0), float(np.mean(err)))
    return out


def pooled_for(pid, by_pid, own, raw_root=None):
    """Pooled templates (POOL_PIECES pieces of every other performer) for the markers without an own template."""
    need = [m for m in BODY_MARKERS + EXTRA if m in POOLED_OK and m not in own]
    if not need:
        return {}
    pool = [x for q, items in sorted(by_pid.items()) if q != pid
            for x in (items if len(items) <= POOL_PIECES else
                      [items[i] for i in np.linspace(0, len(items) - 1, POOL_PIECES).astype(int)])]
    return templates_for(pool, need, limit=len(pool), raw_root=raw_root)[0]


def fill_markers(clean, hand_p, templates, pooled=None, cross=None):
    """Cleaned markers -> (filled markers, layer-2, layer-3 and layer-4 masks of marker cells)."""
    markers = [m for m in BODY_MARKERS + EXTRA if f"{m}_x" in clean.columns]
    work = with_hand(clean, hand_p)
    F.HAND_W = HAND_W
    lower = [m for m in markers if any(k in m for k in LOWER)]
    upper = [m for m in markers if m not in lower]
    filled = F.fill(work, "rule", lower, max_gap=int(round(MAX_GAP_SEC["lower"] * F.FPS)))
    filled = F.fill(filled, "rule", upper, max_gap=int(round(MAX_GAP_SEC["upper"] * F.FPS)))
    filled, t2 = TF.fill_template(filled, templates, BODY_MARKERS + EXTRA)   # also markers absent from this piece
    filled, t3 = TF.fill_template(filled, pooled or {}, BODY_MARKERS + EXTRA)
    t4 = pd.DataFrame(0, index=filled.index, columns=filled.columns, dtype=np.int8)
    for b, (h, off, _) in (cross or {}).items():
        if f"{h}_x" not in filled.columns:
            continue
        c = [f"{b}_{a}" for a in "xyz"]
        for k in c:
            if k not in filled.columns:
                filled[k] = np.nan; t2[k] = np.int8(0); t3[k] = np.int8(0); t4[k] = np.int8(0)
        hv = filled[[f"{h}_{a}" for a in "xyz"]].to_numpy(float)
        sel = filled[c[0]].isna().to_numpy() & np.isfinite(hv).all(1)
        if sel.any():
            filled.loc[sel, c] = hv[sel] + off
            t4.loc[sel, c] = 1
    return filled, t2, t3, t4


def impute(raw, clean, outl, hand_p, templates, pooled=None, cross=None):
    """Released joints of one piece or take: (raw joints, suspect mask, filled joints, filled mask)."""
    filled, t2, t3, t4 = fill_markers(clean, hand_p, templates, pooled, cross)
    j_raw, j_clean, j_fill = joints(raw), joints(clean), joints(filled)
    sus = joints(raw.where(outl.reindex(columns=raw.columns).fillna(0).to_numpy() == 0))
    suspect = (j_raw.notna() & sus.isna()).astype(np.int8)
    imp = (j_clean.isna() & j_fill.notna()).to_numpy()

    def uses(mask):
        # a joint uses a marker of that layer where joints() of "NaN at the layer's cells" is empty
        t = mask.reindex(columns=filled.columns).fillna(0).to_numpy() == 1
        return joints(pd.DataFrame(np.where(t, np.nan, 0.0), columns=filled.columns)).isna().to_numpy()
    level = np.where(uses(t4), 4, np.where(uses(t3), 3, np.where(uses(t2), 2, 1)))
    imp_mask = pd.DataFrame(np.where(imp, level, 0).astype(np.int8), columns=j_fill.columns)
    return j_raw, suspect, j_fill, imp_mask


def write(d, stem, j_raw, suspect, j_fill, imp_mask):
    d.mkdir(parents=True, exist_ok=True)
    j_raw.to_csv(d / f"{stem}_v3d.csv", index=False, float_format="%.3f")
    suspect.to_csv(d / f"{stem}_v3d_suspect_mask.csv", index=False)
    j_fill.to_csv(d / f"{stem}_v3d_imputed.csv", index=False, float_format="%.3f")
    imp_mask.to_csv(d / f"{stem}_v3d_imputed_mask.csv", index=False)


def one_performer(job):
    pid, items, raw_root, every = job
    templates, ref, cross = templates_for(every.get(pid, items), raw_root=raw_root)
    pooled = pooled_for(pid, every, templates, raw_root)
    stats = []
    for ds, pp in items:
        raw_p, hand_p = sources(ds, pp, raw_root)
        raw = pd.read_csv(raw_p)
        clean = canonical_labels(pd.read_csv(CLEAN / ds / f"{pp}_body.csv"), ref)
        outl = pd.read_csv(CLEAN / ds / f"{pp}_outlier.csv")
        assert len(clean) == len(raw) == len(outl), (pp, len(raw), len(clean), len(outl))
        j_raw, suspect, j_fill, imp_mask = impute(raw, clean, outl, hand_p, templates, pooled, cross)
        write(OUT / ds, pp, j_raw, suspect, j_fill, imp_mask)
        m = imp_mask.to_numpy()
        stats.append((ds, int(j_raw.isna().to_numpy().sum()), int(suspect.to_numpy().sum()), int((m == 1).sum()),
                      int((m == 2).sum()), int((m == 3).sum()) + int((m == 4).sum()), int(j_fill.isna().to_numpy().sum()),
                      j_raw.size, hand_p.exists()))
    print(f"  {pid}: {len(items)} pieces, {len(templates)} own and {len(pooled)} pooled marker templates, "
          f"hand-capture offsets {sorted(cross)}")
    return stats


def all_performers():
    by_pid = {}
    for ds in ("220819", "221112", "240523", "240828"):
        for f in sorted((CLEAN / ds).glob("*_body.csv")):
            pp = f.name[:-len("_body.csv")]
            by_pid.setdefault(TF.performer(pp), []).append((ds, pp))
    return by_pid


def run(datasets, raw_root, workers, force):
    every = all_performers()
    by_pid = {}
    for pid, items in every.items():
        for ds, pp in items:
            if ds in datasets and (force or not (OUT / ds / f"{pp}_v3d_imputed.csv").exists()):
                by_pid.setdefault(pid, []).append((ds, pp))
    jobs = [(pid, items, raw_root, every) for pid, items in sorted(by_pid.items(), key=lambda x: -len(x[1]))]
    print(f"Stage 07 s09: {sum(len(j[1]) for j in jobs)} pieces of {len(jobs)} performers, max gap {MAX_GAP_SEC} s, "
          f"hand donors weight {HAND_W}, templates from <= {TEMPLATE_PIECES} own / {POOL_PIECES} per other "
          f"performer's pieces, workers {workers}")
    tot = {}
    with ProcessPoolExecutor(workers) as ex:
        for stats in ex.map(one_performer, jobs):
            for ds, miss, sus, imp1, imp2, imp3, left, cells, hand in stats:
                t = tot.setdefault(ds, np.zeros(9))
                t += [1, miss, sus, imp1, imp2, imp3, left, cells, hand]
    for ds, (n, miss, sus, imp1, imp2, imp3, left, cells, hand) in sorted(tot.items()):
        print(f"  {ds}: {int(n)} pieces ({int(hand)} with hand capture); unfilled joints empty {miss / cells * 100:.2f}%, "
              f"suspect {sus / cells * 100:.2f}%, filled {imp1 / cells * 100:.2f}% + template {imp2 / cells * 100:.2f}% "
              f"+ pooled/hand-capture {imp3 / cells * 100:.2f}%, still empty {left / cells * 100:.2f}%")


def baselines_of(key, all_bl):
    b = all_bl.get(key)
    return {tuple(k.split("-")): tuple(v) for k, v in b.items()} if b else {}


def one_take(job):
    """A whole take: s00 cleaning with the performer's baselines, then the same fill as a piece."""
    import s00_outlier_detect as S0
    ds, trial, base, templates, pooled, ref, cross = job
    b = TRIALS / ds / trial / "body.csv"
    raw = canonical_labels(pd.read_csv(b), ref)
    P = S0.markers(raw)
    fz = {m: S0.frozen(p) for m, p in P.items()}
    for m, f in fz.items():
        P[m][f] = np.nan
    bad, _ = S0.clean(P, base, fz)
    clean, outl = raw.copy(), pd.DataFrame(0, index=raw.index, columns=raw.columns, dtype=np.int8)
    for m, x in bad.items():
        c = [m + "_x", m + "_y", m + "_z"]
        clean.loc[x, c] = np.nan
        outl.loc[x, c] = 1
    write(OUT / ds, trial, *impute(raw, clean, outl, b.with_name("hand.csv"), templates, pooled, cross))
    return trial


def takes(datasets, workers):
    """Whole takes of the piece-level sessions (Data/Pipeline/12_release/trials/{ds}/{trial}/body.csv); a take
    that s00 cleaned as a piece (240523) is done by run()."""
    all_bl = json.loads((CLEAN / "_baselines.json").read_text())
    by_pid = {}
    for ds in datasets:
        for b in sorted((TRIALS / ds).glob("*/body.csv")) if (TRIALS / ds).is_dir() else []:
            trial = b.parent.name
            if (CLEAN / ds / f"{trial}_body.csv").exists():
                continue
            by_pid.setdefault(TF.performer(trial), []).append((ds, trial))
    jobs = []
    every = all_performers()
    for pid, items in sorted(by_pid.items()):
        ds, code = pid[:6], pid[7:]
        mine = every.get(pid, [])
        tmpl, ref, cross = templates_for(mine) if mine else ({}, {}, {})
        pooled = pooled_for(pid, every, tmpl)
        base = baselines_of(f"{code}_{ds}", all_bl) or baselines_of(code, all_bl)
        print(f"  {pid}: {len(items)} takes, {len(tmpl)} own / {len(pooled)} pooled templates, {len(base)} s00 baselines")
        jobs += [(d, trial, base, tmpl, pooled, ref, cross) for d, trial in items]
    print(f"Stage 07 s09 --takes: {len(jobs)} whole takes of {len(by_pid)} performers")
    with ProcessPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(one_take, jobs), 1):
            if k % 25 == 0:
                print(f"  {k}/{len(jobs)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["220819", "221112", "240523", "240828"])
    ap.add_argument("--raw-root", default=None, help="flat {ds}/{pp}_body.csv + _hand.csv instead of Stage 04 / trials")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--takes", action="store_true", help="only the whole takes (cleaned and filled)")
    a = ap.parse_args()
    if a.takes:
        takes(a.datasets, a.workers)
    else:
        run(a.datasets, a.raw_root, a.workers, a.force)
