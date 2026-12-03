"""
Stage 07 Step 10: held-out accuracy of the performer-template layer of s09 (src/template_fill.py).

Per performer, HOLDOUT pieces (chosen by a hash of the piece name) are scored with templates built from up to
s09.TEMPLATE_PIECES of the performer's other pieces. Truth = joints (Stage 09 s06) of the cleaned piece.

  whole   one marker hidden for the whole piece (every marker observed in >= 80 % of the piece, one at a
          time); joints that use it are scored. Only a template can fill this: 'template' = the performer's
          own (layer 2), 'pooled' = templates over s09.POOL_PIECES pieces of every other performer (layer 3,
          as for a marker the performer never had); the hand capture is merged in for the body hand marker.
  gap_*   in PASSES passes, every PASSES-th marker hidden in up to 3 runs of that length ('edge_3s' = the
          first and last 3 s); scored on every joint sample the hiding removed. Methods:
            layer1     the s09 gap filling alone (rule, caps of s09.MAX_GAP_SEC; longer runs stay empty)
            layer12    s09 as released (layer 1, then the template for what is left)
            template   the template alone

Output: Data/Pipeline/07_body_imputation/Eval/template_errors.csv (one row per piece x test x joint)
"""
import functools
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "09_visual3d" / "steps"))
import s09_v3d_release as S9
import src.template_fill as TF
from s06_joints import POINTS, joints

print = functools.partial(print, flush=True)

EVAL = Path("Data/Pipeline/07_body_imputation/Eval")
CLEAN = S9.CLEAN
HOLDOUT = 3
GAPS = {"gap_2s": 240, "gap_5s": 600, "gap_10s": 1200}
EDGE = 360
PER_MARKER = 3
PASSES = 3


def place_gaps(obs, length, rng):
    ok = np.convolve(obs.astype(int), np.ones(length + 2, int), "valid") == length + 2
    starts, taken = [], np.zeros(len(obs), bool)
    for s in rng.permutation(np.flatnonzero(ok)):
        if len(starts) == PER_MARKER:
            break
        if not taken[s:s + length + 2].any():
            starts.append(s + 1); taken[s:s + length + 2] = True
    return starts


def score(rows, base, test, truth, hidden_j, preds, only=None):
    for p in POINTS:
        if only is not None and p not in only:
            continue
        c = [f"{p}_{a}" for a in "xyz"]
        sel = hidden_j[c[0]].isna().to_numpy() & truth[c[0]].notna().to_numpy()
        if not sel.any():
            continue
        t = truth[c].to_numpy()[sel]
        row = {**base, "test": test, "joint": p, "n": int(sel.sum())}
        for k, pr in preds.items():
            e = np.linalg.norm(pr[c].to_numpy()[sel] - t, axis=1)
            row[k] = float(np.nanmean(e)) if np.isfinite(e).any() else np.nan
            row[k + "_cov"] = float(np.isfinite(e).mean())
        rows.append(row)


def one(job):
    pid, held, others, pool, whole_only = job
    markers_all = S9.BODY_MARKERS + S9.EXTRA
    tmpl = S9.templates_for(others)[0]
    pooled = S9.templates_for(pool, markers_all, limit=len(pool))[0]
    rows = []
    for ds, pp in held:
        df = S9.with_hand(pd.read_csv(CLEAN / ds / f"{pp}_body.csv"), S9.sources(ds, pp, None)[1])
        markers = [m for m in markers_all if f"{m}_x" in df.columns]
        truth = joints(df)
        base = {"pid": pid, "piece": pp}
        # whole-piece loss of one marker
        for m in markers:
            if df[f"{m}_x"].notna().mean() < 0.8:
                continue
            hid = df.copy(); hid[[f"{m}_x", f"{m}_y", f"{m}_z"]] = np.nan
            fl, _ = TF.fill_template(hid, tmpl, [m])
            fp, _ = TF.fill_template(hid, pooled, [m])
            uses = [p for p, ms in POINTS.items() if any(x.rstrip("*") in m for x in ms)]
            score(rows, {**base, "marker": m}, "whole", truth, joints(hid),
                  {"template": joints(fl), "pooled": joints(fp)}, uses)
        if whole_only:
            continue
        # gaps
        tests = dict(GAPS, edge_3s=None)
        for test, L in tests.items():
            for k in range(PASSES):                 # pass k hides every PASSES-th marker, so donors stay
                rng = np.random.default_rng(zlib.crc32(f"{pp}|{test}|{k}|template".encode()))
                hid = df.copy()
                for m in markers[k::PASSES]:
                    c = [f"{m}_x", f"{m}_y", f"{m}_z"]
                    if L is None:
                        hid.loc[:EDGE - 1, c] = np.nan; hid.loc[len(df) - EDGE:, c] = np.nan
                    else:
                        for s in place_gaps(df[c[0]].notna().to_numpy(), L, rng):
                            hid.loc[s:s + L - 1, c] = np.nan
                l1 = S9.fill_markers(hid, None, {})[0]
                l12 = S9.fill_markers(hid, None, tmpl)[0]
                t_only, _ = TF.fill_template(hid, tmpl, markers)
                score(rows, {**base, "pass": k}, test, truth, joints(hid),
                      {"layer1": joints(l1), "layer12": joints(l12), "template": joints(t_only)})
    print(f"  {pid}: {len(held)} held-out pieces, {len(rows)} rows")
    return rows


def run(workers, whole_only=False):
    by = {}
    for ds in ("220819", "221112", "240523", "240828"):
        for f in sorted((CLEAN / ds).glob("*_body.csv")):
            pp = f.name[:-len("_body.csv")]
            by.setdefault(TF.performer(pp), []).append((ds, pp))
    jobs = []
    for pid, items in sorted(by.items()):
        if len(items) < HOLDOUT + 3:
            continue
        order = sorted(items, key=lambda x: zlib.crc32(x[1].encode()))
        pool = [x for q, its in sorted(by.items()) if q != pid
                for x in (its if len(its) <= S9.POOL_PIECES else
                          [its[i] for i in np.linspace(0, len(its) - 1, S9.POOL_PIECES).astype(int)])]
        jobs.append((pid, order[:HOLDOUT], order[HOLDOUT:], pool, whole_only))
    print(f"Stage 07 s10: {len(jobs)} performers x {HOLDOUT} held-out pieces")
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(one, jobs) for r in part]
    e = pd.DataFrame(rows)
    EVAL.mkdir(parents=True, exist_ok=True)
    e.to_csv(EVAL / ("template_errors_whole.csv" if whole_only else "template_errors.csv"), index=False)
    meth = ["layer1", "layer12", "template", "pooled"]

    def wmean(g):
        out = {}
        for k in meth:
            if k in g and g[k].notna().any():
                out[k] = np.average(g[k].fillna(0), weights=g["n"] * g[k].notna())
                out[k + "_cov"] = np.average(g[k + "_cov"], weights=g["n"])
        return pd.Series(out)
    print("\nmean 3D joint error (mm) and coverage, weighted by samples\n" + e.groupby("test").apply(wmean).round(3).to_string())
    print("\nwhole-piece loss, by joint\n" + e[e.test == "whole"].groupby("joint").apply(wmean).round(2).to_string())
    print("\nedge_3s, by joint\n" + e[e.test == "edge_3s"].groupby("joint").apply(wmean).round(2).to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--whole-only", action="store_true", help="only the whole-piece tests (own and pooled templates)")
    a = ap.parse_args()
    run(a.workers, a.whole_only)
