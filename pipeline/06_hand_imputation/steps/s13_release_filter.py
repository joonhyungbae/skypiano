#!/usr/bin/env python3
"""
Stage 06 step s13: from the model's gap fills to the released hand_imputed.csv and hand_imputed_mask.csv.

The fills come from the four-session model (scripts/release_impute4_jl.py of the imputation repository, --imp-root),
which leaves a marker never observed in a recording empty. This step, per recording and hand:

  1. chain     P06 had no marker on the last finger joint (D) in any recording. It is placed from the other markers of
               the same finger by a regression fitted on the other 2024 professionals (mask 2).
  2. anatomy   empties the filled markers of a joint angle or bone length outside the performer's measured range
               (angles: 0.5-99.5 percentile +- 5 degrees; lengths: median +- 20 %; the performers of the same year
               where a performer has too few measured values).
  3. floating  empties filled markers that no chain of neighbouring markers joins to an observed one.

Observed values never change (checked for every recording). Mask: 0 observed or empty, 1 filled, 2 placed by step 1.

Usage (from the repository root; needs the imputation repository on disk):
  python pipeline/06_hand_imputation/steps/s13_release_filter.py --version 0.4.6 --imp-root DIR --fills DIR --out DIR
         [--jobs 24] [--only SUBSTRING]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHAIN_PERFORMER, CHAIN_SESSION = "P06", "240828"
FINGERS = {f: [f + c for c in ("CMDF" if f == "T" else "MPDF")] for f in "TIMRL"}
SRC: dict[str, str] = {}
SESSION: dict[str, str] = {}
NAMES: dict[str, list[str]] = {}
REF: dict = {}
CHAIN = None
CH = None


def performer(p: str) -> str:
    return p.split("/")[1]


def cols(hand: str) -> list[str]:
    return [m + a for m in NAMES[hand] for a in ("_x", "_y", "_z")]


def observed(p: str) -> dict[str, np.ndarray]:
    """hand.csv without the values hand_suspect_mask.csv marks, per hand [frames, 21, 3]."""
    d = pd.read_csv(SRC[p + "/hand.csv"], float_precision="round_trip")
    s = pd.read_csv(SRC[p + "/hand_suspect_mask.csv"])
    out = {}
    for h in NAMES:
        x = d[cols(h)].to_numpy(float).reshape(-1, 21, 3)
        x[(s[cols(h)].to_numpy() == 1).reshape(-1, 21, 3).any(-1)] = np.nan
        out[h] = x
    return out


def features(x: np.ndarray, names: list[str]) -> dict[str, tuple[np.ndarray, list[int]]]:
    """Bone lengths (mm) and joint angles (degrees): name -> (value per frame, the markers it is made of)."""
    ix = {n[1:]: i for i, n in enumerate(names)}
    s = names[0][0]
    sg = 1 if s == "R" else -1
    out = {}
    with np.errstate(all="ignore"):
        lat = x[:, ix["LM"]] - x[:, ix["IM"]]
        lat = lat / np.linalg.norm(lat, axis=1, keepdims=True)
        for f in "IMRLT":
            j = [ix[m] for m in FINGERS[f]]
            v = [x[:, j[i + 1]] - x[:, j[i]] for i in range(3)]
            ln = [np.linalg.norm(a, axis=1) for a in v]
            for i in range(3):
                out[f"{s}{f}_len{i + 1}"] = (ln[i], j[i:i + 2])
            for i, joint in ((0, "PIP"), (1, "DIP")):
                a, b = v[i] / ln[i][:, None], v[i + 1] / ln[i + 1][:, None]
                if f == "T":
                    out[f"{s}T_{joint}bend"] = (np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))), j[i:i + 3])
                    continue
                out[f"{s}{f}_{joint}flex"] = (np.degrees(np.arctan2(sg * (np.cross(a, b) * lat).sum(1), (a * b).sum(1))),
                                              j[i:i + 3])
                out[f"{s}{f}_{joint}side"] = (np.degrees(np.arcsin(np.clip((b * lat).sum(1), -1, 1))
                                                         - np.arcsin(np.clip((a * lat).sum(1), -1, 1))), j[i:i + 3])
    return out


def _measured(p: str):
    r = []
    for h, x in observed(p).items():
        for n, (v, _) in features(x[::6], NAMES[h]).items():
            r.append((n, v[np.isfinite(v)].astype("f4")))
    return p, r


def reference(paths: list[str], jobs: int) -> dict:
    """(performer or year, feature) -> (0.5 percentile, 99.5 percentile, median) of the measured values."""
    g = defaultdict(list)
    with ProcessPoolExecutor(jobs) as ex:
        for p, r in ex.map(_measured, paths, chunksize=8):
            for n, v in r:
                if len(v):
                    g[performer(p), n].append(v)
                    g["20" + SESSION[p][:2], n].append(v)
    out = {}
    for k, v in g.items():
        v = np.concatenate(v)
        if len(v) >= (1500 if k[0][0] == "P" else 3000):
            out[k] = (np.percentile(v, .5), np.percentile(v, 99.5), np.median(v))
    return out


def fit_chain(paths: list[str], jobs: int):
    by = defaultdict(list)
    for p in paths:
        if SESSION[p] == CHAIN_SESSION and performer(p) != CHAIN_PERFORMER:
            by[performer(p)].append(p)
    pick = [p for v in by.values() for p in random.sample(v, min(30, len(v)))]
    x, h, s = [], [], []
    with ProcessPoolExecutor(jobs) as ex:
        for p, o in zip(pick, ex.map(observed, pick, chunksize=4)):
            for hand in NAMES:
                x.append(o[hand][::3]), h.append(hand), s.append(f"{performer(p)}_{SESSION[p]}")
    return CH.ChainModel.fit(x, h, s)


def implausible(x: np.ndarray, fill: np.ndarray, hand: str, p: str) -> np.ndarray:
    """[frames, 21]: filled markers of an angle or length outside the measured range."""
    cut = np.zeros_like(fill)
    for n, (v, js) in features(x, NAMES[hand]).items():
        r = REF.get((performer(p), n)) or REF.get(("20" + SESSION[p][:2], n))
        if r is None:
            continue
        with np.errstate(all="ignore"):
            b = ((v < r[2] * .8) | (v > r[2] * 1.2)) if "len" in n else ((v < r[0] - 5) | (v > r[1] + 5))
        b &= np.isfinite(v)
        for j in js:
            cut[:, j] |= b & fill[:, j]
    return cut


def floating(on: np.ndarray, fill: np.ndarray, hand: str) -> np.ndarray:
    """[frames, 21]: filled markers not joined to an observed marker through neighbours along the fingers."""
    ix = {n[1:]: i for i, n in enumerate(NAMES[hand])}
    edges = [(ix[a], ix[b]) for f in FINGERS.values() for a, b in zip(["Wrist"] + f, f)]
    ok = on & ~fill
    while True:
        n = ok.sum()
        for a, b in edges:
            ok[:, a] |= on[:, a] & ok[:, b]
            ok[:, b] |= on[:, b] & ok[:, a]
        if ok.sum() == n:
            return on & ~ok


def job(t: tuple[str, str, str]):
    p, fills, out = t
    src = Path(fills) / p
    d = pd.read_csv(src / "hand_imputed.csv", float_precision="round_trip")
    m = pd.read_csv(src / "hand_imputed_mask.csv")
    obs, stat = observed(p), {}
    for h in NAMES:
        c = cols(h)
        x = d[c].to_numpy(float).reshape(-1, 21, 3)
        k = m[c].to_numpy().reshape(-1, 21, 3)[..., 0].copy()
        seen = np.isfinite(obs[h]).all(-1)
        never = np.where(~seen.any(0))[0]
        s = {"markers": k.size, "model": int((k > 0).sum()), "chain": 0}
        if performer(p) == CHAIN_PERFORMER:
            new, done = CH.place_markers(x[None], list(never), h, CHAIN, "reg")
            for j in done:
                o = np.isfinite(new[0][:, j]).all(-1)
                x[:, j], k[:, j] = np.where(o[:, None], new[0][:, j], np.nan), np.where(o, 2, 0)
                s["chain"] += int(o.sum())
        cut = implausible(x, k > 0, h, p)
        x[cut], k[cut] = np.nan, 0
        loose = floating(np.isfinite(x).all(-1), k > 0, h)
        x[loose], k[loose] = np.nan, 0
        if not np.array_equal(x[seen], obs[h][seen]) or (k[seen] > 0).any():
            raise ValueError(f"{p}: an observed value changed")
        d[c], m[c] = x.reshape(len(x), -1), np.repeat(k[..., None], 3, 2).reshape(len(k), -1)
        s.update(implausible=int(cut.sum()), floating=int(loose.sum()), filled=int((k > 0).sum()),
                 empty=int((~np.isfinite(x).all(-1)).sum()), never=[NAMES[h][j] for j in never])
        stat[h] = s
    q = Path(out) / p
    q.mkdir(parents=True, exist_ok=True)
    for f, n in ((d, "hand_imputed.csv"), (m, "hand_imputed_mask.csv")):
        f.to_csv(q / f"{n}.part", index=False)
        os.replace(q / f"{n}.part", q / n)
    return p, stat


def setup(version: str, imp_root: str) -> list[str]:
    """Read the version's tables and the imputation repository's modules; returns the recordings with hand motion."""
    global CH
    sys.path.insert(0, imp_root)
    from src.features.schema import hand_markers
    from src.training import impihamo_chain
    CH = impihamo_chain
    NAMES.update({h: [m.replace("wrist", "Wrist") for m in hand_markers(h)] for h in ("left", "right")})
    rel = Path("Data/Release") / f"v{version}"
    SRC.update({r["release_path"]: r["source_path"] for r in csv.DictReader(open(rel / "manifest.csv"))})
    SESSION.update({r["path"]: r["session"] for r in csv.DictReader(open(rel / "performances.csv"))})
    return sorted(p for p in SESSION if p + "/hand.csv" in SRC)


def main() -> None:
    global REF, CHAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--imp-root", required=True, help="checkout of the imputation repository")
    ap.add_argument("--fills", required=True, help="<fills>/<release path>/hand_imputed.csv and _mask.csv of the model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--only", default="", help="only recordings whose path contains this (references still use all)")
    a = ap.parse_args()
    paths = setup(a.version, a.imp_root)
    random.seed(1)
    REF = reference(paths, a.jobs)
    CHAIN = fit_chain(paths, a.jobs)
    todo = [p for p in paths if a.only in p]
    lost = [p for p in todo if not (Path(a.fills) / p / "hand_imputed.csv").exists()]
    if lost:
        sys.exit(f"{len(lost)} recordings have no fills, e.g. {lost[0]}")
    with ProcessPoolExecutor(a.jobs) as ex:              # workers are forked: they see the references above
        stats = dict(ex.map(job, [(p, a.fills, a.out) for p in todo], chunksize=2))
    Path(a.out, "_filter_stats.json").write_text(json.dumps(stats))
    tot = defaultdict(lambda: defaultdict(int))
    for p, st in stats.items():
        for s in st.values():
            for k, v in s.items():
                if k != "never":
                    tot[performer(p)][k] += v
                    tot["all"][k] += v
    for k in sorted(tot):
        t = tot[k]
        print(k, {n: f"{100 * v / t['markers']:.2f}%" for n, v in t.items() if n != "markers"})
    print(f"{len(stats)} recordings -> {a.out}")


if __name__ == "__main__":
    main()
