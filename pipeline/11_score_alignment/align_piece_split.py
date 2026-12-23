"""Align Stage 6 Graded (T2) piece MIDI to Set1 reference scores.

For every non-excluded T2 piece in the selected datasets:
  - piece_id known (manual review > manifest auto-resolution): align the piece
    against that piece's reference score.
  - piece_id unknown: identify it by alignment. Candidate scores are ranked by
    duration-weighted pitch-class histogram similarity, the top TOP_K are
    aligned, and the candidate with the highest performance match rate is
    accepted when it satisfies `accept_identification`. Each candidate also
    records the score span its matches cover and how densely (diagnostic only:
    the DTW matcher spreads matches over the whole score even for excerpts, so
    span density is not a usable acceptance signal).

Output (per aligned piece):
  Data/Pipeline/04_piece_split/{ds}/{stem}.alignment.json
      {trial_stem, piece_idx, pool_id, score_source, midi_source, elapsed_sec,
       alignment: {version, matcher, stats, matches, ...},
       identification: {...}}          # only for score-identified pieces
  Data/Pipeline/04_piece_split/{ds}/_score_identification.json
      every identification attempt (accepted or not) with candidate stats

An existing alignment file is kept when its pool_id equals the resolved
piece_id and all of its matches still land on the current MIDI notes;
otherwise it is moved to `_backups/score_alignment/` and recomputed.
Alignment is stochastic (Parangonar samples combinations), so kept files are
what make downstream builds reproducible.

Usage:
    python pipeline/11_score_alignment/align_piece_split.py
    python pipeline/11_score_alignment/align_piece_split.py --datasets 240809 --workers 8
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from src.align import align_one  # noqa: E402
from src.clean_audiveris_xml import clean_mxl  # noqa: E402
from src.set1_alignment import (  # noqa: E402
    POOL_BY_SCORE_FILE, SCORE_FILES, SCORE_ROOT, SPLIT_ROOT,
    load_alignment_doc, load_manifests, load_midi_notes, load_score_notes,
    match_pairs, resolve_piece_id,
)

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_DATASETS = ["240809", "240828"]
GRADED_TASK = 2
TOP_K = 5
MIN_NOTES_TO_IDENTIFY = 50
MIN_MATCHED_TO_ACCEPT = 100
ACCEPT_RULE = ("n_matched >= 100 and (perf_match_rate >= 0.90 or "
               "(perf_match_rate >= 0.65 and score_match_rate >= 0.60))")


def accept_identification(n_matched: int, score_rate: float, perf_rate: float) -> bool:
    """Acceptance rule for a score-identified piece (see ACCEPT_RULE).

    Either nearly all of the performance is explained by the score (excerpts
    of long pieces), or most of both sides match.
    """
    if n_matched < MIN_MATCHED_TO_ACCEPT:
        return False
    return perf_rate >= 0.90 or (perf_rate >= 0.65 and score_rate >= 0.60)


def coverage_stats(result: dict, score_table: dict) -> dict:
    """Span of the score covered by the matches and how densely it is covered."""
    matched = {m["score_id"] for m in result["matches"]}
    onsets = [score_table[i]["onset_quarter"] for i in matched if i in score_table]
    if not onsets:
        return {"n_matched": 0, "span_quarter": None, "n_score_in_span": 0, "span_density": 0.0}
    lo, hi = min(onsets), max(onsets)
    in_span = sum(1 for n in score_table.values() if lo <= n["onset_quarter"] <= hi)
    return {"n_matched": len(matched), "span_quarter": [lo, hi],
            "n_score_in_span": in_span, "span_density": round(len(matched) / in_span, 4)}


def _pc_hist(pitches, weights) -> np.ndarray:
    h = np.zeros(12)
    for p, w in zip(pitches, weights):
        h[int(p) % 12] += float(w)
    return h / (np.linalg.norm(h) + 1e-9)


def _align_job(args: tuple[str, str]) -> tuple[str, str, dict | None, str | None, float]:
    score_path, midi_path = args
    warnings.filterwarnings("ignore")
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = align_one(score_path, midi_path)
        return score_path, midi_path, result, None, time.time() - t0
    except Exception as exc:  # noqa: BLE001
        return score_path, midi_path, None, f"{type(exc).__name__}: {exc}", time.time() - t0


def _doc(trial_stem: str, piece_idx: int, pool_id: str, score_file: str, midi_path: Path,
         result: dict, elapsed: float, identification: dict | None) -> dict:
    doc = {
        "trial_stem": trial_stem,
        "piece_idx": piece_idx,
        "pool_id": pool_id,
        "score_source": (SCORE_ROOT / score_file).as_posix(),
        "midi_source": midi_path.as_posix(),
        "elapsed_sec": round(elapsed, 2),
        "alignment": result,
    }
    if identification is not None:
        doc["identification"] = identification
    return doc


def run(datasets: list[str], workers: int, force: bool) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        clean_dir = Path(tmp)
        clean_paths: dict[str, Path] = {}
        score_tables: dict[str, dict] = {}
        score_hist: dict[str, np.ndarray] = {}
        for f in sorted(POOL_BY_SCORE_FILE):
            dst = clean_dir / f
            clean_mxl(SCORE_ROOT / f, dst)
            notes = load_score_notes(dst)
            clean_paths[f] = dst
            score_tables[f] = {n["score_id"]: n for n in notes}
            score_hist[f] = _pc_hist([n["pitch"] for n in notes], [n["duration_quarter"] for n in notes])

        jobs: list[tuple[str, str]] = []
        plan: list[dict] = []
        for ds in datasets:
            trials, manual = load_manifests(ds)
            for trial in trials:
                if trial.get("task") != GRADED_TASK:
                    continue
                for piece in trial["pieces"]:
                    if piece.get("excluded"):
                        continue
                    stem = f"{trial['trial_stem']}_p{piece['piece_idx']}"
                    midi_path = SPLIT_ROOT / ds / f"{stem}.mid"
                    if not midi_path.is_file():
                        continue
                    pool_id, source, _ = resolve_piece_id(
                        trial["trial_stem"], piece["piece_idx"], manual, piece.get("identified"))
                    notes = load_midi_notes(midi_path)
                    existing = load_alignment_doc(ds, stem)
                    item = {"ds": ds, "trial": trial, "piece": piece, "stem": stem,
                            "midi_path": midi_path, "notes": notes, "pool_id": pool_id,
                            "source": source, "existing": existing}

                    if pool_id:
                        if pool_id not in SCORE_FILES:
                            print(f"  skip {stem}: no reference score for {pool_id}")
                            continue
                        score_file = SCORE_FILES[pool_id]
                        if existing and not force and existing.get("pool_id") == pool_id:
                            pairs, _ = match_pairs(existing["alignment"], notes, score_tables[score_file])
                            if pairs is not None:
                                continue
                        item["mode"] = "align"
                        item["candidates"] = [score_file]
                    else:
                        if existing and not force and (existing.get("identification") or {}).get("accepted"):
                            f = SCORE_FILES.get(existing["pool_id"])
                            if f and match_pairs(existing["alignment"], notes, score_tables[f])[0] is not None:
                                continue
                        if len(notes) < MIN_NOTES_TO_IDENTIFY:
                            continue
                        h = _pc_hist([n["pitch"] for n in notes], [n["offset"] - n["onset"] for n in notes])
                        ranked = sorted(score_hist, key=lambda f: -float(h @ score_hist[f]))[:TOP_K]
                        item["mode"] = "identify"
                        item["candidates"] = ranked
                        item["pc_similarity"] = {f: round(float(h @ score_hist[f]), 4) for f in ranked}
                    plan.append(item)
                    jobs += [(str(clean_paths[f]), str(midi_path)) for f in item["candidates"]]

        print(f"{len(plan)} pieces to align/identify, {len(jobs)} alignments")
        results: dict[tuple[str, str], tuple[dict | None, str | None, float]] = {}
        with ProcessPoolExecutor(workers) as ex:
            for score_path, midi_path, result, err, dt in ex.map(_align_job, jobs):
                results[(Path(score_path).name, midi_path)] = (result, err, dt)

        attempts: dict[str, list[dict]] = {ds: [] for ds in datasets}
        for item in plan:
            ds, stem, trial, piece = item["ds"], item["stem"], item["trial"], item["piece"]
            split_dir = SPLIT_ROOT / ds
            cand_stats = []
            for f in item["candidates"]:
                result, err, dt = results[(f, str(item["midi_path"]))]
                if result is None:
                    cand_stats.append({"score_file": f, "error": err})
                    continue
                pairs, reason = match_pairs(result, item["notes"], score_tables[f])
                cand_stats.append({
                    "score_file": f, "pool_id": POOL_BY_SCORE_FILE[f],
                    "pc_similarity": item.get("pc_similarity", {}).get(f),
                    "score_match_rate": round(result["stats"]["score_match_rate"], 4),
                    "perf_match_rate": round(result["stats"]["perf_match_rate"], 4),
                    **coverage_stats(result, score_tables[f]),
                    "consistent": pairs is not None, "inconsistency": reason,
                    "_result": result, "_elapsed": dt,
                })
            valid = [c for c in cand_stats if c.get("consistent")]

            if item["mode"] == "align":
                if not valid:
                    print(f"  FAIL {stem}: alignment failed or inconsistent {cand_stats[0].get('error') or cand_stats[0].get('inconsistency')}")
                    continue
                best, identification, pool_id = valid[0], None, item["pool_id"]
            else:
                valid.sort(key=lambda c: (-c["perf_match_rate"], -c["score_match_rate"]))
                best = valid[0] if valid else None
                accepted = bool(best) and accept_identification(
                    best["n_matched"], best["score_match_rate"], best["perf_match_rate"])
                identification = {
                    "method": "score_alignment",
                    "accepted": accepted,
                    "rule": ACCEPT_RULE,
                    "n_notes": len(item["notes"]),
                    "candidates": [{k: v for k, v in c.items() if not k.startswith("_")} for c in cand_stats],
                }
                attempts[ds].append({"stem": stem, "best": best and best["score_file"],
                                     "pool_id": best and best["pool_id"], **identification})
                pool_id = best["pool_id"] if best else None
                tag = "ok" if accepted else "no "
                print(f"  {tag} identify {stem}: {pool_id} score={best and best['score_match_rate']} "
                      f"perf={best and best['perf_match_rate']} density={best and best['span_density']} "
                      f"matched={best and best['n_matched']}")
                if not accepted or pool_id not in SCORE_FILES:
                    continue

            out = split_dir / f"{stem}.alignment.json"
            if out.exists():
                backup_dir = split_dir / "_backups" / "score_alignment"
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(out), backup_dir / f"{stem}.alignment.{time.strftime('%Y%m%d%H%M%S')}.json")
            doc = _doc(trial["trial_stem"], piece["piece_idx"], pool_id, best["score_file"],
                       item["midi_path"], best["_result"], best["_elapsed"], identification)
            out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
            if item["mode"] == "align":
                print(f"  ok   align {stem}: {pool_id} score={best['score_match_rate']} perf={best['perf_match_rate']}")

        for ds, rows in attempts.items():
            if rows:
                (SPLIT_ROOT / ds / "_score_identification.json").write_text(
                    json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="recompute even when an existing alignment is valid")
    args = ap.parse_args()
    run(args.datasets, args.workers, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
