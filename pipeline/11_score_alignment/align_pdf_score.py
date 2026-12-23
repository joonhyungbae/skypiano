"""Stage 11: align the graded performances of the three pdf_score.py pieces to those scores.

Same matcher and document format as align_piece_split.py. The matcher is stochastic, so an existing
alignment is kept unless --force is given.

Writes Data/Pipeline/11_score_alignment/set1_pdf/<ds>/<stem>.alignment.json

Usage (from the repository root; needs partitura and parangonar):
  python pipeline/11_score_alignment/align_pdf_score.py --version 0.3.16
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_piece_split import _align_job  # noqa: E402
from export_release import PDF_ALIGNMENTS, PDF_SCORE_ROOT, PDF_SCORES  # noqa: E402
from src.set1_alignment import SCORE_FILES, load_midi_notes, load_score_notes, match_pairs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    rel = Path(f"Data/Release/v{a.version}")
    midi = {r["release_path"].rsplit("/", 1)[0]: Path(r["source_path"])
            for r in csv.DictReader(open(rel / "manifest.csv", encoding="utf-8"))
            if r["release_path"].endswith("/midi.mid")}
    jobs = []
    for r in csv.DictReader(open(rel / "performances.csv", encoding="utf-8")):
        if r["task"] == "graded" and r["piece_id"] in PDF_SCORES:
            m = midi[r["path"]]
            out = PDF_ALIGNMENTS / r["session"] / f"{m.stem}.alignment.json"
            if a.force or not out.is_file():
                jobs.append((r["piece_id"], m, out))
    args = [(str(PDF_SCORE_ROOT / SCORE_FILES[p]), str(m)) for p, m, _ in jobs]
    with ProcessPoolExecutor(8) as ex:
        for (piece, m, out), (score, _, res, err, dt) in zip(jobs, ex.map(_align_job, args)):
            if res is None:
                sys.exit(f"{m.stem}: {err}")
            table = {n["score_id"]: n for n in load_score_notes(Path(score))}
            pairs, why = match_pairs(res, load_midi_notes(m), table)
            if pairs is None:
                sys.exit(f"{m.stem}: {why}")
            trial, idx = m.stem.rsplit("_p", 1)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"trial_stem": trial, "piece_idx": int(idx), "pool_id": piece,
                                       "score_source": score, "midi_source": m.as_posix(),
                                       "elapsed_sec": round(dt, 2), "alignment": res}, indent=2), encoding="utf-8")
            print(m.stem, piece, len(pairs), "matches")


if __name__ == "__main__":
    main()
