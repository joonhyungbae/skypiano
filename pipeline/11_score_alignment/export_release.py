"""Stage 11: the released form of the scores and the score alignments.

Writes, for the graded performances of a release version (Data/Release/v{version}/performances.csv):

  Data/Pipeline/11_score_alignment/Release/scores/<piece>.mxl        the reference score, made
        consistent by clean_audiveris_xml
  Data/Pipeline/11_score_alignment/Release/scores/<piece>_notes.csv  its notes: score_id, onset_quarter,
        duration_quarter, pitch, staff (1 = upper), voice
  Data/Pipeline/11_score_alignment/Release/<ds>/<stem>.csv           one row per note of the performance's
        midi.mid, same rows and order as fingering.csv: note_idx, onset, offset, pitch, status, score_id,
        score_onset_quarter
  Data/Pipeline/11_score_alignment/Release/_quality.csv              match rates per performance

status: match (score_id is the note's score note), unmatched (the matcher found none), dropped (the match
stepped back in the score by more than a quarter and was removed: a passage repeated in the piece).

Alignments are read from {stem}.alignment.json and never recomputed (align_pdf_score.py makes them, in
Data/Pipeline/11_score_alignment/set1_pdf/). A missing alignment, one that does not fit the current MIDI, or a
note list that differs from the released fingering stops the export.

No released score is the plain Audiveris recognition: three (PDF_SCORES) are read whole from the vector PDF by
pdf_score.py, the other eleven are corrected against it by repair_omr_scores.py. The Audiveris versions and
their alignments stay where they are: the fingering benchmark uses their score_ids.

Usage (from the repository root; needs partitura):
  python pipeline/11_score_alignment/export_release.py --version 0.3.16
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import warnings
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.clean_audiveris_xml import clean_mxl  # noqa: E402
from src.set1_alignment import (  # noqa: E402
    ALIGNMENT_ROOT, SCORE_FILES, SPLIT_ROOT, load_midi_notes,
    load_score_notes, match_pairs, monotonic_filter,
)

warnings.filterwarnings("ignore", category=UserWarning)

OUT = ALIGNMENT_ROOT / "Release"
FINGERING = Path("Data/Pipeline/08_fingering/Notes/raw")
# Pieces whose Audiveris recognition lost too many notes: scored by pdf_score.py, aligned by align_pdf_score.py
PDF_SCORES = {"beethoven_moonlight_1", "bach_prelude_c_wtc1", "badarzewska_maidens_prayer"}
PDF_SCORE_ROOT = Path("Data/Score/set1_pdf")
# The other eleven: the Audiveris score corrected against the vector PDF by repair_omr_scores.py
REPAIRED_SCORE_ROOT = Path("Data/Score/set1_repaired")
PDF_ALIGNMENTS = ALIGNMENT_ROOT / "set1_pdf"


def mxl_content(raw: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {n: z.read(n) for n in z.namelist()}


def score_file(piece: str) -> Path:
    return (PDF_SCORE_ROOT if piece in PDF_SCORES else REPAIRED_SCORE_ROOT) / SCORE_FILES[piece]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="release version whose graded performances are exported")
    ap.add_argument("--out", type=Path, default=OUT, help="write here instead (to compare before replacing a release)")
    a = ap.parse_args()
    out_root = a.out
    perf = [r for r in csv.DictReader(open(f"Data/Release/v{a.version}/performances.csv", encoding="utf-8"))
            if r["task"] == "graded"]
    midi = {r["release_path"].rsplit("/", 1)[0]: Path(r["source_path"])
            for r in csv.DictReader(open(f"Data/Release/v{a.version}/manifest.csv", encoding="utf-8"))
            if r["release_path"].endswith("/midi.mid")}
    (out_root / "scores").mkdir(parents=True, exist_ok=True)
    tables, quality = {}, []
    for r in perf:
        piece, stem, ds = r["piece_id"], midi[r["path"]].stem, r["session"]
        if piece not in tables:
            dst = out_root / "scores" / f"{piece}.mxl"
            old = dst.read_bytes() if dst.exists() else None
            clean_mxl(score_file(piece), dst)
            if old is not None and mxl_content(old) == mxl_content(dst.read_bytes()):
                dst.write_bytes(old)              # only the zip timestamps changed: keep the published file
            notes = load_score_notes(dst)
            pd.DataFrame(notes).to_csv(out_root / "scores" / f"{piece}_notes.csv", index=False)
            tables[piece] = {n["score_id"]: n for n in notes}
        score = tables[piece]
        f = PDF_ALIGNMENTS / ds / f"{stem}.alignment.json"
        doc = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
        if doc is None or doc["pool_id"] != piece:
            sys.exit(f"{stem}: no alignment to {piece}; run align_pdf_score.py")
        # fingering.csv lists the notes by onset, then pitch (pretty_midi: by note-off)
        notes = sorted(load_midi_notes(SPLIT_ROOT / ds / f"{stem}.mid"), key=lambda n: (n["onset"], n["pitch"]))
        fing = pd.read_csv(FINGERING / ds / f"{stem}.csv")
        if len(fing) != len(notes) or any(abs(o - n["onset"]) > 1e-4 or p != n["pitch"]
                                          for o, p, n in zip(fing.onset, fing.pitch, notes)):
            sys.exit(f"{stem}: MIDI notes and fingering.csv differ")
        pairs, why = match_pairs(doc["alignment"], notes, score)
        if pairs is None:
            sys.exit(f"{stem}: alignment does not fit the MIDI ({why})")
        kept, dropped = monotonic_filter(pairs, notes, score)
        out = pd.DataFrame({
            "note_idx": fing.note_idx, "onset": fing.onset, "offset": fing.offset, "pitch": fing.pitch,
            "status": ["match" if i in kept else "dropped" if i in dropped else "unmatched" for i in range(len(notes))],
            "score_id": [kept.get(i, "") for i in range(len(notes))],
            "score_onset_quarter": [score[kept[i]]["onset_quarter"] if i in kept else None for i in range(len(notes))]})
        f = out_root / ds / f"{stem}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(f, index=False)
        quality.append({"path": r["path"], "piece_id": piece, "midi_notes": len(notes), "score_notes": len(score),
                        "matched": len(kept), "dropped": len(dropped),
                        "matched_of_played": round(len(kept) / len(notes), 4),
                        "matched_of_score": round(len(kept) / len(score), 4)})
    q = pd.DataFrame(quality)
    q.to_csv(out_root / "_quality.csv", index=False)
    print(q.groupby("piece_id")[["matched_of_played", "matched_of_score"]].agg(["count", "min", "mean"]).round(3).to_string())
    print(f"{len(q)} performances, {len(tables)} scores -> {out_root}")


if __name__ == "__main__":
    main()
