"""
Carry the score <-> MIDI alignments of the 2024 graded pieces over to the played
MIDI timing (pipeline/_common/logic_dequantize.py).

An alignment ({stem}.alignment.json, from pipeline/11_score_alignment/
align_piece_split.py) names each matched MIDI note by pitch and onset
(midi_time_sec), and readers find the note within 1 ms of that onset. The
alignments were made on the quantized MIDI; they are a stochastic artifact, so
they are not run again: each match is moved to the same note in the corrected
piece instead. The note is found in the session MIDI by its quantized onset
(the piece's quantized original, located in its session), and the corrected
piece's note of that pitch nearest to its played onset (within
logic_dequantize.MATCH_TOL_S) takes the match: midi_time_sec and
midi_duration_sec are rewritten from it. Score ids, pitches and the matcher's
statistics are kept. A match whose note cannot be found stops the file, which
is then reported and left as it was.

Inputs:  Data/Pipeline/11_score_alignment/240828/*.alignment.json
         Data/Pipeline/04_piece_split/240809/*.alignment.json
         piece MIDI before (Data/Pipeline/_backups/dequantize_2024/04_piece_split/)
         and after the correction (Data/Pipeline/04_piece_split/)
Originals are copied to Data/Pipeline/_backups/dequantize_2024/<path> first, and
every run starts from them.

Usage (from the repository root):
    python pipeline/_common/retime_score_alignments.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pretty_midi

sys.path.insert(0, "pipeline")
from _common import logic_dequantize as L  # noqa: E402

PIPE = Path("Data/Pipeline")
BACKUP = PIPE / "_backups" / "dequantize_2024"
SOURCES = [("240828", PIPE / "11_score_alignment" / "240828"), ("240809", PIPE / "04_piece_split" / "240809")]


def notes(path: Path) -> list[tuple[int, float, float]]:
    pm = pretty_midi.PrettyMIDI(str(path))
    return [(n.pitch, n.start, n.end) for i in pm.instruments for n in i.notes]


def retime(ds: str, doc: dict, stem: str) -> tuple[dict | None, str]:
    old_mid = BACKUP / "04_piece_split" / ds / f"{stem}.mid"
    new_mid = PIPE / "04_piece_split" / ds / f"{stem}.mid"
    if not old_mid.exists() or not new_mid.exists():
        return None, "piece MIDI missing"
    loc = L.locate(old_mid, ds)
    if loc is None:
        return None, "piece not located in its session"
    sess, off = loc
    by_pitch = {}
    for n in L.dataset_notes(ds)[sess]:
        by_pitch.setdefault(n.pitch, []).append(n)
    cur = {}
    for p, s, e in notes(new_mid):
        cur.setdefault(p, []).append((s, e))
    used_s, used_c = set(), set()
    out = []
    for m in doc["alignment"]["matches"]:
        p, t = m["midi_pitch"], m["midi_time_sec"]
        cands = sorted((n for n in by_pitch.get(p, []) if id(n) not in used_s
                        and abs(n.on_q - t - off) <= L.MATCH_TOL_S), key=lambda n: abs(n.on_q - t - off))
        if cands:
            c = cands[0]
            used_s.add(id(c))
            played = max(0.0, c.on - off)    # played before the piece start: cut to 0 there
        elif t <= L.MATCH_TOL_S:
            played = 0.0                      # a note cut at the piece start stays at 0
        else:
            return None, f"pitch {p} at {t:.3f} s: no session note"
        best = min(((abs(s - played), k) for k, (s, _) in enumerate(cur.get(p, [])) if (p, k) not in used_c),
                   default=None)
        if best is None or best[0] > L.MATCH_TOL_S:
            return None, f"pitch {p} at {t:.3f} s: no corrected note near {played:.3f} s"
        used_c.add((p, best[1]))
        s, e = cur[p][best[1]]
        out.append({**m, "midi_time_sec": s, "midi_duration_sec": e - s})
    new = json.loads(json.dumps(doc))
    new["alignment"]["matches"] = out
    new["midi_retimed"] = "played timing, see pipeline/_common/retime_score_alignments.py"
    return new, f"{len(out)} matches"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ok = bad = 0
    for ds, d in SOURCES:
        for f in sorted(d.glob("*.alignment.json")):
            bak = BACKUP / f.relative_to(PIPE)
            src = bak if bak.exists() else f
            doc = json.loads(src.read_text(encoding="utf-8"))
            stem = f.name[:-len(".alignment.json")]
            new, why = retime(ds, doc, stem)
            if new is None:
                bad += 1
                print(f"  LEFT {f.name}: {why}")
                continue
            ok += 1
            if not args.dry_run:
                if not bak.exists():
                    bak.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, bak)
                f.write_text(json.dumps(new, indent=1), encoding="utf-8")
    print(f"retimed {ok}, left {bad}{' (dry run)' if args.dry_run else ''}")


if __name__ == "__main__":
    main()
