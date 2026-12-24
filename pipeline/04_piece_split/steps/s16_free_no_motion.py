"""
Stage 04 step 16: the professional free repertoire recorded without motion data.

The hand and body captures of eight free takes of 240828 (P03, P04, P06, P07) do
not exist (_common/known_absences.json, kinds motion_data). Their audio, MIDI and
video do. Stage 01 cuts a take by its motion file, so it never saw them; this step
cuts them from the session recording instead, by the MIDI:

  piece  0.5 s before the first onset to 0.5 s after the last note stops sounding
  take   2 s before the first onset to 3 s after the last note stops sounding

A piece is the stretch of the session holding the given time, between silences of
at least SILENCE_S without a note onset. Titles were read from the notes: 0831 is
Le Gibet (the labels say "Ondine (second piece)"), and P04 played the etude (0533)
before La Valse (0534), the labels list them the other way round.

Writes, in the form Stages 01, 03 and 04 give every other take: the trial and piece
audio and MIDI, the Stage 03 clock record, and the entries of _mapping.json,
_pieces.json and _pieces_resolved.json (boundary_basis "session_silence", which
Stage 05 takes as the confirmation of the window). Rerunning replaces them.
Next: s05_slice_piece_videos.py --views Top, Stage 05, measure_video_offsets.py
--new, build_trials.py, build_manifest.py.

Usage (from the repository root):
  python pipeline/04_piece_split/steps/s16_free_no_motion.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pretty_midi
from pydub import AudioSegment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _common.logic_dequantize import played_session_midi  # noqa: E402
from _common.score_follow import sounding_end, sustain_spans  # noqa: E402
from _common.slicing import slice_audio, slice_midi  # noqa: E402

DS = "240828"
PIPE = Path("Data/Pipeline")
SILENCE_S = 10.0
MIN_NOTE_S = 0.002             # shorter: the notes of no length Logic leaves where a recording was stopped
# node, session file, [(raw stem, a time inside the piece on the session clock, title)] in play order
TAKES = [
    ("N4", "240828sub04", [("240828sub0432", 3420.0, "Chopin Etude Op. 10 No. 4"),
                           ("240828sub0433", 3530.0, "Bach Prelude and Fugue in C-sharp Major, BWV 848")]),
    ("N5", "240828sub05", [("240828sub0533", 3750.0, "Chopin Etude Op. 10 No. 10"),
                           ("240828sub0534", 4200.0, "Ravel La Valse")]),
    ("N7", "240828sub07", [("240828sub0736", 3350.0, "Chopin Sonata No. 2, 1st movement"),
                           ("240828sub0737", 3700.0, "Ravel Jeux d'eau")]),
    ("N8", "240828sub08", [("240828sub0830", 2950.0, "Chopin Mazurka Op. 17 No. 4"),
                           ("240828sub0831", 3300.0, "Ravel Gaspard de la Nuit, Le Gibet")]),
]


def put(path: Path, rows: list[dict]) -> None:
    """Replace or append the rows of a list of trials, by trial_stem."""
    d = json.loads(path.read_text(encoding="utf-8"))
    cur = d["trials"] if isinstance(d, dict) else d
    new = {r["trial_stem"]: r for r in rows}
    cur[:] = [t for t in cur if t.get("trial_stem") not in new] + rows
    if isinstance(d, dict):
        d.setdefault("task_summary", {})["9"] = len(rows)
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def session(a) -> tuple[list, list, list]:
    node, stem, items = a
    midi = played_session_midi(DS, stem)
    pm = pretty_midi.PrettyMIDI(str(midi))
    notes = sorted((n.start, n.end) for i in pm.instruments for n in i.notes if n.end - n.start >= MIN_NOTE_S)
    ons = [s for s, _ in notes]
    pedal = sustain_spans(midi)
    audio = AudioSegment.from_wav(str(Path("Data/Raw") / DS / "C0" / node / "Audio" / f"{stem}.wav"))
    dur = len(audio) / 1000
    maps, pieces, log = [], [], []
    for k, (raw, inside, title) in enumerate(items, 1):
        i = j = next(x for x, t in enumerate(ons) if t >= inside)
        while i > 0 and ons[i] - ons[i - 1] < SILENCE_S:
            i -= 1
        while j + 1 < len(ons) and ons[j + 1] - ons[j] < SILENCE_S:
            j += 1
        first, last = ons[i], max(sounding_end(e, pedal, ons, dur) for _, e in notes[i:j + 1])
        nxt = ons[j + 1] if j + 1 < len(ons) else dur
        s0, s1 = round(first - 2.0, 4), round(min(last + 3.0, nxt - 0.5, dur), 4)
        trial = f"{DS}_C0_{node}_T9_P{k}_t1"
        a0, b0 = round(first - 0.5 - s0, 3), round(min(last + 0.5, s1) - s0, 3)
        norm = PIPE / "01_ingest/Normalized" / DS / f"C0_{node}"
        cut = PIPE / "04_piece_split" / DS
        sync = PIPE / "03_sync/midi_motion/Aligned" / DS
        slice_audio(audio, s0, s1, norm / "audio" / f"{trial}.wav")
        slice_midi(midi, s0, s1, norm / "midi" / f"{trial}.mid")
        slice_midi(midi, s0, s1, sync / f"{raw}.mid")
        slice_audio(audio, s0, s1, cut / f"{trial}.wav")
        whole = AudioSegment.from_wav(str(cut / f"{trial}.wav"))
        slice_audio(whole, a0, b0, cut / f"{trial}_p1.wav")
        slice_midi(sync / f"{raw}.mid", a0, b0, cut / f"{trial}_p1.mid")
        n = j + 1 - i
        (sync / f"{raw}.json").write_text(json.dumps({
            "stem": raw, "dataset": DS, "session_midi": stem, "timecode_start_sec": s0, "timecode_end_sec": s1,
            "trial_duration_sec": round(s1 - s0, 2), "alignment_method": "session_clock",
            "note": "no motion data: audio and MIDI cut at the same session time (Stage 04 s16)",
            "n_midi_notes": n, "n_motion_frames": 0}, indent=2), encoding="utf-8")
        maps.append({"trial_stem": trial, "raw_stem": raw, "task": 9, "canonical_p": k, "canonical_t": 1,
                     "status": "no_motion", "exclusion_intervals": [], "session_start_sec": s0,
                     "session_end_sec": s1, "duration_sec": round(s1 - s0, 3),
                     "raw_sources": {"audio": f"{stem}.wav [{s0:.3f}-{s1:.3f}]", "midi": f"{stem}.mid [{s0:.3f}-{s1:.3f}]"}})
        pieces.append({"trial_stem": trial, "raw_stem": raw, "task": 9, "has_body": False, "has_hand": False,
                       "body_status": "expected_absent", "n_pieces": 1, "excluded_pieces": [], "n_excluded": 0,
                       "pieces": [{"piece_idx": 1, "start_sec": a0, "end_sec": b0, "n_notes": n,
                                   "first_onset": round(first - s0, 3), "last_offset": round(last - s0, 3),
                                   "excluded": False, "boundary_basis": "session_silence",
                                   "identified": {"resolved_piece_id": title, "resolution_source": "notes"}}]})
        log.append(f"{trial}: {title}; session {s0:.2f}-{s1:.2f}, piece {a0}-{b0}, {n} notes, "
                   f"silence before {first - ons[i - 1]:.1f} s, after {nxt - ons[j]:.1f} s")
    put(norm / "_mapping.json", maps)
    return pieces, log


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(session, TAKES))
    rows = [p for ps, _ in out for p in ps]
    for name in ("_pieces.json", "_pieces_resolved.json"):
        put(PIPE / "04_piece_split" / DS / name, rows)
    print("\n".join(line for _, log in out for line in log))
