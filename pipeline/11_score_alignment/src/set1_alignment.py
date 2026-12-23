"""Shared helpers for aligning Stage 6 Graded (T2) pieces to Set1 reference scores.

Used by `align_piece_split.py` (writes `{stem}.alignment.json`) and by
`pipeline/_common/build_graded_fingering_dataset.py` (consumes them), so piece_id
resolution, score loading and match verification follow one definition.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import partitura as pt
import pretty_midi

SPLIT_ROOT = Path("Data/Pipeline/04_piece_split")
SCORE_ROOT = Path("Data/Score/set1_xml")
MATCH_ONSET_TOL_SEC = 1e-3

# pool_id -> reference score file used for alignment.
SCORE_FILES = {
    "chopin_prelude_op28_no4": "01_Chopin_Prelude_Op28_No4_E_minor.mxl",
    "chopin_waltz_op64_no2": "02_Chopin_Waltz_Op64_No2_C_sharp_minor.mxl",
    "chopin_waltz_op18_eb": "03_Chopin_Grande_Valse_Brillante_Op18_E_flat_major.mxl",
    "chopin_minute_waltz": "04_Chopin_Minute_Waltz_Op64_No1.mxl",
    "badarzewska_maidens_prayer": "05_Badarzewska_The_Maidens_Prayer.mxl",
    "beethoven_moonlight_1": "06_Beethoven_Moonlight_Sonata_Op27_No2_Mvt1.mxl",
    "mozart_k545_1": "07_Mozart_Sonata_K545_Mvt1.mxl",
    "silvery_waves": "08_Wyman_Silvery_Waves.mxl",
    "schumann_traumerei": "09_Schumann_Traumerei_Op15_No7.mxl",
    "schubert_impromptu_op90_no4": "10_Schubert_Impromptu_Op90_No4.mxl",
    "bach_prelude_c_wtc1": "11_Bach_Prelude_in_C_major_BWV846.mxl",
    "bach_minuet_g": "13_Petzold_Minuet_in_G_major_BWV_Anh_114.mxl",
    "chopin_raindrop": "14_Chopin_Prelude_Op28_No15.mxl",
    "chopin_nocturne_op9_no2": "15_Chopin_Nocturne_Op9_No2_E_flat_major.mxl",
    "clementi_op36_no1": "16_Clementi_Sonatina_Op36_No1_C_major.mxl",
}
# Mozart Twinkle Variations is split across two score files (Set A / Set B), so
# it can be identified but has no single reference score for alignment.
UNALIGNED_SCORE_FILES = {
    "12_Mozart_Twinkle_Variations_SetA.mxl": "mozart_twinkle_var",
    "17_Mozart_Twinkle_Variations_SetB.mxl": "mozart_twinkle_var",
}
POOL_BY_SCORE_FILE = {**{f: p for p, f in SCORE_FILES.items()}, **UNALIGNED_SCORE_FILES}


def load_manifests(ds: str) -> tuple[list[dict], dict]:
    """Return (_pieces_resolved.json trials, _pieces_manual.json dict)."""
    split_dir = SPLIT_ROOT / ds
    trials = json.loads((split_dir / "_pieces_resolved.json").read_text(encoding="utf-8"))
    manual_path = split_dir / "_pieces_manual.json"
    manual = json.loads(manual_path.read_text(encoding="utf-8")) if manual_path.is_file() else {}
    return trials, manual


ALIGNMENT_ROOT = Path("Data/Pipeline/11_score_alignment")


def load_alignment_doc(ds: str, stem: str) -> dict | None:
    """The piece's alignment: next to the piece MIDI, or in Stage 11's folder (240828)."""
    for path in (SPLIT_ROOT / ds / f"{stem}.alignment.json", ALIGNMENT_ROOT / ds / f"{stem}.alignment.json"):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def resolve_piece_id(trial_stem: str, piece_idx: int, manual: dict, identified: dict | None,
                     alignment_doc: dict | None = None) -> tuple[str | None, str | None, str | None]:
    """Return (piece_id, source, auto_piece_id).

    Precedence: manual review > manifest auto-resolution > score-alignment
    identification recorded in `{stem}.alignment.json`.
    """
    auto = (identified or {}).get("resolved_piece_id")
    m = manual.get(trial_stem, {}).get(str(piece_idx), {})
    if m.get("piece_id"):
        return m["piece_id"], "manual_review", auto
    if auto:
        return auto, f"auto:{(identified or {}).get('resolution_source')}", auto
    ident = (alignment_doc or {}).get("identification") or {}
    if ident.get("accepted"):
        return alignment_doc["pool_id"], "auto:score_alignment", auto
    return None, None, auto


def load_midi_notes(midi_path: Path) -> list[dict]:
    """MIDI notes in pretty_midi instrument/note order (the order FingeringMocap uses)."""
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    return [
        {"onset": float(n.start), "offset": float(n.end), "pitch": int(n.pitch),
         "velocity": int(n.velocity)}
        for inst in midi.instruments for n in inst.notes
    ]


def load_score_notes(clean_score_path: Path) -> list[dict]:
    """Note table of a cleaned score, sorted by (onset_quarter, pitch).

    The score must be cleaned with `clean_audiveris_xml.clean_mxl` first;
    partitura rejects the raw Audiveris exports (mid-piece divisions changes).
    """
    score = pt.load_score(str(clean_score_path))
    staff = {n.id: n.staff for part in score.parts for n in part.notes_tied}
    notes = []
    for row in score.note_array():
        sid = str(row["id"])
        notes.append({
            "score_id": sid,
            "onset_quarter": round(float(row["onset_quarter"]), 6),
            "duration_quarter": round(float(row["duration_quarter"]), 6),
            "pitch": int(row["pitch"]),
            "staff": staff.get(sid),
            "voice": int(row["voice"]),
        })
    notes.sort(key=lambda n: (n["onset_quarter"], n["pitch"]))
    return notes


def match_pairs(alignment: dict, notes: list[dict],
                score_by_id: dict) -> tuple[dict[int, str] | None, str | None]:
    """Map alignment matches onto {note_idx: score_id}.

    Returns (pairs, None) when every match lands on a distinct MIDI note of the
    same pitch within MATCH_ONSET_TOL_SEC and on a score note of the same pitch;
    otherwise (None, reason).
    """
    by_pitch: dict[int, list[tuple[float, int]]] = {}
    for idx, n in enumerate(notes):
        by_pitch.setdefault(n["pitch"], []).append((n["onset"], idx))

    pairs: dict[int, str] = {}
    for m in alignment["matches"]:
        cands = by_pitch.get(m["midi_pitch"])
        if not cands:
            return None, f"match pitch {m['midi_pitch']} absent from MIDI"
        onset, idx = min(cands, key=lambda c: abs(c[0] - m["midi_time_sec"]))
        if abs(onset - m["midi_time_sec"]) > MATCH_ONSET_TOL_SEC:
            return None, f"match at {m['midi_time_sec']:.3f}s has no MIDI note"
        if idx in pairs:
            return None, f"MIDI note {idx} matched twice"
        s = score_by_id.get(m["score_id"])
        if s is None or s["pitch"] != m["score_pitch"]:
            return None, f"score_id {m['score_id']} missing or pitch differs"
        pairs[idx] = m["score_id"]
    if len(set(pairs.values())) != len(pairs):
        return None, "score note matched twice"
    return pairs, None


MONOTONIC_TOL_QUARTER = 1.0


def monotonic_filter(pairs: dict[int, str], notes: list[dict], score_by_id: dict,
                     tol: float = MONOTONIC_TOL_QUARTER) -> tuple[dict[int, str], dict[int, str]]:
    """Keep the largest subset of matches whose score onsets never step back by
    more than `tol` quarters when the MIDI notes are taken in performance order.

    The DTW matcher occasionally assigns a run of notes in a repeated passage
    to an earlier occurrence in the score (steps back by whole bars). Those
    matches are dropped here so every kept score_id sits on one time-monotonic
    path. Returns (kept, dropped).
    """
    order = sorted(pairs, key=lambda i: (notes[i]["onset"], score_by_id[pairs[i]]["onset_quarter"]))
    q = np.array([score_by_id[pairs[i]]["onset_quarter"] for i in order])
    n = len(q)
    if n == 0:
        return {}, {}
    best = np.ones(n, dtype=int)
    prev = np.full(n, -1)
    for i in range(1, n):
        ok = np.flatnonzero(q[:i] <= q[i] + tol)
        if len(ok):
            j = ok[np.argmax(best[ok])]
            best[i] = best[j] + 1
            prev[i] = j
    keep = set()
    i = int(np.argmax(best))
    while i >= 0:
        keep.add(i)
        i = prev[i]
    kept = {order[k]: pairs[order[k]] for k in keep}
    dropped = {order[k]: pairs[order[k]] for k in range(n) if k not in keep}
    return kept, dropped
