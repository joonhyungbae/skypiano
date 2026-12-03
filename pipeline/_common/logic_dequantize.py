"""
Undo the Logic Pro region quantize baked into the 2024 session MIDI exports.

The 2024 sessions (240523, 240809, 240828) were recorded in Logic Pro with the
MIDI regions set to quantize 1/16. Logic keeps that quantize non-destructive:
each note is stored at its quantized position together with the signed offset
back to the played position. "Export as MIDI File" writes the quantized
positions, so every note-on of Data/Raw/<ds>/.../MIDI/<stem>.mid sits on a
125 ms grid (120 BPM, 1/16), and every note-off is moved by the same amount
(Logic moves the whole note and keeps its length).

The played timing is still in the project file
(Data/Raw/<ds>/.../LogicX/<stem>.logicx/Alternatives/000/ProjectData). Its
event sequences ("qSvE" chunks, one per MIDI region) are lists of 16-byte
units; a note takes three units:

    unit 0  [0] 0x90|channel   [4:8] position (u32, 960 ticks per quarter,
            relative to the region)   [11] velocity   [12] pitch
    unit 1  [0] release velocity   [4:6] offset to the played position
            (s16, ticks)   [7] 0x89   [12:16] length (u32, ticks)
    unit 2  [7] 0xa7

Every note of the exported file is matched to one project note (same pitch,
velocity and quantized position, after the region's start is found by
voting), and its played interval is

    on  = (region start + position + offset) / 1920 s     (120 BPM)
    off = on + length / 1920 s

Applying the offset to both ends leaves no key re-pressed before its release
in any session; applying it to the note-on only, or scaled, leaves hundreds.

Two uses:
    write_session_midi()  a session MIDI with the played timing, written at
                          960 ticks per quarter (lossless); Stage 01 slices
                          the trials from it.
    dequantize_file()     the same correction applied in place to a file cut
                          from a session (trial, piece, take), keeping its
                          time origin, resolution, controller and meta events
                          and its note count.
"""
from __future__ import annotations

import bisect
import collections
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mido

RAW_ROOT = Path("Data/Raw")
TICKS_PER_SEC = 1920          # Logic: 960 per quarter at 120 BPM
SESSIONS = {
    "240523": [("240523/C1/N0", "240523sub02")],
    "240809": [("240809/C0/N0", "240809PJH1"), ("240809/C0/N0", "240809PJH2")],
    "240828": [(f"240828/C0/N{n}", f"240828sub0{n}") for n in (4, 5, 6, 7, 8)],
}
SESSION_MIDI_ROOT = Path("Data/Pipeline/01_ingest/SessionMIDI")
EDGE_TICKS = 4                # export vs stored position of a note at a region edge (960 ppq)
MATCH_TOL_S = 0.003           # a cut file went through pretty_midi twice (220 per quarter, 2.3 ms ticks)


def project_path(node: str, stem: str) -> Path:
    return RAW_ROOT / node / "LogicX" / f"{stem}.logicx" / "Alternatives" / "000" / "ProjectData"


def export_path(node: str, stem: str) -> Path:
    return RAW_ROOT / node / "MIDI" / f"{stem}.mid"


def session_midi_path(dataset: str, stem: str) -> Path:
    return SESSION_MIDI_ROOT / dataset / f"{stem}.mid"


# ── Logic project ──

def _chunks(b: bytes):
    for m in re.finditer(rb"qSvE", b):
        s = m.start()
        n = int.from_bytes(b[s + 28:s + 36], "little")
        yield s, b[s + 36:s + 36 + n]


def project_notes(path: Path) -> list[dict]:
    """Notes of every event sequence of a Logic ProjectData file."""
    b = path.read_bytes()
    out = []
    for s, body in _chunks(b):
        i = 0
        while i + 48 <= len(body):
            if (body[i] & 0xF0) == 0x90 and body[i + 23] == 0x89:
                out.append(dict(region=s,
                                pos=struct.unpack_from("<I", body, i + 4)[0],
                                vel=body[i + 11], pitch=body[i + 12],
                                delta=struct.unpack_from("<h", body, i + 20)[0],
                                length=struct.unpack_from("<I", body, i + 28)[0]))
                i += 48
            else:
                i += 16
    return out


# ── Exported session MIDI ──

def _abs_events(mid: mido.MidiFile) -> list[tuple[int, mido.Message, int]]:
    """(absolute tick, message, track) of every event, tracks kept in file order."""
    out = []
    for k, trk in enumerate(mid.tracks):
        t = 0
        for msg in trk:
            t += msg.time
            out.append((t, msg, k))
    return out


def _is_on(msg) -> bool:
    return msg.type == "note_on" and msg.velocity > 0


def _is_off(msg) -> bool:
    return msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)


def _pairs(events) -> list[list]:
    """[on_index, off_index or None, pitch] per note, note-offs matched first-in first-out."""
    notes, open_ = [], collections.defaultdict(collections.deque)
    pending = collections.defaultdict(collections.deque)   # note-offs with no open note: (tick, index)
    order = sorted(range(len(events)), key=lambda k: (events[k][0], events[k][2], k))
    for k in order:
        t, msg, trk = events[k]
        key = (trk, getattr(msg, "channel", None), getattr(msg, "note", None))
        if _is_on(msg):
            while pending[key] and pending[key][0][0] < t:
                pending[key].popleft()                     # a stray release
            if pending[key]:
                # a zero-length note written release first: pair the two
                notes.append([k, pending[key].popleft()[1], msg.note])
                continue
            open_[key].append(len(notes))
            notes.append([k, None, msg.note])
        elif _is_off(msg):
            if open_[key]:
                notes[open_[key].popleft()][1] = k
            else:
                pending[key].append((t, k))
    return notes


@dataclass
class SessionNote:
    on_q: float       # exported (quantized) note-on, s
    off_q: float      # exported note-off, s
    pitch: int
    vel: int
    on: float         # played note-on, s
    off: float        # played note-off, s
    matched: bool


@lru_cache(maxsize=None)
def session_notes(node: str, stem: str) -> tuple[SessionNote, ...]:
    """Every note of the exported session MIDI with its played timing."""
    mid = mido.MidiFile(export_path(node, stem))
    sec_per_tick = 0.5 / mid.ticks_per_beat
    if any(m.type == "set_tempo" and m.tempo != 500000 for _, m, _ in _abs_events(mid)):
        raise ValueError(f"{stem}: tempo other than 120 BPM")
    ev = list(_abs_events(mid))
    pairs = _pairs(ev)
    scale = 960 // mid.ticks_per_beat
    exp = [(ev[a][0] * scale, p, ev[a][1].velocity, ev[b][0] if b is not None else None) for a, b, p in pairs]

    lnotes = project_notes(project_path(node, stem))
    by_key = collections.defaultdict(list)          # (pitch, vel) -> export ticks (960 ppq)
    for t, p, v, _ in exp:
        by_key[(p, v)].append(t)
    slot = collections.defaultdict(list)            # (tick, pitch, vel) -> export indices
    for i, (t, p, v, _) in enumerate(exp):
        slot[(t, p, v)].append(i)
    regions = collections.defaultdict(list)
    for n in lnotes:
        regions[n["region"]].append(n)
    hit: dict[int, dict] = {}
    left = []                                       # project notes not found at their exact position
    for ns in regions.values():
        votes = collections.Counter(t - n["pos"] for n in ns[:200] for t in by_key[(n["pitch"], n["vel"])])
        start = votes.most_common(1)[0][0]
        for n in ns:
            for i in slot.get((n["pos"] + start, n["pitch"], n["vel"]), []):
                if i not in hit:
                    hit[i] = dict(n, start=start)
                    break
            else:
                left.append(dict(n, start=start))
    # a few notes at a region edge are exported a tick or two off their stored position
    for n in left:
        at = n["pos"] + n["start"]
        for d in sorted(range(-EDGE_TICKS, EDGE_TICKS + 1), key=abs):
            i = next((i for i in slot.get((at + d, n["pitch"], n["vel"]), []) if i not in hit), None)
            if i is not None:
                hit[i] = n
                break
    out = []
    for i, (t, p, v, off_t) in enumerate(exp):
        on_q = t / (960 * 2)
        off_q = off_t * sec_per_tick if off_t is not None else on_q
        n = hit.get(i)
        if n is None:     # no stored note: keep it as exported
            out.append(SessionNote(on_q, off_q, p, v, on_q, off_q, False))
            continue
        on = (n["start"] + n["pos"] + n["delta"]) / TICKS_PER_SEC
        out.append(SessionNote(on_q, off_q, p, v, on, on + n["length"] / TICKS_PER_SEC, True))
    return tuple(out)


def dataset_notes(dataset: str) -> dict[str, tuple[SessionNote, ...]]:
    return {stem: session_notes(node, stem) for node, stem in SESSIONS[dataset]}


def write_session_midi(node: str, stem: str, out: Path) -> dict:
    """The exported session MIDI with the played note timing, at 960 ticks per quarter."""
    src = mido.MidiFile(export_path(node, stem))
    k = 960 // src.ticks_per_beat
    notes = session_notes(node, stem)
    ev = list(_abs_events(src))
    pairs = _pairs(ev)
    if len(pairs) != len(notes):
        raise RuntimeError(f"{stem}: {len(pairs)} notes in the export, {len(notes)} in the table")
    tick = {i: t * k for i, (t, _, _) in enumerate(ev)}
    for (a, b, _), n in zip(pairs, notes):
        tick[a] = round(n.on * TICKS_PER_SEC)
        if b is not None:
            tick[b] = round(n.off * TICKS_PER_SEC)
    _write(src, ev, tick, 960, out)
    return dict(notes=len(notes), unmatched=sum(not n.matched for n in notes))


def played_session_midi(dataset: str, stem: str) -> Path:
    """Path of the session MIDI with the played timing (written on first use).
    Every 2024 reader of a session MIDI takes it from here, never from Data/Raw."""
    node = next(n for n, s in SESSIONS[dataset] if s == stem)
    out = session_midi_path(dataset, stem)
    if not out.exists() or out.stat().st_mtime < export_path(node, stem).stat().st_mtime:
        write_session_midi(node, stem, out)
    return out


# ── Files cut from a session ──

def _write(src: mido.MidiFile, ev, tick: dict, tpb: int, out: Path) -> None:
    def order(i):
        msg = ev[i][1]
        # at one tick: meta first, then note-offs, then the rest (as they came)
        return (tick[i], 0 if msg.is_meta and msg.type != "end_of_track" else 3 if msg.type == "end_of_track"
                else 1 if _is_off(msg) else 2, i)
    mf = mido.MidiFile(type=src.type, ticks_per_beat=tpb)
    for k in range(len(src.tracks)):
        idx = sorted((i for i in range(len(ev)) if ev[i][2] == k), key=order)
        end = max((tick[i] for i in idx), default=0)
        track, last = mido.MidiTrack(), 0
        for i in idx:
            t = tick[i] if ev[i][1].type != "end_of_track" else end
            track.append(ev[i][1].copy(time=t - last))
            last = t
        mf.tracks.append(track)
    out.parent.mkdir(parents=True, exist_ok=True)
    mf.save(out)


def locate(path: Path, dataset: str):
    """(session stem, offset s) such that session time = file time + offset, or None.

    Quantized drills repeat the same rhythm many times, so a vote over a few notes
    can settle on a wrong repetition: the most voted offsets are scored on every
    note of the file (exported onset within MATCH_TOL_S) and the best one is kept."""
    mid = mido.MidiFile(path)
    spt = 0.5 / mid.ticks_per_beat
    ev = list(_abs_events(mid))
    ons = [(ev[a][0] * spt, p) for a, b, p in _pairs(ev) if ev[a][0] > 0]
    if len(ons) < 3:
        return None
    sample = ons[::max(1, len(ons) // 80)][:80]
    cands = dataset_notes(dataset)
    # the 240828 subjects played the same drills: a quantized rhythm can match another
    # subject's session, so the node in the file or folder name (N4..N8 / subNN) decides
    m = re.search(r"240828_C0_N(\d)|240828sub0(\d)", f"{path.parent.name}/{path.name}")
    if dataset == "240828" and m:
        cands = {k: v for k, v in cands.items() if k == f"240828sub0{m.group(1) or m.group(2)}"}
    best = None
    for stem, notes in cands.items():
        byp = collections.defaultdict(list)
        for n in notes:
            byp[n.pitch].append(n.on_q)
        for v in byp.values():
            v.sort()
        votes = collections.Counter(round(q - t, 3) for t, p in sample for q in byp[p])

        def score(off):
            k = 0
            for t, p in ons:
                v = byp[p]
                j = bisect.bisect_left(v, t + off - MATCH_TOL_S)
                k += j < len(v) and v[j] <= t + off + MATCH_TOL_S
            return k
        for off, _ in votes.most_common(15):
            sc = score(off)
            if best is None or sc > best[2]:
                best = (stem, off, sc)
    if best is None or best[2] < 0.9 * len(ons):
        return None
    return best[0], best[1]


def dequantize_file(path: Path, dataset: str, out: Path | None = None) -> dict:
    """Move every note of a file cut from a 2024 session to its played timing, in place
    (or to `out`). Time origin, ticks per beat, controller and meta events stay as they
    are; a note cut at the file's start or end keeps that cut."""
    mid = mido.MidiFile(path)
    if any(m.type == "set_tempo" and m.tempo != 500000 for _, m, _ in _abs_events(mid)):
        raise ValueError(f"{path}: tempo other than 120 BPM")
    tps = 2 * mid.ticks_per_beat
    ev = list(_abs_events(mid))
    pairs = _pairs(ev)
    loc = locate(path, dataset)
    if loc is None:
        return dict(path=str(path), status="unlocated", notes=len(pairs))
    stem, off0 = loc
    snotes = dataset_notes(dataset)[stem]
    byp = collections.defaultdict(list)
    for n in snotes:
        byp[n.pitch].append(n)
    # refine the offset from exact onsets
    resid = []
    for a, b, p in pairs:
        t = ev[a][0] / tps
        if t <= 0:
            continue
        c = min(byp[p], key=lambda n: abs(n.on_q - t - off0), default=None)
        if c is not None and abs(c.on_q - t - off0) < 0.01:
            resid.append(c.on_q - t)
    resid.sort()
    off = resid[len(resid) // 2]
    end_tick = max(t for t, _, _ in ev)
    tick = {i: t for i, (t, _, _) in enumerate(ev)}
    moved = unmatched = start_cut = spanning = 0
    shifts = []
    used: set[int] = set()
    lost_notes = []
    def place(a, b, c, new_on):
        tick[a] = new_on
        if b is not None:
            # both ends from the session note: where the quantized file had one key's
            # notes overlap, its note-offs cannot be told apart by pairing; a note
            # past the file's end keeps that cut
            tick[b] = max(min(end_tick, round((c.off - off) * tps)), new_on + 1)
        used.add(id(c))
        shifts.append(c.on - c.on_q)

    # pass 1: notes found by their onset (one session note each; a doubled note has two)
    later = []
    for a, b, p in sorted(pairs, key=lambda x: ev[x[0]][0]):
        vel = ev[a][1].velocity
        t_on = ev[a][0] / tps
        cs = sorted((n for n in byp[p] if id(n) not in used and abs(n.on_q - t_on - off) <= MATCH_TOL_S),
                    key=lambda n: (abs(n.on_q - t_on - off) > 1e-3, n.vel != vel, abs(n.on_q - t_on - off)))
        if cs:
            place(a, b, cs[0], max(0, round((cs[0].on - off) * tps)))
            moved += 1
        else:
            later.append((a, b, p))
    # pass 2: notes cut at the file start, found by their release among the session
    # notes pass 1 left (a quantized release can coincide with the next press's)
    for a, b, p in later:
        t_on = ev[a][0] / tps
        if ev[a][0] == 0 and b is not None:
            t_off = ev[b][0] / tps
            c = min((n for n in byp[p] if id(n) not in used), key=lambda n: abs(n.off_q - t_off - off), default=None)
            if c is None or abs(c.off_q - t_off - off) > MATCH_TOL_S:
                spanning += 1                    # pressed before the file and released past its end
                continue
            place(a, b, c, 0)
            moved += 1
            start_cut += 1
        else:
            unmatched += 1
            lost_notes.append((round(t_on, 4), p))
    # Rounded to the file's ticks, a release and the next press of the same key can
    # swap within one tick; a key is never re-pressed before its release, so the
    # release is held to the next press (a reader would otherwise pair them wrongly).
    clamped = 0
    keys = collections.defaultdict(list)
    for a, b, p in pairs:
        if b is not None:
            msg = ev[a][1]
            keys[(ev[a][2], msg.channel, p)].append((a, b))
    for notes_ in keys.values():
        notes_.sort(key=lambda x: (tick[x[0]], x[0]))
        for (a0, b0), (a1, _) in zip(notes_, notes_[1:]):
            if tick[b0] > tick[a1]:
                tick[b0] = max(tick[a1], tick[a0] + 1) if tick[a1] > tick[a0] else tick[b0]
                clamped += 1
    dst = out or path
    _write(mid, ev, tick, mid.ticks_per_beat, dst)
    import pretty_midi                                  # the reader users have: its note count must hold
    back = sum(len(i.notes) for i in pretty_midi.PrettyMIDI(str(dst)).instruments)
    return dict(path=str(path), status="ok" if back == len(pairs) else "notes_lost", session=stem,
                offset_s=round(off, 4), notes=len(pairs), moved=moved, start_cut=start_cut, spanning=spanning,
                unmatched=unmatched, unmatched_notes=lost_notes, release_clamped=clamped,
                max_shift_ms=round(1000 * max(map(abs, shifts)), 1) if shifts else 0.0)
