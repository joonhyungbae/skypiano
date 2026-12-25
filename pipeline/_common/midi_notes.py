"""Read a MIDI file with pretty_midi, without its error on zero-length notes.

A key press shorter than a tick starts and ends on the same tick, and pretty_midi writes the
release of that tick first. Read back, the release closes nothing and the note stays open
until the next release of its key, seconds or minutes later: a long note, and in every cut
made meanwhile a key that nobody holds. load_midi gives these notes ZERO_S instead. A note
struck again before any release was stored ends where the key is struck again.
"""
from __future__ import annotations

import mido
import pretty_midi

ZERO_S = 0.0025          # a little over one tick at 220 ticks per quarter, so that it survives writing


def zero_length_notes(path) -> set[tuple[int, int]]:
    """(pitch, tick) of the notes whose release was written before them, on the same tick:
    a release while the key is not held, then a note-on of that key."""
    out = set()
    for track in mido.MidiFile(str(path)).tracks:
        tick, held, stray = 0, {}, {}
        for m in track:
            tick += m.time
            if m.type not in ("note_on", "note_off"):
                continue
            key = (m.channel, m.note)
            if m.type == "note_on" and m.velocity > 0:
                if stray.get(key) == tick:
                    out.add((m.note, tick))
                    del stray[key]
                else:
                    held[key] = True
            elif held.get(key):
                held[key] = False
            else:
                stray[key] = tick
    return out


def load_midi(path) -> pretty_midi.PrettyMIDI:
    pm = pretty_midi.PrettyMIDI(str(path))
    zero = zero_length_notes(path)
    for inst in pm.instruments:
        by_pitch: dict[int, list] = {}
        for n in inst.notes:
            by_pitch.setdefault(n.pitch, []).append(n)
        for pitch, notes in by_pitch.items():
            notes.sort(key=lambda n: (n.start, n.end))
            for n in notes:
                if (pitch, pm.time_to_tick(n.start)) in zero:
                    n.end = n.start + ZERO_S
            for a, b in zip(notes, notes[1:]):
                if a.end > b.start > a.start:
                    a.end = b.start
    return pm


def settle(pm: pretty_midi.PrettyMIDI) -> pretty_midi.PrettyMIDI:
    """The notes as the ticks of the file can hold them, so that they are read back as written.
    What is left at time 0 of a note cut off there is dropped when it is under a tick; any other
    note keeps at least one tick; a note ends at the latest where its key is struck again; of
    two notes of a key on one tick the longer stays."""
    tick = 60.0 / (120.0 * pm.resolution)
    for inst in pm.instruments:
        last: dict[int, tuple[pretty_midi.Note, int]] = {}
        drop = set()
        for n in sorted(inst.notes, key=lambda n: (n.start, n.end)):
            a, b = round(n.start / tick), round(n.end / tick)
            if b <= a:
                if a == 0:
                    drop.add(id(n))
                    continue
                n.end = (a + 1) * tick
            if n.pitch in last:
                m, ma = last[n.pitch]
                if ma == a:
                    m.end = max(m.end, n.end)
                    drop.add(id(n))
                    continue
                if round(m.end / tick) > a:
                    m.end = a * tick
            last[n.pitch] = (n, a)
        inst.notes = [n for n in inst.notes if id(n) not in drop]
    return pm
