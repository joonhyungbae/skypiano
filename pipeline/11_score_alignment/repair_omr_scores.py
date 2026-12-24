"""Stage 11: correct the Audiveris scores of the other eleven graded pieces against the vector PDF.

pdf_score.py reads every printed note of a bar with exact coordinates. Bar by bar, the notes of the cleaned
Audiveris score are compared with them; bars that agree are left alone. In the others the vertical columns
(notes struck together) of both are matched in order, wrong pitches are replaced, missing notes added and
notes that are not printed removed. Rhythm stays Audiveris's, except in the bars of REBUILD, whose recognised
rhythm was wrong: they are written anew from the PDF with the onsets given here (read from the print).

The result is checked: every bar must hold exactly the printed notes, and columns must keep their order.
The Audiveris files stay as they are (the fingering benchmark uses their score_ids).

Writes Data/Score/set1_repaired/<same name as set1_xml>.mxl and _repairs.csv (every change)

Usage (from the repository root; needs pymupdf and partitura):
  python pipeline/11_score_alignment/repair_omr_scores.py
"""
from __future__ import annotations

import collections as C
import contextlib
import copy
import csv
import io
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction as F
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdf_score  # noqa: E402
from src.clean_audiveris_xml import clean_mxl  # noqa: E402
from src.set1_alignment import SCORE_FILES, SCORE_ROOT  # noqa: E402

OUT = Path("Data/Score/set1_repaired")
PIECES = [p for p in SCORE_FILES if p not in {m[4] for m in pdf_score.META.values()} | {"silvery_waves"}]
E8 = [F(i, 2) for i in range(12)]
RAIN = {1: [0, F(3, 4), 1, 3], 2: [F(1, 2), F(3, 2), 2, F(5, 2), F(7, 2)]}
TRIPLETS = [(F(i, 3), F(1, 3), (3, 2)) for i in range(12)]
# (piece, bar) -> staff -> onset of each column in quarters, or (onset, duration, tuplet)
REBUILD = {
    **{("chopin_raindrop", b): RAIN for b in (3, 7, 22, 26)},
    ("chopin_raindrop", 4): {1: [0, 1, F(3, 2), 2] + [(3 + F(i, 7), F(1, 7), (7, 2)) for i in range(7)],
                             2: [F(1, 2), F(3, 2), F(5, 2), F(7, 2)]},
    ("chopin_raindrop", 11): {1: [0, F(1, 2), 1, F(3, 2), 2, 3, F(15, 4)], 2: E8[:8]},
    ("chopin_raindrop", 15): {1: [0, F(1, 2), 1, F(3, 2), 2, 3, F(7, 2)], 2: E8[:8]},
    ("chopin_raindrop", 17): {1: [0, F(1, 2), 1, F(3, 2), 2, 3, F(7, 2)], 2: E8[:8]},
    **{("chopin_raindrop", b): {1: [0, F(3, 4), 1, 3], 2: E8[:8]} for b in (1, 5, 20, 24)},
    **{("chopin_raindrop", b): {1: [0, 3], 2: E8[:8]} for b in (2, 6, 19, 21, 25)},
    ("chopin_raindrop", 13): {1: [0, 1, 3], 2: E8[:8]},
    ("chopin_raindrop", 23): {1: [0, 1, F(3, 2), 2] + [(3 + F(i, 7), F(1, 7), (7, 2)) for i in range(7)],
                              2: [F(1, 2), F(3, 2), F(5, 2), F(7, 2)]},
    ("chopin_raindrop", 43): {1: E8[:8], 2: [0]},
    ("chopin_raindrop", 39): {1: E8[:8], 2: [0]},
    ("schumann_traumerei", 3): {1: [0, F(1, 2), 1, 3, F(7, 2)], 2: [0, 1, 3, F(7, 2)]},
    ("schumann_traumerei", 19): {1: [0, F(1, 2), 1, 3, F(7, 2)], 2: [0, 1, 3, F(7, 2)]},
    ("schumann_traumerei", 7): {1: [0, F(1, 2), 1, F(5, 2), 3, F(7, 2)], 2: [0, 1]},
    ("chopin_raindrop", 27): {1: [0], 2: E8[1:8]},
    ("chopin_prelude_op28_no4", 19): {1: [0, F(1, 2)] + TRIPLETS[3:6] + [2, F(7, 2)], 2: E8[:8]},
    ("clementi_op36_no1", 28): {1: [0, 1, F(3, 2), 2, 3], 2: [0]},
    **{("schumann_traumerei", b): {1: [0, 1, 2, F(5, 2), 3, F(7, 2)], 2: [0, 1]} for b in (2, 6, 18, 22)},
    ("schumann_traumerei", 24): {1: E8[:8], 2: [0, 1, F(3, 2), 2, 3, F(7, 2)]},
    ("chopin_prelude_op28_no4", 13): {1: E8[:6] + TRIPLETS[9:], 2: [0]},
    ("chopin_waltz_op18_eb", 7): {1: [0, 1, F(3, 2), 2], 2: [0, 1, 2]},
    ("chopin_minute_waltz", 11): {1: [0, 1, F(3, 2), 2, F(5, 2)], 2: [0]},
    # the two notes closing the trill are printed after the last sixteenth of the bar
    ("mozart_k545_1", 25): {1: [0, (F(15, 4), F(1, 8), None), (F(31, 8), F(1, 8), None)], 2: [F(i, 4) for i in range(16)]},
    ("clementi_op36_no1", 43): {1: [0] + TRIPLETS[3:9], 2: TRIPLETS[:3]},
    ("clementi_op36_no1", 49): {1: TRIPLETS[:9], 2: [0, 1, 2]},
    ("schumann_traumerei", 17): {1: [0, F(1, 2), F(3, 2), 2, 3], 2: [0, 1, F(3, 2), 2, F(5, 2), 3, F(7, 2)]},
    **{("clementi_op36_no1", b): {1: [0, 2], 2: TRIPLETS[:9]} for b in (39, 40, 41)},
    ("chopin_nocturne_op9_no2", 2): {1: [0, F(3, 2), 2, F(5, 2), 3, F(9, 2), F(11, 2)], 2: E8},
}
# time signatures Audiveris missed
TIME = {("clementi_op36_no1", 39): (3, 4)}
# one head printed for two voices: Audiveris wrote both notes, which is right
TWO_VOICES = {("chopin_waltz_op18_eb", b) for b in (17, 18, 19, 50, 51, 52)}
STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
TYPE = {F(4): "whole", F(2): "half", F(1): "quarter", F(1, 2): "eighth", F(1, 4): "16th", F(1, 8): "32nd", F(1, 16): "64th"}
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()


def name(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


# ── the printed notes ──

def read_arcs(pdf) -> dict[int, list]:
    out = C.defaultdict(list)
    for p in pdf:
        for x in p.get_drawings():
            its = x["items"]
            if len(its) == 2 and all(i[0] == "c" for i in its):
                a, b = sorted((its[0][1], its[0][4]), key=lambda q: q.x)
                out[p.number].append((a.x, a.y, b.x, b.y))
    return out


def new_line(m, before) -> bool:
    return (m["page"], m["sys"]) != (before["page"], before["sys"])


def arc_ends_at(n, m, before, arcs, inside: bool) -> bool:
    """A tie ends at head n: from the bar before (also over a line break) or, with inside, from this bar."""
    for x0, y0, x1, y1 in arcs[m["page"]]:
        if not (-4 < n["x"] - x1 + 3 < 11 and abs(n["y"] - y1) < 7):
            continue
        if abs(y0 - y1) < .6:
            pool = ([m] if inside else []) + ([before] if before and not new_line(m, before) else [])
            same = [z for q in pool for c in q["chords"] for z in c["notes"] if z["x"] < n["x"] - 3
                    and (z["staff"], z["step"], z["oct"]) == (n["staff"], n["step"], n["oct"])]
            # from the last such head: an arc over a repeated note is a slur
            if same and -5 < x0 - max(z["x"] for z in same) < 12:
                return True
        if before and new_line(m, before) and n["x"] - 30 < x0 < n["x"] - 1 and n["x"] - x1 < 9:
            return True
    return False


def printed(piece: str):
    """Bars of pdf_score.decode, with 8va lines and accidentals carried over a barline by a tie applied."""
    pdf_score.FILES[piece] = Path(SCORE_FILES[piece]).stem
    with contextlib.redirect_stdout(io.StringIO()):
        bars = pdf_score.decode(piece)
    pdf = pymupdf.open(pdf_score.R + pdf_score.FILES[piece] + ".pdf")
    arcs = read_arcs(pdf)
    for before, m in zip(bars, bars[1:]):
        for c in m["chords"]:
            for n in c["notes"]:
                if n["grace"] or any(e["staff"] == n["staff"] and e["x"] < c["x"] - 3 for e in m["chords"]):
                    continue
                same = [z for e in before["chords"] for z in e["notes"]
                        if (z["staff"], z["step"], z["oct"]) == (n["staff"], n["step"], n["oct"])]
                if same and arc_ends_at(n, m, before, arcs, False):
                    alter = max(same, key=lambda z: z["x"])["alter"]
                    n["pitch"] += alter - n["alter"]
                    n["alter"] = alter
    for pg in pdf:
        signs = [ch["origin"] for b in pg.get_text("rawdict")["blocks"] for l in b.get("lines", [])
                 for s in l["spans"] for ch in s["chars"] if ord(ch["c"]) == 0xe510]
        lines = [(i[1], i[2]) for x in pg.get_drawings() if x.get("dashes") and x["dashes"] != "[] 0"
                 for i in x["items"] if i[0] == "l" and abs(i[1].y - i[2].y) < .1]
        ms = [m for m in bars if m["page"] == pg.number]
        for x, y in signs:
            _, end = min(lines, key=lambda q: abs(q[0].x - x) + abs(q[0].y - y))
            top = {m["sys"]: min(n["y"] for q in ms if q["sys"] == m["sys"] for c in q["chords"] for n in c["notes"]) for m in ms}
            line = min((q for q in top if top[q] > y - 15), key=lambda q: top[q])
            for m in ms:
                for n in (n for c in m["chords"] for n in c["notes"]):
                    if m["sys"] == line and n["staff"] == 1 and x - 4 <= n["x"] <= end.x + 1:
                        n["oct"] += 1
                        n["pitch"] += 12
    s = pdf_score.staff_space(pdf[0])
    return bars, arcs, s


def columns(chords, s) -> list[list]:
    out = []
    for c in sorted(chords, key=lambda c: c["x"]):
        if out and c["x"] - out[-1][0]["x"] < 1.6 * s:
            out[-1].append(c)
        else:
            out.append([c])
    return out


# ── the MusicXML ──

def pitch_of(e) -> int:
    p = e.find("pitch")
    return 12 * (int(p.findtext("octave")) + 1) + STEP[p.findtext("step")] + int(float(p.findtext("alter") or 0))


def set_pitch(e, n) -> None:
    p = e.find("pitch")
    for q in list(p):
        p.remove(q)
    ET.SubElement(p, "step").text = n["step"]
    if n["alter"]:
        ET.SubElement(p, "alter").text = str(n["alter"])
    ET.SubElement(p, "octave").text = str(n["oct"])
    for a in e.findall("accidental"):
        e.remove(a)


def walk(m, div):
    """Pitched notes of a bar with their onsets; the cursor after its last element; the bar's length."""
    t = last = end = F(0)
    out = []
    for e in m:
        d = F(e.findtext("duration") or 0) / div
        if e.tag == "backup":
            t -= d
        elif e.tag == "forward":
            t += d
        elif e.tag == "note":
            if e.find("chord") is None:
                last = t
                t += d
            if e.find("pitch") is not None:
                out.append(dict(e=e, on=last, dur=d, staff=int(e.findtext("staff") or 1), pitch=pitch_of(e),
                                grace=e.find("grace") is not None))
        end = max(end, t)
    return out, t, end


def add_chord(m, chord, notes, on, div, voice, dur=None, tuplet=None) -> list[dict]:
    """Append the notes of a printed chord (or some of them) to a bar as a voice of their own."""
    grace = chord["grace"]
    dur = dur or chord["dur"]
    X, t, _ = walk(m, div)
    # a grace note stands right before the note it decorates, in that note's voice
    main = next((x["e"] for x in X if grace and not x["grace"] and x["on"] == on and x["staff"] == chord["staff"]
                 and x["e"].find("chord") is None), None)
    if main is not None:
        voice = main.findtext("voice")
    elif t != on:
        assert ((t - on) * div).denominator == 1, (on, div)
        ET.SubElement(ET.SubElement(m, "backup" if t > on else "forward"), "duration").text = str(int(abs(t - on) * div))
    out = []
    for i, n in enumerate(sorted(notes, key=lambda n: n["pitch"])):
        if main is not None:
            e = ET.Element("note")
            m.insert(list(m).index(main), e)
        else:
            e = ET.SubElement(m, "note")
        if grace:
            ET.SubElement(e, "grace")
        if i:
            ET.SubElement(e, "chord")
        ET.SubElement(e, "pitch")
        set_pitch(e, n)
        if not grace:
            assert (dur * div).denominator == 1, (dur, div)
            ET.SubElement(e, "duration").text = str(int(dur * div))
        ET.SubElement(e, "voice").text = str(voice)
        ET.SubElement(e, "type").text = TYPE[chord["dur"] / {0: 1, 1: F(3, 2), 2: F(7, 4)}[chord["dots"]]]
        for _ in range(0 if grace else chord["dots"]):
            ET.SubElement(e, "dot")
        if tuplet:
            tm = ET.SubElement(e, "time-modification")
            ET.SubElement(tm, "actual-notes").text, ET.SubElement(tm, "normal-notes").text = map(str, tuplet)
        ET.SubElement(e, "staff").text = str(n["staff"])
        out.append(dict(e=e, on=on, dur=F(0) if grace else dur, staff=n["staff"], pitch=n["pitch"], grace=grace))
    return out


def remove_note(m, e) -> None:
    items = list(m)
    after = items[items.index(e) + 1] if items.index(e) + 1 < len(items) else None
    if e.find("chord") is not None:
        m.remove(e)
    elif after is not None and after.tag == "note" and after.find("chord") is not None:
        after.remove(after.find("chord"))
        m.remove(e)
    elif e.find("grace") is not None:
        m.remove(e)
    else:
        for tag in ("pitch", "accidental", "stem", "tie", "notations", "beam"):
            for y in e.findall(tag):
                e.remove(y)
        e.insert(0, ET.Element("rest"))


def match_columns(cols, onsets) -> tuple[list, list, list]:
    """Order-preserving matching of printed columns and score onsets by shared pitches and pitch classes."""
    def score(c, xs):
        a, b = [n["pitch"] for q in c for n in q["notes"]], [x["pitch"] for x in xs]
        share = lambda f: sum((C.Counter(map(f, a)) & C.Counter(map(f, b))).values())
        return 3 * share(int) + 2 * share(lambda p: p % 12) + 1 - abs(len(a) - len(b)) / 2
    keys = sorted(onsets)
    best = {(0, 0): (0, "")}
    for i in range(len(cols) + 1):
        for j in range(len(keys) + 1):
            if i or j:
                c = []
                if i and j:
                    c.append((best[i - 1, j - 1][0] + score(cols[i - 1], onsets[keys[j - 1]]), "m"))
                if i:
                    c.append((best[i - 1, j][0] - 2, "c"))
                if j:
                    c.append((best[i, j - 1][0] - 2, "a"))
                best[i, j] = max(c)
    i, j, pairs, extra_c, extra_o = len(cols), len(keys), [], [], []
    while i or j:
        w = best[i, j][1]
        if w == "m":
            i, j = i - 1, j - 1
            pairs.append((cols[i], keys[j]))
        elif w == "c":
            i -= 1
            extra_c.append(cols[i])
        else:
            j -= 1
            extra_o.append(keys[j])
    return pairs, extra_c, extra_o


def grace_onset(chord, placed, end) -> F:
    """A grace note takes the time of the next column of its staff."""
    later = [(x, on) for x, on, staff in placed if x > chord["x"] + 1 and staff == chord["staff"]]
    return min(later)[1] if later else end


def rebuild(m, bar, spec, s, div) -> list[dict]:
    for e in list(m):
        if e.tag in ("note", "backup", "forward"):
            m.remove(e)
    out, placed, voices = [], [], {}
    for staff in (1, 2):
        cols = columns([c for c in bar["chords"] if c["staff"] == staff and not c["grace"]], s)
        if len(cols) != len(spec[staff]):
            sys.exit(f"bar {bar['m']} staff {staff}: {len(cols)} columns, {len(spec[staff])} onsets")
        for col, o in zip(cols, spec[staff]):
            on, dur, tup = o if isinstance(o, tuple) else (F(o), None, None)
            for c in col:
                plain = dur is None or (tup is not None and c["dur"] != F(1, 2))  # only the eighths of a tuplet are shortened
                d = c["dur"] if plain else dur
                v = next((v for v in range((staff - 1) * 4 + 1, 99) if voices.get(v, F(0)) <= on), None)
                voices[v] = on + d
                out += add_chord(m, c, c["notes"], on, div, v, d, None if plain else tup)
                placed.append((c["x"], on, staff))
    end = max(x["on"] + x["dur"] for x in out)
    for c in bar["chords"]:
        if c["grace"]:
            out += add_chord(m, c, c["notes"], grace_onset(c, placed, end), div, 20)
    return out


def repair(piece: str, log: list) -> bytes:
    bars, arcs, s = printed(piece)
    with tempfile.TemporaryDirectory() as td:
        clean = Path(td) / "s.mxl"
        clean_mxl(SCORE_ROOT / SCORE_FILES[piece], clean)
        with zipfile.ZipFile(clean) as z:
            root = ET.fromstring(z.read(next(n for n in z.namelist() if n.endswith(".xml") and "META" not in n)))
    part = root.find("part")
    measures = part.findall("measure")
    # one time unit fine enough for everything written here
    divs = {int(d.text) for d in root.iter("divisions")}
    assert len(divs) == 1, divs
    old = divs.pop()
    div = math.lcm(old, 336)
    for d in root.iter("divisions"):
        d.text = str(div)
    for d in root.iter("duration"):
        d.text = str(int(d.text) * div // old)

    def note(what, on, was="", now="", how=""):
        log.append(dict(piece_id=piece, bar=i + 1, change=what, onset_in_bar=round(float(on), 4), was=was, now=now, how=how))

    ties = []
    for i, bar in enumerate(bars):
        if (piece, i + 1) in TWO_VOICES:
            continue
        P = [(c, n) for c in bar["chords"] for n in c["notes"]]
        if i >= len(measures):
            measures.append(ET.SubElement(part, "measure", number=str(i + 1)))
        m = measures[i]
        if (piece, i + 1) in TIME:
            at = m.find("attributes")
            if at is None:
                at = ET.Element("attributes")
                m.insert(0, at)
            for q in at.findall("time"):
                at.remove(q)
            q = ET.Element("time")
            ET.SubElement(q, "beats").text, ET.SubElement(q, "beat-type").text = map(str, TIME[piece, i + 1])
            at.insert(sum(c.tag in ("divisions", "key") for c in at), q)
            note("time signature", 0, "", "%d/%d" % TIME[piece, i + 1])
        X, _, end = walk(m, div)
        if (piece, i + 1) in REBUILD:
            before = " ".join(name(x["pitch"]) for x in X)
            X = rebuild(m, bar, REBUILD[piece, i + 1], s, div)
            note("bar rebuilt", 0, before, " ".join(name(x["pitch"]) for x in sorted(X, key=lambda x: x["on"])))
            taken = set()
            for c, n in P:
                x = next(x for x in X if id(x) not in taken and x["pitch"] == n["pitch"] and x["staff"] == n["staff"])
                taken.add(id(x))
                if not n["grace"] and arc_ends_at(n, bar, bars[i - 1] if i else None, arcs, True):
                    ties.append((m, x["e"]))
            continue
        if C.Counter(n["pitch"] for _, n in P) == C.Counter(x["pitch"] for x in X):
            continue
        onsets = C.defaultdict(list)
        for x in X:
            if not x["grace"]:
                onsets[x["on"]].append(x)
        cols = columns([c for c in bar["chords"] if not c["grace"]], s)
        if X:
            matched, extra_c, extra_o = match_columns(cols, onsets)
        else:
            assert len(cols) == 1
            matched, extra_c, extra_o = [(cols[0], F(0))], [], []
        if extra_c or extra_o:
            sys.exit(f"{piece} bar {i + 1}: {len(extra_c)} columns, {len(extra_o)} onsets unmatched; add it to REBUILD")
        placed = [(c["x"], on, c["staff"]) for col, on in matched for c in col]
        todo, spare, by_chord = [], [], C.defaultdict(list)
        for col, on in matched:
            a, b = [(c, n) for c in col for n in c["notes"]], list(onsets.get(on, []))
            for same in (lambda n, x: n["pitch"] == x["pitch"] and n["staff"] == x["staff"],
                         lambda n, x: n["pitch"] == x["pitch"],
                         lambda n, x: n["pitch"] % 12 == x["pitch"] % 12 and n["staff"] == x["staff"],
                         lambda n, x: n["staff"] == x["staff"], lambda n, x: True):
                for c, n in sorted(a, key=lambda q: q[1]["pitch"]):
                    x = next((x for x in sorted(b, key=lambda x: x["pitch"]) if same(n, x)), None)
                    if x is None:
                        continue
                    a = [q for q in a if q[1] is not n]
                    b = [q for q in b if q is not x]
                    if x["pitch"] != n["pitch"]:
                        note("pitch", on, name(x["pitch"]), name(n["pitch"]))
                        set_pitch(x["e"], n)
                    by_chord[id(c)].append(x)
            todo += [(c, n, on) for c, n in a]
            spare += b
        graces = [x for x in X if x["grace"]]
        for c, n in P:
            if c["grace"]:
                x = next((x for x in graces if x["pitch"] == n["pitch"]), None)
                if x:
                    graces = [g for g in graces if g is not x]
                else:
                    todo.append((c, n, grace_onset(c, placed, end)))
        for x in spare + graces:
            note("removed", x["on"], name(x["pitch"]))
            remove_note(m, x["e"])
        voice = 20
        for c in {id(c): c for c, _, _ in todo}.values():
            ns = [(n, on) for q, n, on in todo if q is c]
            if by_chord[id(c)]:
                x = by_chord[id(c)][0]
                for n, on in ns:
                    e = copy.deepcopy(x["e"])
                    for tag in ("chord", "accidental", "tie", "notations", "beam", "lyric"):
                        for y in e.findall(tag):
                            e.remove(y)
                    set_pitch(e, n)
                    e.insert(1 if c["grace"] else 0, ET.Element("chord"))
                    m.insert(list(m).index(x["e"]) + 1, e)
                    note("added", on, "", name(n["pitch"]), "to its chord")
                    if arc_ends_at(n, bar, bars[i - 1] if i else None, arcs, True):
                        ties.append((m, e))
            else:
                voice += 1
                new = add_chord(m, c, [n for n, _ in ns], ns[0][1], div, voice)
                for (n, on), x in zip(sorted(ns, key=lambda q: q[0]["pitch"]), new):
                    note("added", on, "", name(n["pitch"]), "grace" if c["grace"] else "own voice")
                    if not c["grace"] and arc_ends_at(n, bar, bars[i - 1] if i else None, arcs, True):
                        ties.append((m, x["e"]))

    # ties into the notes written here: the same pitch must stop where they start
    last, base = {}, F(0)
    want = {id(e) for _, e in ties}
    for i, m in enumerate(measures):
        X, _, end = walk(m, div)
        for x in sorted((x for x in X if not x["grace"]), key=lambda x: x["on"]):
            prev = last.get((x["pitch"], x["staff"]))
            if id(x["e"]) in want:
                if prev and abs(prev[1] - base - x["on"]) < F(1, 64):
                    for e, kind in ((prev[0], "start"), (x["e"], "stop")):
                        if not any(t.get("type") == kind for t in e.findall("tie")):
                            e.insert([q.tag for q in e].index("duration") + 1, ET.Element("tie", type=kind))
                    note("tied", x["on"], "", name(x["pitch"]))
                else:
                    note("tie not joined", x["on"], "", name(x["pitch"]))
            last[x["pitch"], x["staff"]] = (x["e"], base + x["on"] + x["dur"])
        base += end

    # check: every bar holds the printed notes
    if len(measures) < len(bars):
        sys.exit(f"{piece}: bars missing")
    for i, (bar, m) in enumerate(zip(bars, measures)):
        a = C.Counter(n["pitch"] for c in bar["chords"] for n in c["notes"])
        b = C.Counter(x["pitch"] for x in walk(m, div)[0])
        if a != b and (piece, i + 1) not in TWO_VOICES:
            sys.exit(f"{piece} bar {i + 1}: still differs, print {a - b}, score {b - a}")
    length = None
    for i, m in enumerate(measures):
        q = m.find("attributes/time")
        if q is not None:
            length = F(int(q.findtext("beats")) * 4, int(q.findtext("beat-type")))
        end = walk(m, div)[2]
        if end > length or (end < length and 0 < i < len(measures) - 1):
            note("bar length differs", 0, str(float(length)), str(float(end)))
    k = 0
    for e in root.iter("note"):
        if e.find("pitch") is not None:
            k += 1
            e.set("id", f"n{k}")
        else:
            e.attrib.pop("id", None)
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log: list[dict] = []
    for piece in PIECES:
        n = len(log)
        xml = repair(piece, log)
        with zipfile.ZipFile(OUT / SCORE_FILES[piece], "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(zipfile.ZipInfo("META-INF/container.xml"), '<?xml version="1.0" encoding="UTF-8"?>\n<container><rootfiles><rootfile full-path="score.xml" media-type="application/vnd.recordare.musicxml+xml"/></rootfiles></container>')
            z.writestr(zipfile.ZipInfo("score.xml"), xml, zipfile.ZIP_DEFLATED)
        print(piece, dict(C.Counter(r["change"] for r in log[n:])))
    with open(OUT / "_repairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)


if __name__ == "__main__":
    main()
