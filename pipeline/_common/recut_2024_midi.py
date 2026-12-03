"""
Re-cut the 2024 piece MIDI from its Stage 03 trial MIDI after the trial MIDI got
the played timing (pipeline/_common/dequantize_2024_midi.py), by the rule that cut it first:

    04_piece_split/{ds}/{piece}.mid = the Stage 03 trial MIDI
        (03_sync/midi_motion/Aligned/{ds}/{raw_stem}.mid) in the piece's
        [start_sec, end_sec] of _pieces.json (s02_piece_split.slice_midi)

The in-place correction rounds a piece and its trial separately (a tick apart);
re-cut, a piece is its trial's window to the tick again, as Stage 12
build_trials checks, and a note at a window edge is in or out by its played time.

--verify applies the rules to the quantized originals
(Data/Pipeline/_backups/dequantize_2024/) and compares: the piece rule reproduces
every piece. Its trial check (session MIDI in the .json's timecode window,
s03_timecode_align.extract_trial_midi) reproduces only the trials whose sync was
not refined later, which is why trials keep the in-place correction.

Usage (from the repository root):
    python pipeline/_common/recut_2024_midi.py --verify      # rule check on the originals, writes nothing
    python pipeline/_common/recut_2024_midi.py               # re-cut
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pretty_midi

sys.path.insert(0, "pipeline")
from _common import logic_dequantize as L  # noqa: E402

PIPE = Path("Data/Pipeline")
BACKUP = PIPE / "_backups" / "dequantize_2024"
S03 = PIPE / "03_sync" / "midi_motion" / "Aligned"
S04 = PIPE / "04_piece_split"


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


s02 = _load("s02", "pipeline/04_piece_split/steps/s02_piece_split.py")
s03 = _load("s03", "pipeline/03_sync/midi_motion/steps/s03_timecode_align.py")


def notes(pm: pretty_midi.PrettyMIDI):
    return sorted((n.pitch, n.velocity, round(n.start, 6), round(n.end, 6)) for i in pm.instruments for n in i.notes)


def roundtrip(pm: pretty_midi.PrettyMIDI) -> pretty_midi.PrettyMIDI:
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        p = Path(f.name)
    pm.write(str(p))
    out = pretty_midi.PrettyMIDI(str(p))
    p.unlink()
    return out


def same(a: pretty_midi.PrettyMIDI, path: Path) -> bool:
    b = pretty_midi.PrettyMIDI(str(path))
    cc = lambda m: sorted((c.number, c.value, round(c.time, 6)) for i in m.instruments for c in i.control_changes)
    return notes(a) == notes(b) and cc(a) == cc(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    rep = {"trials": {}, "pieces": {}}
    for ds in L.SESSIONS:
        sess_src = {}
        for node, stem in L.SESSIONS[ds]:
            sess_src[stem] = L.export_path(node, stem) if args.verify else L.played_session_midi(ds, stem)
        pieces = {t["raw_stem"]: t for t in json.load(open(S04 / ds / "_pieces.json", encoding="utf-8"))} \
            if (S04 / ds / "_pieces.json").exists() else {}
        for jf in sorted((S03 / ds).glob("*.json")):
            j = json.load(open(jf, encoding="utf-8"))
            raw = j["stem"]
            mid = S03 / ds / f"{raw}.mid"
            if not mid.exists():
                continue
            if args.verify:
                trial = roundtrip(s03.extract_trial_midi(sess_src[j["session_midi"]], j["timecode_start_sec"],
                                                         j["timecode_end_sec"]))
            if args.verify:
                rep["trials"][str(mid)] = same(trial, BACKUP / mid.relative_to(PIPE))
            t = pieces.get(raw)
            if not t:
                continue
            for p in t.get("pieces") or []:
                pf = S04 / ds / f"{t['trial_stem']}_p{p['piece_idx']}.mid"
                if not pf.exists():
                    continue
                src = BACKUP / mid.relative_to(PIPE) if args.verify else mid
                pm = s02.slice_midi(src, p["start_sec"], p["end_sec"])
                if args.verify:
                    rep["pieces"][str(pf)] = same(roundtrip(pm), BACKUP / pf.relative_to(PIPE))
                else:
                    old = len(pretty_midi.PrettyMIDI(str(pf)).instruments[0].notes) if pretty_midi.PrettyMIDI(str(pf)).instruments else 0
                    pm.write(str(pf))
                    new = sum(len(i.notes) for i in pm.instruments)
                    rep["pieces"][str(pf)] = {"notes_before": old, "notes_after": new}
    name = "recut_verify.json" if args.verify else "recut.json"
    (BACKUP / name).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if args.verify:
        for k in ("trials", "pieces"):
            bad = [p for p, ok in rep[k].items() if not ok]
            print(f"{k}: {len(rep[k]) - len(bad)}/{len(rep[k])} reproduced by the rule; not: {bad[:10]}")
    else:
        ch = {p: v for p, v in rep["pieces"].items() if v["notes_before"] != v["notes_after"]}
        print(f"pieces re-cut {len(rep['pieces'])}; note count changed in {len(ch)}: "
              f"{list(ch.items())[:10]}")


if __name__ == "__main__":
    main()
