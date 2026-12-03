"""
Stage 08 Step 05: human fingering labels per released performance.

The paper's audit labeled every note of three 240828 graded performances by
hand in the annotation tool (web/annotate). The labels come as one flat file,

    Data/Pipeline/08_fingering/Human/fingering.json
        {"<sample stem>#<note index>": finger_int, ...}
        finger_int 1..5 = L1..L5, 6..10 = R1..R5 (thumb .. little finger)

keyed by the note index of the tool's note list (Data/web_annotate/data/
notes.json, which also names each sample's source piece stem). That list
orders the notes of a chord differently from the release, and it was made
from the 1/16-quantized MIDI the Logic export held (see
pipeline/_common/logic_dequantize.py), so its onsets are up to 125 ms off the
released ones. A label is therefore matched by pitch and rank: the k-th note
of a pitch in the tool list (by onset; notes tied at one quantized time by
their length, which the quantize kept) is the k-th note of that pitch in the
release (by onset). Undoing the quantize never reorders the
notes of one key (no key is re-pressed before its release), so the ranks
agree; a pair whose onsets differ by more than MAX_SHIFT_S stops the step.
The release note list is the one Step 04 wrote (Notes/raw/{dataset}/{stem}.csv),
which follows midi.mid.

Output, one CSV per labeled performance (keyed by the source piece stem, as
pipeline/12_release/build_manifest.py keys its sources):
    Data/Pipeline/08_fingering/Notes/human/{dataset}/{stem}.csv
        note_idx  onset  offset  pitch   as in fingering.csv
        hand      L | R
        finger    1 (thumb) .. 5 (little finger)

Every note must be matched and every label used, or the step stops.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

LABELS = Path("Data/Pipeline/08_fingering/Human/fingering.json")
NOTES = Path("Data/web_annotate/data/notes.json")
RELEASE_NOTES = Path("Data/Pipeline/08_fingering/Notes/raw")
OUT = Path("Data/Pipeline/08_fingering/Notes/human")


MAX_SHIFT_S = 0.13      # quantize grid 125 ms: a played onset is at most half a step plus a tick away


def main() -> None:
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
    by_stem: dict[str, list[dict]] = defaultdict(list)
    for n in notes:
        by_stem[n["trial_alias"]].append(n)
    used = 0
    for stem, tool_notes in by_stem.items():
        ds = stem.split("_")[0]
        src = RELEASE_NOTES / ds / f"{stem}.csv"
        rows = list(csv.DictReader(src.open(encoding="utf-8")))
        if len(rows) != len(tool_notes):
            sys.exit(f"{stem}: {len(tool_notes)} labeled notes, {len(rows)} in {src}")
        rel: dict[int, list[dict]] = defaultdict(list)
        for r in sorted(rows, key=lambda r: float(r["onset"])):
            rel[int(r["pitch"])].append(r)
        tool: dict[int, list[dict]] = defaultdict(list)
        for n in sorted(tool_notes, key=lambda n: (float(n["onset_sec"]), n["note_idx"])):
            tool[int(n["pitch"])].append(n)
        pairs = []
        for p, ns in tool.items():
            rs = rel.get(p, [])
            if len(ns) != len(rs):
                sys.exit(f"{stem}: pitch {p}: {len(ns)} labeled notes, {len(rs)} released")
            # notes of one key quantized to one time tie in the tool list: the quantize
            # moved whole notes, so a note keeps its length; pair the tied ones by it
            i = 0
            while i < len(ns):
                j = i
                while j + 1 < len(ns) and float(ns[j + 1]["onset_sec"]) == float(ns[i]["onset_sec"]):
                    j += 1
                if j > i:
                    run = ns[i:j + 1]
                    for k in range(i, j + 1):
                        dur = float(rs[k]["offset"]) - float(rs[k]["onset"])
                        best = min(run, key=lambda n: abs(float(n["offset_sec"]) - float(n["onset_sec"]) - dur))
                        run.remove(best)
                        ns[k] = best
                i = j + 1
            pairs += zip(ns, rs)
        out = {}
        for n, r in sorted(pairs, key=lambda x: x[0]["note_idx"]):
            label = labels.get(f"{n['trial']}#{n['note_idx']}")
            if label is None or not 1 <= int(label) <= 10:
                sys.exit(f"{n['trial']}#{n['note_idx']}: no finger label ({label!r})")
            if abs(float(n["onset_sec"]) - float(r["onset"])) > MAX_SHIFT_S:
                sys.exit(f"{n['trial']}#{n['note_idx']}: pitch {n['pitch']} at {n['onset_sec']} s pairs with "
                         f"release note {r['note_idx']} at {r['onset']} s")
            v = int(label)
            out[int(r["note_idx"])] = {"note_idx": r["note_idx"], "onset": r["onset"], "offset": r["offset"],
                                       "pitch": r["pitch"], "hand": "L" if v <= 5 else "R",
                                       "finger": v if v <= 5 else v - 5}
            used += 1
        dst = OUT / ds / f"{stem}.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["note_idx", "onset", "offset", "pitch", "hand", "finger"])
            w.writeheader()
            w.writerows(out[i] for i in sorted(out))
        print(f"{stem}: {len(out)} notes -> {dst}")
    if used != len(labels):
        sys.exit(f"{len(labels) - used} labels in {LABELS} matched no note")


if __name__ == "__main__":
    main()
