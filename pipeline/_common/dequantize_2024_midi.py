"""
Apply the Logic quantize correction (pipeline/_common/logic_dequantize.py) to every
MIDI file already cut from a 2024 session (240523, 240809, 240828) in
Data/Pipeline: Stage 01 trials, Stage 03 midi_motion copies, Stage 04 pieces and
the Stage 12 release takes. Stage 03 audio_midi/ holds output of standalone legacy
tools (DTW-warped session files) that no release step reads; it is left as it is. Each file keeps its time origin, resolution, controller
and meta events and its note count; only the notes move to their played timing.

The first run copies every file to Data/Pipeline/_backups/dequantize_2024/<path>
and later runs always start from that copy, so the tool can be rerun safely.
A per-file report goes to Data/Pipeline/_backups/dequantize_2024/report.json.

Usage (from the repository root):
    python pipeline/_common/dequantize_2024_midi.py [--dry-run] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "pipeline")
from _common.logic_dequantize import SESSIONS, dequantize_file  # noqa: E402

PIPE = Path("Data/Pipeline")
BACKUP = PIPE / "_backups" / "dequantize_2024"


def targets() -> list[tuple[str, Path]]:
    out = []
    for ds in SESSIONS:
        globs = [f"01_ingest/Normalized/{ds}/*/midi/*.mid",
                 f"03_sync/midi_motion/Aligned/{ds}/*.mid",
                 f"04_piece_split/{ds}/*.mid",
                 f"12_release/trials/{ds}/*/midi.mid"]
        for g in globs:
            out += [(ds, p) for p in sorted(PIPE.glob(g))]
    return out


def one(args) -> dict:
    ds, path, dry = args
    bak = BACKUP / path.relative_to(PIPE)
    src = bak if bak.exists() else path
    if dry:
        r = dequantize_file(src, ds, out=Path(str(bak) + ".dry.mid"))
        Path(str(bak) + ".dry.mid").unlink(missing_ok=True)
        return r | {"path": str(path)}
    if not bak.exists():
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, bak)
    tmp = path.with_suffix(".dq.mid")
    r = dequantize_file(bak, ds, out=tmp)
    if r["status"] == "ok":
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)
    return r | {"path": str(path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    jobs = [(ds, p, a.dry_run) for ds, p in targets()]
    print(f"{len(jobs)} files")
    rep = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(one, jobs, chunksize=4)):
            rep.append(r)
            if r["status"] != "ok" or r.get("unmatched"):
                print("  ", r)
            if k % 100 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    BACKUP.mkdir(parents=True, exist_ok=True)
    name = "report_dry.json" if a.dry_run else "report.json"
    (BACKUP / name).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    ok = [r for r in rep if r["status"] == "ok"]
    print(f"ok {len(ok)}/{len(rep)}; notes {sum(r['notes'] for r in ok)}, moved {sum(r['moved'] for r in ok)}, "
          f"start-cut {sum(r['start_cut'] for r in ok)}, spanning {sum(r['spanning'] for r in ok)}, unmatched {sum(r['unmatched'] for r in ok)}; "
          f"unlocated {[r['path'] for r in rep if r['status'] != 'ok']}")


if __name__ == "__main__":
    main()
