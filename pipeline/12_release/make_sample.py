"""
Stage 12: a one-performance sample of a release, to look at before asking for access.

Writes Data/Release/sample/ (same layout as the release: data/, scores/, metadata/,
plus README.md and LICENSE.txt) and Data/Release/SKY-Piano-sample.zip. The files are
those of the release; the metadata tables keep only the rows of the sample.

Usage (from the repository root, after build_manifest.py and gz_store.py):
  python pipeline/12_release/make_sample.py --version 0.4.2
"""
from __future__ import annotations

import argparse
import csv
import io
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gz_store import ensure, published_path          # noqa: E402
from upload_hf import BIBTEX, LICENSE                # noqa: E402

REL = Path("Data/Release")
PIECE = "data/P07/graded/mozart_k545_1/r1"           # every kind of file a performance can have

README = """---
pretty_name: SKY-Piano sample
license: cc-by-nc-nd-4.0
tags:
- music
- piano
- motion-capture
- midi
---

# SKY-Piano sample

One performance of the [SKY-Piano dataset](https://huggingface.co/datasets/SKY-Piano/SKY-Piano)
(version {version}), with every kind of file a performance can have: Mozart, Sonata
No. 16 in C major, K. 545, first movement, played by professional pianist P07 ({dur:.0f} s).
No access request is needed for this sample.

Download everything as one file, `SKY-Piano-sample.zip` ({mb:.0f} MB), or:

```
hf download SKY-Piano/SKY-Piano-sample --repo-type dataset --local-dir SKY-Piano-sample --exclude "*.zip"
```

## Files

In `{piece}/`:

| File | Content |
|---|---|
| `audio.wav`, `midi.mid` | audio and MIDI |
| `hand.csv.gz`, `body.csv.gz` | hand markers and body joints, 120 fps, as recorded |
| `hand_imputed.csv.gz`, `body_imputed.csv.gz` | the same with gaps filled |
| `*_mask.csv.gz` | which values are filled or suspect |
| `kinematics.csv.gz` | segment centres, joint angles, fingertip speed, hand span |
| `fingering.csv.gz`, `fingering_imputed.csv.gz`, `fingering_human.csv.gz` | hand and finger of every note: from motion, from filled motion, checked and labeled by a person |
| `contact.csv.gz` | key held by each finger, 120 fps, computed from MIDI, fingering and motion |
| `score_alignment.csv.gz` | score note of every played note |
| `top.mp4`, `left.mp4`, `right.mp4`, `right_low.mp4` | video; faces are masked in the side views |

`scores/` holds the score (MusicXML and its note list), `metadata/` the rows of the
dataset's tables for this performance. The card of the full dataset describes every file.

## Reading it

```python
import pandas as pd

d = "SKY-Piano-sample/{piece}/"
hand = pd.read_csv(d + "hand.csv.gz")          # row k is time k / 120 s of the audio and MIDI
notes = pd.read_csv(d + "fingering_human.csv.gz")
videos = pd.read_csv("SKY-Piano-sample/metadata/videos.csv")
# MIDI time = clip time * clock_rate + video_offset_s
```

## License

CC BY-NC-ND 4.0 with the Additional Permission for Research Use, as the full dataset
(see LICENSE.txt).

## Citation

```bibtex
{bibtex}
```
"""


def rows(path: Path, keep) -> bytes:
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        out = io.StringIO()
        w = csv.DictWriter(out, r.fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(x for x in r if keep(x))
    return out.getvalue().encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    a = ap.parse_args()
    v, out, zf = REL / f"v{a.version}", REL / "sample", REL / "SKY-Piano-sample.zip"
    man = list(csv.DictReader(open(v / "manifest.csv", encoding="utf-8")))
    piece = PIECE.split("/")[3]
    man = [m for m in man if m["release_path"].startswith(PIECE + "/")
           or m["release_path"] in (f"scores/{piece}.mxl", f"scores/{piece}_notes.csv")]
    files = ensure(man)
    if out.exists():
        shutil.rmtree(out)
    for m in man:
        dst = out / published_path(m["release_path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[m["release_path"]], dst)
    pid = str(int(PIECE.split("/")[1][1:]))
    meta = {"performances.csv": lambda r: r["path"] == PIECE,
            "participants.csv": lambda r: r["participant_id"] == pid,
            "repertoire.csv": lambda r: r["piece_id"] == piece,
            "videos.csv": lambda r: r["release_path"].startswith(PIECE + "/")}
    (out / "metadata").mkdir()
    for name, keep in meta.items():
        (out / "metadata" / name).write_bytes(rows(v / name, keep))
    shutil.copyfile(LICENSE, out / "LICENSE.txt")
    perf = next(csv.DictReader(rows(v / "performances.csv", meta["performances.csv"]).decode().splitlines()))
    readme = lambda mb: README.format(version=a.version, piece=PIECE, mb=mb, bibtex=BIBTEX,
                                      dur=float(perf["take_end_sec"]) - float(perf["take_start_sec"]))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    (out / "README.md").write_text(readme(size / 1e6), encoding="utf-8")
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_STORED) as z:       # the contents are compressed already
        for f in sorted(p for p in out.rglob("*") if p.is_file()):
            z.write(f, Path("SKY-Piano-sample") / f.relative_to(out))
    print(f"{out}: {sum(f.is_file() for f in out.rglob('*'))} files, {size / 1e6:.1f} MB; {zf}: {zf.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
