"""
Stage 12: send a release version to its Hugging Face dataset repository.

Reads the manifest that build_manifest.py wrote (Data/Release/v{version}/)
and uploads each listed file from where it lies in Data/ -- nothing is copied,
except that every CSV under data/ is published as <name>.csv.gz from the gzip
copies of gz_store.py (written there first when missing or stale).
Only files whose content differs from the repository's are sent; files the
repository holds that the version no longer lists are deleted. The version's
metadata tables (performances, participants, repertoire) and summary.json go
to metadata/, and a dataset card is written as README.md. The commit is tagged v{version}.

The repository is created private and gated (access requests approved by
hand, or automatically with --gated auto). Making it public is a separate,
deliberate step (--public), allowed only once the dataset license text exists
at Data/Release/LICENSE.txt (CC BY-NC-ND 4.0 with the Additional Permission for
Research Use, as approved; never edited here). It is uploaded as LICENSE.txt and
quoted in full in the card's License section.

Checks before anything is sent: every source file exists, no released path or
metadata row belongs to a session out of release scope
(paper_builders/participant_map.py), and the metadata is plain ASCII.

Content hashes are cached in Data/Release/_sha256_cache.json (keyed by path,
size and modification time), so a later version hashes only changed files.

The token is HF_TOKEN from the environment, or from .env at the repository
root (git-ignored), or the `hf auth login` credentials.

Usage (from the repository root):
  python pipeline/12_release/upload_hf.py --version 0.1.0 --repo OWNER/NAME [--dry-run]
  python pipeline/12_release/upload_hf.py --version 0.1.0 --repo OWNER/NAME --public
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_builders"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from participant_map import EXCLUDED_FROM_RELEASE  # noqa: E402
from gz_store import ensure as gz_ensure, published_path  # noqa: E402

REL = Path("Data/Release")
LICENSE = REL / "LICENSE.txt"
SHA_CACHE = REL / "_sha256_cache.json"
KEEP_REMOTE = {".gitattributes"}
BATCH = 400                      # file operations per commit

BIBTEX = """@inproceedings{bae2026skypiano,
  title     = {{SKY-Piano}: A Multimodal Piano Performance Dataset},
  author    = {Bae, Joonhyung and Park, Dawon and Kwon, Taegyun and
               Choi, Yoon-Seok and Hur, Hyeon and Obata, Satoshi and
               Kai, Shigeru and Wada, Yohei and Takahashi, Yu and
               Maezawa, Akira and Park, Jaebum and Park, Jonghwa and
               Nam, Juhan},
  booktitle = {Proceedings of the 27th International Society for Music
               Information Retrieval Conference (ISMIR)},
  address   = {Abu Dhabi, UAE},
  year      = {2026}
}"""


def load_env() -> None:
    env = ROOT / ".env"
    if "HF_TOKEN" in os.environ or not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()


def sha256(path: Path, cache: dict) -> str:
    st = path.stat()
    key = f"{path.as_posix()}|{st.st_size}|{st.st_mtime_ns}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        cache[key] = h.hexdigest()
    return cache[key]


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


META_TABLES = ("performances.csv", "participants.csv", "repertoire.csv")
TAKE_TABLES = ("takes.csv", "pieces.csv")      # versions with take folders (0.3.0 on)
VIDEO_TABLES = ("videos.csv",)                  # clip clock offsets (0.3.16 on)
TASKS = ("technique1", "technique2", "technique_extra", "graded", "free")


def card(version: str, summary: dict, perf: list[dict], license_text: str | None, n_bytes: int) -> str:
    terms = license_text.strip() if license_text else "The license is not yet attached to this version."
    rows = "\n".join(
        f"| {t} | {len({r['participant_id'] for r in perf if r['task'] == t})} "
        f"| {sum(r['task'] == t for r in perf)} |" for t in TASKS if any(r["task"] == t for r in perf))
    stage = ("This is a pre-1.0 release; 1.0.0 will be the complete one." if version.startswith("0.")
             else "This is the complete release.")
    return f"""---
pretty_name: SKY-Piano
license: cc-by-nc-nd-4.0
tags:
- music
- piano
- motion-capture
- midi
extra_gated_prompt: >-
  SKY-Piano holds recordings of real performers made under informed consent.
  Access is granted under its license: CC BY-NC-ND 4.0 with the Additional
  Permission for Research Use (see the License section and LICENSE.txt).
  Access requests are reviewed every Monday.
extra_gated_fields:
  Name: text
  Affiliation: text
  Intended use: text
  I agree to use the dataset under its license terms: checkbox
---

# SKY-Piano (version {version})

A multimodal piano performance dataset: audio, MIDI, hand and body motion
capture and per-note fingering, synchronized per performance. {stage} Each version is a tag of this repository (`v0.1.0`,
`v0.1.1`, ...).

## Access

Access is gated: request it on this page and agree to the license terms.
Requests are reviewed every Monday.

With access granted, one performance can be downloaded alone, for example the one with
every kind of file (about 150 MB), with its score and the tables:

```
hf download SKY-Piano/SKY-Piano --repo-type dataset --local-dir SKY-Piano \\
  --include "data/P07/graded/mozart_k545_1/r1/*" "scores/mozart_k545_1*" "metadata/*"
```

## Contents of {version}

| Task | Participants | Performances |
|---|---:|---:|
{rows}

{summary['files']} files, {n_bytes / 1e9:.1f} GB. Every CSV file under `data/` is
gzip-compressed (`.csv.gz`); pandas reads it as is (`pd.read_csv("hand.csv.gz")`),
and so does Python's `gzip` module or `gunzip` on the command line.

Tasks: `technique1` the numbered exercises of Fink's *Mastering Piano
Technique*; `technique2` the drills (scale, arpeggio, octave repeat, octave
scale, broken octave arpeggio; moderate and fast) and their applied pieces;
`technique_extra` a scale and arpeggio programme recorded with the
professional cohort; `graded` the Set 1 graded pieces; `free` free repertoire.
The free pieces of four professionals (P03, P04, P06, P07; two each, added in 0.4.4)
come with audio, MIDI and the overhead video only: their motion data do not exist,
so they have no hand, body, kinematics or fingering files. The `modalities` column of
`performances.csv` tells which files a performance has. P05's free piece has hand motion.

## Layout

```
data/P<id>/<task>/<piece>/r<n>/audio.wav    audio
                               midi.mid     MIDI
                               hand.csv.gz  hand motion, 120 fps
                               body.csv.gz  body joints (Visual3D-style), 120 fps, unfilled
                               fingering.csv.gz  per-note hand and finger, from the raw motion
                               fingering_human.csv.gz  per-note hand and finger checked and labeled by a person (three performances)
                               contact.csv.gz    key held by each finger, 120 fps, computed from MIDI, fingering and motion
                               hand_suspect_mask.csv.gz  1 = observed but implausible (ghost or swapped marker)
                               hand_imputed.csv.gz       hand motion with gaps filled by the model
                               hand_imputed_mask.csv.gz  1 = value filled, 2 = placed from the other markers of the finger (P06)
                               fingering_imputed.csv.gz  fingering labeled from hand_imputed.csv
                               body_imputed.csv.gz       body joints after marker gap filling
                               body_imputed_mask.csv.gz  1 = present only because of gap filling, 2 = uses a marker
                                                         placed from the performer's marker layout, 3 = from
                                                         other performers' layout, 4 = arm marker taken from
                                                         the hand capture
                               body_suspect_mask.csv.gz  1 = body.csv value uses a marker judged an outlier
                               kinematics.csv.gz         body-segment centres, joint angles, fingertip speed, hand
                                                         span (from the filled motion; where there is body motion)
                               kinematics_mask.csv.gz    1 = value uses a filled joint or marker
                               score_alignment.csv.gz    score note of every played note (graded pieces with a score)
                               top.mp4      overhead video of keyboard and hands (no face in view, not masked; where available)
                               left.mp4, right.mp4, right_low.mp4  side views, faces masked (where available)
data/P<id>/takes/<date>_<take>/audio.wav   every recorded take, whole (see below)
                               midi.mid, hand.csv.gz, hand_suspect_mask.csv.gz, body.csv.gz
                               (and the body fill files)
scores/<piece>.mxl          reference score of a graded piece (MusicXML)
scores/<piece>_notes.csv    its notes: score_id, onset and duration in quarters, pitch, staff, voice
metadata/performances.csv   one row per performance: path, participant, task,
                            piece, round, recording session and source take,
                            window in the take, first onset and release
metadata/takes.csv          one row per take: path, participant, session, source
                            take, modalities, durations, MIDI notes, muted audio
metadata/pieces.csv         one row per piece window in a take: start and end
                            in the take, piece, task, status (confirmed, retake,
                            practice variant, not a piece, rejected), best = the
                            performance released in its piece folder
metadata/videos.csv         one row per video clip: path, view, video_offset_s (the
                            MIDI time shown by the clip's first frame), clock_rate
                            (MIDI seconds per clip second), method
metadata/participants.csv   participant id (1-19), group, sessions
metadata/repertoire.csv     piece id, task, title
metadata/summary.json       counts per session, and what was left out and why
```

Timing: audio, MIDI and motion share one clock (motion frame k at k / 120 s).
A video clip runs on its camera's clock:

    MIDI time = clip time * clock_rate + video_offset_s

with both numbers in `metadata/videos.csv`. The cameras of the 2024 sessions run
0.1% off the audio clock (`clock_rate` 0.999001), 1 ms per second, or half a
second at the end of the longest clip; `clock_rate` is 1 for the 2022 session.
The offset is measured from the camera's audio track against the performance's
audio. Versions before 0.4.1 had no `clock_rate`, and their offsets for the
2022 and 2024 amateur sessions, measured clip by clip, were empty for 93 clips
and more than 30 ms off for about one clip in ten. In 0.4.2 the video of three
amateur takes of 2024 (P08, `240523_T9_P2_t1`, `_P3_t1`, `_P4_t1`), which started
0.5, 5.4 and 1.4 s into the take, was cut again from the start (`_P3_t1` right.mp4
starts 0.33 s in, where the camera did); clips downloaded before
0.4.2 go with the table of 0.4.1.

The side views of the 2024 sessions were masked again in 0.4.2: besides the
mosaic that follows the face, the parts of the picture where a face can enter are
black in every frame, and in left.mp4 and right.mp4 of 240828 a larger part is
black while the head leans over the keys. An arm, or a hand at the end of the
keyboard, can be hidden there. Please use them in place of the side views of
earlier versions, and delete those.

In 0.4.5 the mosaic of the side views was closed over time. Until 0.4.4 it could shrink
for a few frames at a time and leave an ear, the neck, hair or, rarely, part of the lower face
uncovered. Every frame of the side views of 220819, of right.mp4 and right_low.mp4 of 240828 and
of right.mp4 of 240523 was checked, and 1,104 clips were made again (their frames and time stamps are
unchanged). An arm or a few keys next to the head can be mosaicked for a moment. Please
replace the side views (left.mp4, right.mp4, right_low.mp4) of earlier versions, and delete those.

In 0.4.3 the motion of 17 takes, and of the 102 performances cut from them, was put back on the clock
of the audio and MIDI. Until 0.4.2 the motion of 14 takes of 221112 (`T1_P1_t1`
and `_t6` of C1_N11; `T1_P1_t2`, `_t3`, `_t4`, `_t6` of C1_N4; `T1_P1_t7`,
`T1_P2_t1`, `_t2` of C1_N5; `T1_P1_t1`, `_t3`, `_t5`, `_t6` of C1_N7;
`T1_P1_t6` of C1_N9) was 0.1 to 0.3 s off, that of `240828_T0_P2_t1` (P04)
0.9 s early and that of `240523_T9_P3_t1` (P08) 9.4 s late; the audio and MIDI
of `240523_T9_P10_t1` (P08) were cut 16.7 s late and now start with the motion.
All files computed from the motion of these takes (masks, filled motion,
kinematics, fingering) were made again; please replace them. In them,
the first 3.5 s of the motion of
`240523_T9_P3_t1`, which belong to playing that is not in the audio, are empty.
In 0.4.5 fourteen more takes of 221112 followed: `T1_P1_t1` and `_t4` of C1_N5 (0.41 and
0.43 s late until then) and twelve that were 0.05 to 0.08 s late (`T1_P2_t1`, `_t2` of C1_N11;
`T1_P2_t2` of C1_N3; `T1_P1_t5`, `T1_P2_t1`, `_t2` of C1_N4; `T1_P1_t2`, `_t5`, `_t6` of C1_N5;
`T1_P1_t5`, `T1_P2_t1`, `_t2` of C1_N9). Most takes of C1_N2 and C1_N3 have too little hand
motion to be checked this way.

0.4.5 also cut 28 technique performances of 240828 again. Some began just after their first
chord or ended on the first chord of the next exercise. In five takes (the second of P03 and P05, the
one of P06, both of P07) the `loudness_variation` and `articulation_variation` exercises were divided in
the wrong place: until 0.4.4 `articulation_variation` there held the end of the loudness exercise, and
in P06 and P07 `loudness_variation` lacked that end. Both now hold their own exercise.
Please replace all files of these performances (their windows in `pieces.csv` changed).

**In 0.4.6 `hand_imputed.csv` was made again for every recording.** Until 0.4.5 the model also
wrote markers that were never observed in a recording, and some of its fills had joint angles or bone
lengths no hand has: the last finger joints of P06 were bent by up to about 100 degrees, and the fingertips
of P10 and P11 were invented. The fills now come from a newer model and pass an anatomical check (see
below); more values are empty. `hand_imputed_mask.csv`, `kinematics.csv`, `kinematics_mask.csv` and
`fingering_imputed.csv` follow. Please replace these files, and check results that used filled values
(mask 1 or 2) of earlier versions. `hand.csv` and `fingering.csv` never used the fills.

In 0.4.6 the MIDI was corrected. A key press of about a millisecond had been stored so that it was read
as held until the next time its key was struck, up to 149 s. Performances cut from such a take could
begin with a note that was not played there (77 notes at time 0, nearly all of 221112), or hold notes that are far too
long (a few technique performances, and the free pieces of P03, P04 and P06). These notes now
have their own length, notes under a millisecond that were missing are back, and the fingering of
the performances was made again. The same notes had kept parts of the audio of 33 takes from being muted (368 s in all):
please replace `audio.wav` and `midi.mid` of the takes and delete the older ones.
0.4.6 also cuts two performances again
(P01 `octave_repeat_fast_x5` r1, which lacked its first two strokes, and P10 `octave_scale_fast` r1, which
ended in the next exercise), and adds `hand_suspect_mask.csv` to the takes.

0.4.7 names five of the ten free takes of the 2024 amateur session (P08, `240523_T9_P6_t1` to
`_P10_t1`) in `performances.csv`, `pieces.csv` and `repertoire.csv`. Their session log holds no names: the pieces
were identified by aligning the notes with named performances and score excerpts. Each take is part of
a movement. The other five hold short practice fragments and stay unnamed, except for two fragments of
`240523_T9_P2_t1` in `pieces.csv`. No data file changed.

0.4.8 replaces `audio.wav` and `midi.mid` of one take, `220819_T1_P1_t2` of P01. Its MIDI held one false
note below the keyboard's range, and 19 s of the audio under it had not been muted. Please replace both
files and delete the older ones. No other data file changed.

0.4.9 makes the automatic fingering again and adds `contact.csv`. Notes that the fingertip positions leave
open are no longer decided by fingertip height at the onset (tier B of the paper), which agreed with only
54% of the human labels (62% in `fingering_imputed.csv`); the learned model fills them (tier C). 6.0% of the notes in `fingering.csv` and 4.7% in
`fingering_imputed.csv` have another finger. Tier A notes and all other data files are unchanged. Agreement
with `fingering_human.csv`, over all 2,269 notes of the three performances:

| | 0.4.8 | 0.4.9 | 0.4.9 tier A | 0.4.9 tier C |
|---|---|---|---|---|
| `fingering.csv` | 79.4% | 82.1% | 88.0% | 65.6% |
| `fingering_imputed.csv` | 82.6% | 83.5% | 87.9% | 67.4% |

The paper reports 94.5% strict precision over 94.0% of these notes. That figure belongs to the automatic
fingering at the time of the paper, not to these files; use the table for this release.

The paper names fifteen graded pieces; the recordings hold fourteen. Nobody played Wyman's Silvery Waves or
Mozart's Variations K. 265, and one recorded piece is not in the paper's list: Badarzewska's
The Maiden's Prayer.

From 0.3.16 the MIDI of the 2024 sessions carries the played timing: earlier versions held it as
exported from the recording software, note-ons quantized to a 125 ms grid
and note-offs moved with them.

`<id>` is the participant (1-19); `r<n>` numbers a participant's performances
of a piece in play order. The piece folders hold one representative
performance per participant, piece and round; the take folders hold every
recorded take whole, on the same clock as the piece cuts, and `pieces.csv`
locates every piece window in them, with `best` marking the representative one.
In the takes' audio, every stretch where the MIDI shows no key or sustain pedal
sounding (from 0.1 s before a note to 0.5 s after it stops sounding) is muted,
so talk between pieces is removed; a take recorded without MIDI keeps its audio
as recorded (`audio_muted` in `takes.csv`). Two amateur participants were
recorded without audio and MIDI; their takes carry motion only. Frame 0 of the motion files is time 0 of the audio and MIDI. Motion samples
the capture system lost are left empty in this version. `fingering.csv` has one
row per note of `midi.mid` (onset, offset in seconds from the file's start,
pitch, velocity, hand L/R, finger 1-5, tier A from the fingertip positions
/ C learned fill, ambiguity flag, candidates, confidence). For two participants
of the 2022 amateur session (P10, P11) the fingertip markers are missing in most
recordings; their fingering is almost entirely Tier C (model-filled, ambiguity
= no_candidate) and should be treated as a symbolic prior rather than a
measurement. `fingering_human.csv` holds the fingering of the paper's audit:
starting from the automatic fingering, a person checked and labeled every note
while watching the video and the motion. Since the labels started from automatic ones,
automatic fingering may agree with them more than with labels made from scratch. It covers three graded performances
(P04 `clementi_op36_no1`, P06 `schubert_impromptu_op90_no4`, P07
`mozart_k545_1`, each `r1`): the same notes in the same order as
`fingering.csv`, with hand L/R and finger 1-5. `contact.csv` has one row per frame of
`hand.csv`: for each finger (`L1`-`L5`, `R1`-`R5`, 1 = thumb) the MIDI pitch of the key it holds, 0 = none,
empty = not known; then the number of keys down and of those without a finger. It is computed, not sensed: the key
state comes from the MIDI, the finger from tier A of `fingering.csv`, and the measured fingertip must be over the key.
A finger is given for 72% of the time keys are held (3% for P10, 8% for P11); on the three
performances with human labels, 87-93% of the held keys it gives agree with them. `hand_suspect_mask.csv`
has the columns of `hand.csv`; 1 marks an observed value that is implausible --
more than 150 mm from the median of the same hand's markers in that frame, or a
one-frame excursion of more than 50 mm out and back -- typically a ghost
reflection or a swapped marker label. Those values are kept in `hand.csv` as
recorded; drop them where 1.

`hand_imputed.csv` (every performance with hand motion) is `hand.csv` with
its gaps filled by a learned imputation model trained on all four sessions;
observed values are unchanged and `hand_imputed_mask.csv` marks every filled
value. Not every gap is filled. A marker never observed in a recording stays
empty: most fingertips of P10 and P11, the thumb base marker of the 2022
sessions and the 2024 amateur session (it was never placed there), and single
markers elsewhere. The one exception is P06, who had no marker on the last
finger joint (`ID`, `MD`, `RD`, `LD`, `TD`): those are placed from the other
markers of the same finger (mask value 2; mean error 1.4-4.1 mm by finger on the
other professionals, who had the marker). A fill is also left empty when the
frame has fewer than 5 observed hand markers, when it moves faster than that
marker ever does in the recording, when it makes a joint angle or bone length
outside the performer's measured range, or when no neighbouring marker joins it
to an observed one. Implausible observations (`hand_suspect_mask.csv`) are
removed first; the arm and keyboard reference markers are not filled. About 5%
of the hand marker values stay empty (26-27% for P10 and P11).

How far to trust a fill: on 54 recordings of the 2022 sessions and the 2024
amateur session held out from training, with observed values hidden, 61% of the
hidden values were filled, with a mean error of 0.6 / 1.1 / 1.8 / 2.4 / 2.6 / 3.4 mm
for gaps of 1-9 / 10-29 / 30-89 / 90-179 / 180-359 / 360+ frames (2.6 mm
overall, 0.7 to 5.7 mm by recording, 0.6% of values off by more than 20 mm). A fill can look natural and
still be in the wrong place. For joint angles, finger spread or fingertip paths,
use the observed values (mask 0) or check that the result holds without the
filled ones.

`body.csv` holds body joints in the Visual3D segment convention (mm, columns
`<joint>_x|y|z`): head_top, head_base (between the two lateral head markers),
head_front (forehead marker, anterior reference), neck (between the
acromions), pelvis (centre of the four iliac spine markers), and per side
(`r_`, `l_`) shoulder, elbow, wrist, hand, hip, knee, ankle and foot; the hip
is the hip joint centre from the four pelvis markers by the Harrington et al.
(2007) regression (functional centres were not stable in this seated task),
the other joints are the markers or marker midpoints on the segment. A joint
is computed only from a full set of its markers, so it is empty in frames
where one of them was lost; hand joints exist only where the body suit carried
a hand marker (2022 sessions). `body_suspect_mask.csv` marks joint values that
use a marker sample judged an outlier (a frozen or jumping marker, or one that
breaks the performer's rigid marker distances). `body_imputed.csv` holds the
same joints after those samples are removed and marker gaps are filled with
training-free methods (spline, rigid-body fill from the markers of the same
segment, with the hand capture's wrist, elbow and shoulder markers helping the
arm), up to 5 s for the lower body and 1 s for the upper body (mask value 1;
on held-out gaps 1.4 / 3.7 / 9.6 mm on average for 0.5 / 1 / 2 s). What is
still missing after that -- longer gaps, gaps at the start or end, a marker
lost for a whole piece -- is placed from the performer's own marker layout
(the shape of each body segment's markers learned over that performer's
pieces, fitted to the segment's observed markers in each frame; mask value 2;
on held-out pieces 5.4 mm on average for a marker missing for the whole piece,
4.8 mm for the first and last 3 s, 3.8 mm for 10 s gaps; knee and shoulder are
the least precise, about 9-14 mm). A marker a performer never had is placed
from the layout of the other performers (mask value 3) only where that held
up on held-out pieces to 10 mm or less: the back pelvis markers, toe markers,
the right heel, and the body hand marker, which is placed from the hand
capture's wrist and knuckle markers and so gives the 2024 sessions hand joints
(7.6-8.9 mm). Where a body shoulder, elbow or wrist marker is missing but the
hand capture saw its own marker on the same landmark, the body marker is taken
from it with a per-performer offset (mask value 4), only for performers and
markers where that offset reproduced the body marker within 10 mm on held-out
pieces (shoulder and elbow 1-3 mm, wrist 5-8 mm); this also gives arms in
frames before or after the body capture ran. Every fill tier was accepted only
at 10 mm or less held-out joint error. What stays empty, and why: the left
ankle and foot of 2022 amateur performers whose left shank and foot markers
were never captured (estimates from the mirrored right leg, from other
performers' layouts, or from a model trained across performers were 17-135 mm
off on performers where the truth is known, and some players use the soft
pedal, so no resting-foot assumption holds); trunk, head, pelvis and legs in
frames before or after the body capture ran (holding the nearest pose drifts
past 10 mm within 1-3 s). These gaps are tied to particular performers and
piece edges, not random. Whole takes carry the same four body files.

`kinematics.csv` (from 0.4.0) is computed from `body_imputed.csv` and
`hand_imputed.csv`, row for row: the centre of each body segment
(`<segment>_c_x|y|z`, mm, the midpoint of its two end joints), trunk lean, neck
flexion, and per side shoulder elevation, elbow, hip and knee flexion (degrees),
the largest vertical fingertip speed (`fingertip_vel_mm_s`, central difference
over 67 ms, not smoothed) and the thumb-to-little-finger distance
(`hand_span_mm`). The angles are included angles between the lines joining the
joints (0 = straight, or in line with the trunk), not Euler angles of a segment
coordinate system. Hand values marked in `hand_suspect_mask.csv` are left out.
A value is empty where a joint it needs is empty;
`kinematics_mask.csv` marks values that rest on filled motion.
It is also empty where a hand marker it needs is empty: for P10 and P11 the hand span is
nearly always missing and the fingertip speed mostly so, and where only some
fingertips were recorded the speed is the largest among those.

`score_alignment.csv` (from 0.4.0) has the rows of `fingering.csv` with `status`
(`match`; `unmatched`: no score note found; `dropped`: the match stepped back in
the score, as in repeats, and was removed), `score_id` and
`score_onset_quarter`; `score_id` refers to `scores/<piece>_notes.csv`. The
scores hold the passage the performers were given. Three (`beethoven_moonlight_1`,
`bach_prelude_c_wtc1`, `badarzewska_maidens_prayer`) were read from the vector
drawing of the printed page; the other eleven come from optical recognition and
were corrected in 0.4.1 against the same drawing, measure by measure (89 measures;
their `score_id` values differ from 0.4.0). Dynamics, pedal, slurs and ornament
signs are not a reliable part of these files. 85-99% of the played notes have a score
note, depending on the performance (97% over all); trills and other ornaments have none. A note
printed for two voices at once is two score notes, of which one stays unmatched.

## License

The SKY-Piano dataset is released under CC BY-NC-ND 4.0
(https://creativecommons.org/licenses/by-nc-nd/4.0/) with the following
Additional Permission for Research Use (also in LICENSE.txt):

```
{terms}
```

## Citation

```bibtex
{BIBTEX}
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--repo", required=True, help="OWNER/NAME of the dataset repository")
    ap.add_argument("--gated", choices=["manual", "auto"], default="manual")
    ap.add_argument("--public", action="store_true", help="make the repository public (needs the license text)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    vdir = REL / f"v{args.version}"
    manifest = list(csv.DictReader(open(vdir / "manifest.csv", encoding="utf-8")))
    tables = {name: (vdir / name).read_bytes() for name in META_TABLES + TAKE_TABLES + VIDEO_TABLES
              if (vdir / name).exists()}
    summary = json.loads((vdir / "summary.json").read_text(encoding="utf-8"))
    perf = list(csv.DictReader(tables["performances.csv"].decode("utf-8").splitlines()))

    # checks
    missing = [m["source_path"] for m in manifest if not Path(m["source_path"]).exists()]
    bad_scope = [r["path"] for r in perf if (r["session"], r["session_subject"]) in EXCLUDED_FROM_RELEASE
                 or not r["participant_id"]]
    takes = list(csv.DictReader(tables["takes.csv"].decode("utf-8").splitlines())) if "takes.csv" in tables else []
    bad_scope += [r["path"] for r in takes if (r["session"], r["session_subject"]) in EXCLUDED_FROM_RELEASE
                  or not r["participant_id"]]
    released = {m["release_path"].rsplit("/", 1)[0] for m in manifest if not m["release_path"].startswith("scores/")}
    unlisted = sorted(released - {r["path"] for r in perf} - {r["path"] for r in takes})
    if bad_scope or missing or unlisted:
        sys.exit(f"out of scope: {bad_scope[:5]}; missing sources: {missing[:5]}; not in performances: {unlisted[:5]}")
    non_ascii = [n for n, b in tables.items() if not b.isascii()]
    if non_ascii:
        sys.exit(f"metadata is not plain ASCII: {non_ascii}")
    license_text = LICENSE.read_text(encoding="utf-8") if LICENSE.exists() else None
    if args.public and license_text is None:
        sys.exit(f"no license text at {LICENSE}; the repository stays private")

    files = gz_ensure(manifest)                          # release path -> file to publish
    n_bytes = sum(f.stat().st_size for f in files.values())
    local: dict[str, tuple[Path | bytes, str]] = {}     # published path -> (source, sha256 or git sha1)
    cache = json.loads(SHA_CACHE.read_text(encoding="utf-8")) if SHA_CACHE.exists() else {}
    for i, m in enumerate(manifest, 1):
        src = files[m["release_path"]]
        local[published_path(m["release_path"])] = (src, sha256(src, cache))
        if i % 500 == 0:
            print(f"  hashed {i}/{len(manifest)}")
            SHA_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    SHA_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    texts = {**{f"metadata/{n}": b for n, b in tables.items()},
             "metadata/summary.json": json.dumps(summary, indent=2).encode(),
             "README.md": card(args.version, summary, perf, license_text, n_bytes).encode()}
    if license_text is not None:
        texts["LICENSE.txt"] = LICENSE.read_bytes()
    for p, data in texts.items():
        local[p] = (data, git_blob_sha1(data))

    load_env()
    api = HfApi()
    if args.dry_run:
        print(f"dry run: {len(local)} files ({len(manifest)} data, {len(texts)} metadata) -> {args.repo}")
        return
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.update_repo_settings(args.repo, repo_type="dataset", gated=args.gated)

    remote = {f.path: f for f in api.list_repo_tree(args.repo, repo_type="dataset", recursive=True)
              if hasattr(f, "size")}

    def same(path: str, src: Path | bytes, digest: str) -> bool:
        f = remote.get(path)
        if f is None:
            return False
        lfs = getattr(f, "lfs", None)
        if lfs is not None:
            return lfs.sha256 == digest
        if f.blob_id == digest:                      # metadata texts carry their git blob id
            return True
        # a small file kept in git (not LFS): compare its git blob id when the sizes agree
        return isinstance(src, Path) and f.size == src.stat().st_size and f.blob_id == git_blob_sha1(src.read_bytes())

    adds = [CommitOperationAdd(p, src if isinstance(src, bytes) else str(src))
            for p, (src, digest) in local.items() if not same(p, src, digest)]
    deletes = [CommitOperationDelete(p) for p in remote if p not in local and p not in KEEP_REMOTE]
    print(f"{args.repo}: {len(adds)} to upload, {len(deletes)} to delete, {len(local) - len(adds)} unchanged")
    ops = deletes + adds
    for k in range(0, len(ops), BATCH):
        part = ops[k:k + BATCH]
        api.create_commit(args.repo, part, repo_type="dataset",
                          commit_message=f"v{args.version}: files {k + 1}-{k + len(part)} of {len(ops)}")
        print(f"  committed {k + len(part)}/{len(ops)}")
    api.create_tag(args.repo, tag=f"v{args.version}", repo_type="dataset", exist_ok=True)
    if args.public:
        api.update_repo_settings(args.repo, repo_type="dataset", private=False)
    print(f"tagged v{args.version}; {'public' if args.public else 'private'}, gated ({args.gated})")


if __name__ == "__main__":
    main()
