<div align="center">

# SKY-Piano

**A multimodal piano performance dataset**

Joonhyung Bae, Dawon Park, Taegyun Kwon, Yoon-Seok Choi, Hyeon Hur, Satoshi Obata,
Shigeru Kai, Yohei Wada, Yu Takahashi, Akira Maezawa, Jaebum Park, Jonghwa Park, Juhan Nam<br>
KAIST · Seoul National University · Yamaha Corporation

[![ISMIR 2026](https://img.shields.io/badge/ISMIR_2026-Poster_P13--8-111111)](https://ismir2026program.ismir.net/poster_298.html)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging_Face-555555)](https://huggingface.co/datasets/SKY-Piano/SKY-Piano)
[![Code license: MIT](https://img.shields.io/badge/Code-MIT-555555)](LICENSE)
[![Data license: CC BY-NC-ND 4.0](https://img.shields.io/badge/Data-CC_BY--NC--ND_4.0-555555)](https://creativecommons.org/licenses/by-nc-nd/4.0/)

[Project page](https://joonhyungbae.github.io/skypiano/) ·
[Explorer](https://joonhyungbae.github.io/skypiano/explorer/) ·
[Paper](https://joonhyungbae.github.io/skypiano/paper.pdf) ·
[Video](https://youtu.be/SCbQMOKsNRk) ·
[Poster](https://joonhyungbae.github.io/skypiano/poster.png) ·
[Dataset](https://huggingface.co/datasets/SKY-Piano/SKY-Piano) ·
[ISMIR page](https://ismir2026program.ismir.net/poster_298.html)

</div>

SKY-Piano holds 11 hours of piano performance from 19 pianists (7 professional,
12 amateur): directly measured hand and body motion capture, synchronized with
audio, MIDI, multi-view video, MusicXML scores, Visual3D kinematics and
per-note pseudo fingering, on a shared core repertoire that crosses technique,
difficulty and expertise.

<p align="center">
  <img src="web/projectPage/public/teaser.png" width="920" alt="One released trial in the explorer: score, hand and body motion, top-view video, audio, MIDI and kinematics on one timeline">
</p>

<table>
<tr>
<td width="33%" valign="top"><b>Measured, not estimated</b><br>Hand (23 markers per side) and body motion from optical mocap at 120 Hz, frame-synchronized with audio, Disklavier MIDI and up to four camera views.</td>
<td width="33%" valign="top"><b>Controlled repertoire</b><br>Fink technique exercises, scale and arpeggio drills and graded pieces played by every performer of a group, plus free repertoire.</td>
<td width="33%" valign="top"><b>Fingering from mocap</b><br>Geometric scoring and a BiLSTM fill label every note, with the ambiguity of each label kept.</td>
</tr>
</table>

| | |
|---|---|
| Performance | 11 h synchronized |
| Pianists | 19 (7 professional, 12 amateur) |
| Pieces | 35 (technique, graded, free) |
| Motion | hand and body, 120 Hz, flagged and imputed |
| Video | up to 4 views (top, left, right, low right); faces masked in the side views |
| Annotations | MusicXML score alignment, per-note fingering, Visual3D kinematics |

This repository holds the code that built the dataset: the preprocessing
pipeline, the fingering pipeline, the fingering annotation tool, the explorer
and the project page. The pipeline is the as-built code that ran on our
recordings. Paths, marker conventions and per-session branches (the 2022 and
2024 sessions were recorded under different protocols) are specific to this
corpus, and the raw recordings it starts from are not public. We share it for
transparency and reproducibility, not as a general framework; the few helpers
that are reusable are listed under [Reusable helpers](#reusable-helpers).

## Contents

| Path                 | What it is |
|----------------------|------------|
| `pipeline/`          | Preprocessing pipeline, stages `01`–`12` in execution order |
| `pipeline/_common/`  | Helpers shared by several stages |
| `web/annotate/`      | Fingering annotation tool used for the paper's audit (React, Vite) |
| `web/explorer/`      | In-browser explorer: the curated samples online, and the whole release locally (React, Vite) |
| `web/projectPage/`   | Project page; publishes itself with the explorer nested at `/explorer/` |
| `setup.sh`, `requirements.txt` | Python environment |

## Setup

```bash
bash setup.sh                     # conda env "piano-corpus" (Python 3.10) + requirements.txt
pip install -r requirements.txt   # or into an environment of your own
```

SAITS imputation (Stage 06) and Tier C training (Stage 08) need PyTorch
with a GPU. Two external tools are installed separately:

- **Audiveris** (Stage 11, OMR): install from
  <https://audiveris.github.io/audiveris/> and put the `Audiveris` executable
  on `PATH`.
- **EgoBlur** (Stage 10, face anonymization): download `ego_blur_face.jit`
  from <https://www.projectaria.com/tools/egoblur/> into
  `pipeline/10_face_blur/models/`. The blur steps stop with an error if it is
  missing.

The web apps are static Vite sites with no backend: `npm install` then
`npm run dev` in `web/annotate`, `web/explorer` or `web/projectPage`. `npm run deploy` in
`web/projectPage` builds the page with the explorer and publishes it to the
`gh-pages` branch.

### Browsing the whole dataset

The public explorer under the project page shows a few curated samples. A
separate, standalone build of the same player opens every performance and every
whole take of a release on your computer; it has no project-page or sample
navigation. Download the dataset from Hugging Face (`metadata/` and `data/`),
build it once, and start the local server from the repository root:

```bash
cd web/explorer && npm install && npm run build:dataset && cd ../..
python web/explorer/serve_dataset.py --data path/to/SKY-Piano      # .csv.gz files are read as is
# or a release built by Stage 12, before upload:
python web/explorer/serve_dataset.py --manifest Data/Release/v0.3.12/manifest.csv
```

Open the printed address (`http://127.0.0.1:8770/`). It opens on the list of
all performances (or whole takes) with filters for task, participant, group and
modality; filters stay in the URL. A row opens the synchronised player: top /
side videos, hand and body motion in 3D (raw or gap-filled), fingering, audio
and MIDI, with the other rounds of the same piece one click away. The server
reads the files in place and writes nothing next to them; motion is sent at
30 Hz (every 4th frame), and the body is drawn as the 13 segments of
`pipeline/09_visual3d`, computed on request and cached in the system temp folder.

## Data layout

All scripts run from the repository root and read and write `Data/`, which is
not tracked:

```
Data/
  Raw/<session>/...               original recordings (not public)
  Metadata/<session>/...          session logs, labels and review verdicts
  Pipeline/NN_<stage>/...         each stage's output
  Release/vX.Y.Z/...              release manifests (Stage 12)
```

Sessions are named by recording date. The release covers `220819` and
`221112` (2022 protocol) and `240523` and `240828` (2024 protocol).

## Pipeline

Stages 01–05 align every modality; stages 06–11 are post-processing that reads
the aligned per-piece output and never changes the alignment; stage 12 decides
what a release version ships. Each stage keeps its entry scripts in `steps/`
(per modality where a stage has subfolders), its own modules in `src/`, and
single-use tools in `tools/`. Stages 01–05 and 11 run with
`python pipeline/NN_<stage>/run_pipeline.py --dataset <session>`, stages 06–10
with `pipeline/NN_<stage>/run_stage.sh`; Stage 12 is run by hand.

| Stage | Name | What it does | Sessions |
|------:|------|--------------|----------|
| 01 | `ingest` | Pair each trial's raw audio, MIDI, motion and video; canonical per-trial layout | all |
| 02 | `spatial` | Hand markers into one metric keyboard frame; body registered onto the hand frame | all |
| 03 | `sync` | MIDI and video aligned to motion (signal cross-correlation for 2022, SMPTE timecode for 2024) | all |
| 04 | `piece_split` | Piece windows and names; every modality cut per piece | all |
| 05 | `alignment_qa` | Record of the by-eye sync and piece confirmations; the gate before post-processing | all |
| 06 | `hand_imputation` | Learned gap filling of hand markers: one model on all four sessions, then an anatomical check (`s13`) | `220819` `221112` `240523` `240828` |
| 07 | `body_imputation` | Outlier removal, training-free gap filling of body markers, released body joints | `220819` `221112` `240523` `240828` |
| 08 | `fingering` | Per-note fingering in three tiers (see [Fingering](#fingering)) | released |
| 09 | `visual3d` | Body segments, joints and kinematics in the Visual3D convention | released (joints, kinematics) |
| 10 | `face_blur` | Face masking of the released side views | released (side views) |
| 11 | `score_alignment` | Audiveris OMR and note-level score-to-MIDI alignment | `240828` |
| 12 | `release` | Release manifest; Hugging Face and Zenodo upload | released |

### Alignment (01–05)

**Two protocols.** In 2024 every stream carries a shared SMPTE timecode, so
trials are cut and MIDI is aligned by timecode. In 2022 there is no shared
timecode: trials are paired and motion is aligned to MIDI by signal
cross-correlation, and the final offset is refined per trial from the
fingertips' key-press activity against the MIDI onsets. `01_ingest/steps/`
has one step per session strategy.

**Checked against the keys.** Whatever set a take's offset, it is checked by three
measures: the distance of the nearest fingertip to the struck key at
each onset, the vertical movement of the pressing finger around the onset
compared with the performer's or session's other takes, and the speed of all fingertips
against the onsets (`03_sync/midi_motion/steps/s06_press_speed_check.py`, zeroed on the timecoded
takes of `240828`), which also settles takes where the first is flat. Takes found off are moved by
`shift_adjust_sec` in `Data/Metadata/<ds>/_alignment_review.json` (Stage 04 s06
re-cuts the pieces, `build_trials.py` the take), and a 2024 take whose timecode
column is wrong gets its session window from `Data/Metadata/<ds>/take_times.json`.

**Free pieces without motion.** Eight free takes of `240828` have no motion file, and Stage 01 cuts
takes by the motion. `04_piece_split/steps/s16_free_no_motion.py` cuts their audio and MIDI from the session
recording between silences; Stage 05 records them with `--add` as `session_silence`, which is not a
reviewer's verdict.

**Cuts no check settles.** `Data/Metadata/<ds>/_notes_checked.json` lists pieces that Stage 05 cannot
confirm by itself and that were compared note by note with the other performers', each with the reason;
the release gives `notes_checked` as their `confirmed_by`. No reviewer judged them.

**2024 MIDI timing.** The 2024 sessions were recorded in Logic Pro with the
MIDI regions set to quantize 1/16, and the exported session MIDI
(`Data/Raw/<ds>/.../MIDI/*.mid`) carries the quantized timing: every note-on
on a 125 ms grid, every note-off moved with it. Logic keeps the played
position of each note in the project file, so
`_common/logic_dequantize.py` reads it back from `LogicX/*.logicx/.../ProjectData`
and writes the session MIDI with the played timing
(`Data/Pipeline/01_ingest/SessionMIDI/`, 960 ticks per quarter), which every
2024 reader of a session MIDI uses. All notes of all eight 2024 session files
are matched; with the played timing no key is re-pressed before its release,
and onset F1 at 50 ms against an audio transcription (Kong et al. 2021) rises
from 0.72 to 0.98 (median over the 559 240828 pieces; 0.70 to 0.94 over the
240523 takes) while F1 at 100 ms stays put. `_common/dequantize_2024_midi.py` applied the same correction
in place to the files already cut from those sessions (time origin, resolution,
pedal and note count unchanged; originals in `Data/Pipeline/_backups/dequantize_2024/`),
and `_common/recut_2024_midi.py` then cut the pieces again from their corrected
trial MIDI by the Stage 04 rule, so a piece is its trial's window to the tick
(a note at the edge between back-to-back pieces now falls by its played time).

**221112** keeps one continuous recording per subject and one motion file per
take, and its subject folders, recordings and session logs are not numbered
consistently. `01_ingest/steps/s04_221112_slice.py` pairs them by content (a
log's piece starts fall on the note onsets of exactly one recording; a motion
folder's takes correlate at note level with one recording near the log's trial
start signals), places every take in its recording and cuts audio and MIDI
there, so trial time equals motion time. Pieces come from the log
(`04_piece_split/steps/s08_221112_log_pieces.py`).

**220819** pieces are cut from the session log's windows by
`04_piece_split/anchors_220819/`: a logged window is shifted to the
audio-located start when the two agree within 1 s, overlapping windows of
back-to-back pieces are split at the longest silence between note onsets, and
a logged piece with no notes in the recording is dropped. Each camera is put
on the trial audio clock through its own audio track, constrained by
wall-clock starts (Qualisys time stamps, GoPro creation times) because a
session holds several takes of the same pieces.

**Piece windows.** A piece's core runs from its first onset to when its last
note stops sounding (sustain pedal included), padded by a short lead-in
(0.3 s in the session-log cuts) and 1.0 s after, but never into another note;
a window set by the reviewer is used as the core. `04_piece_split/steps/s07_apply_discard_intervals.py` applies the
session notes' discard intervals that fall inside a window: the piece keeps
the part before, and the part after becomes a new piece unless another piece
already covers it.

**Review gate (05).** Whether an alignment is right is judged by eye on review
pages that are not part of this release;
`03_sync/midi_motion/steps/s04_review_inputs.py` prepares what they show.
`05_alignment_qa/run_pipeline.py` records the verdicts per session in
`Data/Pipeline/05_alignment_qa/<session>/_status.json`: per trial the sync
source, its signal level and the verdict; per piece its window, exact window
findings (overlap with a neighbour or a discard interval, a window ending
while the last note sounds), its name and the name's source, and the verdict.
A session passes when every trial with hand motion and every piece is
confirmed; only sessions that passed are released.

### Body gap filling (07)

`s00_outlier_detect.py` sets body marker values that cannot be right to
empty: a marker frozen at one position, a rigid pair whose distance departs
from the performer's baseline, a cluster marker off its segment, and short
jumps. `s09_v3d_release.py` then fills each marker gap that has an observed
frame on both sides, up to 5 s for the lower body (pelvis, legs, feet) and 1 s
for the upper body (head, trunk, arms) (`src/fill.py`, method `rule`) and turns
the markers into Visual3D-style body joints (`09_visual3d/steps/s06_joints.py`;
the hip is the Harrington et al. 2007 regression joint centre from the pelvis
markers, because functional centres (SCoRE / SARA, `07 s11_functional_joints.py`)
were not repeatable for hip and knee in this seated task: 16-20 deg of hip
motion and split-half differences of up to 100 mm).
Short gaps and the head use a cubic spline, and long trunk gaps do too. The
arm and the remaining body use a rigid-body fill from the other markers on
the same segment, with a PCA fallback for the arm; the wrist, elbow and
shoulder markers of the hand capture join the arm segments as low-weight
extra donors, since the two capture systems rarely lose the arm at the same
time. Filling the markers first and computing the joints afterwards was more
accurate than filling the joints directly (`s08_eval_joints.py`). Mean joint
error on held-out gaps of five 2024 performers is 0.1 / 1.4 / 3.7 / 9.6 mm
for 0.1 / 0.5 / 1 / 2 s gaps, against 0.5 / 3.9 / 8.0 / 15.1 mm for linear
interpolation of the markers. The length limits keep every joint near 10 mm
or less: pelvis, hip, knee, ankle and foot stay at 2 to 11 mm on 5 s gaps,
while head, shoulder, elbow and wrist reach 8 to 32 mm on 2 s gaps.

What the gap filling leaves (longer gaps, gaps at the start or end of a piece,
a marker lost for a whole piece) is placed from the performer's marker layout
(`src/template_fill.py`): per marker and rigid segment, the Procrustes mean
shape of the marker and its segment neighbours over up to 40 of the
performer's pieces, fitted by Kabsch to the neighbours observed in each frame
(the segment that fits best wins), and shifted onto the observed track at the
gap's ends so the fill joins it without a jump. On three held-out pieces per
performer (`s10_eval_template.py`) the joints are off by 5.4 mm on average for
a marker missing for the whole piece, 4.8 mm for the first and last 3 s, and
3.3 / 3.8 mm for 5 / 10 s gaps; knee and shoulder are the least precise (9 to
14 mm). A marker a performer never had observed takes a pooled template over
four pieces of every other performer (mask 3), but only where that kept every
joint at 10 mm or less with the marker hidden for a whole held-out piece
(`s10 --whole-only`): back pelvis 4.4-5.9, toes 6.5-8.8, right heel 9.3 mm,
and the body hand marker, whose template adds the hand capture's wrist and
knuckle markers (7.6-8.9 mm), so the 2024 sessions, whose suit had no hand
marker, get hand joints. Knee, hip and acromion layouts differ too much
between people (26-78 mm) and stay empty when never observed. A missing body
shoulder, elbow or wrist marker is taken from the hand capture's marker on the
same landmark plus a per-performer offset (mask 4), for performers and markers
whose offset reproduced the body marker within 10 mm on alternate pieces, which
also gives arms outside the body capture. Rejected after held-out tests: the
mirrored right-leg template for a never-captured left ankle / foot (17-22 mm),
a transformer trained across performers (an experiment, not released; 21-37 mm for
single markers, 45-135 mm for a whole lower leg on unseen performers), and
holding the nearest pose outside the body capture (past 10 mm within 1-3 s).

The release holds body joints, not markers. `body.csv` has the joints of the
recorded markers, unfilled: a joint is empty in a frame where any marker it is
built from is missing, so no joint is computed from a partial set.
`body_suspect_mask.csv` marks joint values that use a marker `s00` judged an
outlier, `body_imputed.csv` has the joints after cleaning and filling (same
rows and columns) and `body_imputed_mask.csv` marks the values that exist only
because of the filling (1 = gap filling, 2 = the value uses a marker placed
from the performer's layout, 3 = from the pooled layout, 4 = from the hand
capture). All four released sessions are filled, and so
are the whole takes: `s09 --takes` cleans a take's markers with the `s00` rules
and the performer's baselines, then fills it like a piece. A C/N code recorded in two sessions is
treated as two performers, so the outlier baselines never mix two marker
placements.

### Fingering

`pipeline/08_fingering` labels every MIDI note with a hand and finger from the
measured fingertips. The paper describes three tiers; from 0.4.9 the release uses A and C:

- **Tier A** (`src/fingering_mocap.py`): geometric scoring adapted from
  PianoVAM. Each key is a 3D rectangle in a keyboard frame anchored on the
  keyboard-end markers; each fingertip accumulates a duration-averaged score
  over frames below the press depth, and a note is labeled when exactly one
  finger is a strong candidate. Multi- and no-candidate notes are kept with an
  explicit flag.
- **Tier B** (same module, only with `s04 --z-tier`; in releases up to 0.4.8): z-onset refinement.
  It agreed with 54% of the human labels, so its notes now go to Tier C. Within ±25 ms of the onset, a
  multi-candidate note goes to the lowest fingertip if it leads the runner-up
  by at least 5 mm; a no-candidate note is rescued with a relaxed key region
  but a strict press depth.
- **Tier C** (`src/finger_imputer.py`): a BiLSTM fills the remaining notes
  from context, with the softmax restricted to the geometric candidates of a
  multi-candidate note.

| Step | Script | |
|------|--------|---|
| s01 | `steps/s01_pseudo_fingering.py` | Tiers A and B per piece → `Data/Pipeline/08_fingering/Fingering/` |
| s02 | `steps/s02_export_annotations.py` | Human verdicts from the annotation tool → release annotation file |
| s03 | `steps/s03_train_tier_c.py` | Train Tier C on SKY-Piano Tier A labels plus PIG (Nakamura et al. 2020, obtained separately) |
| s04 | `steps/s04_release_fingering.py` | `fingering.csv` per released performance, Tiers A → C |
| s05 | `steps/s05_human_fingering.py` | `fingering_human.csv`: the audit's human labels, matched to the release notes |
| s06 | `steps/s06_contact_labels.py` | `contact.csv`: the key each finger holds, frame by frame (run separately, after s04) |

`run_stage.sh --version X.Y.Z --hand raw|imputed` runs s01, s02, s04 and s05;
training runs only when asked (`STEPS="s03" ./run_stage.sh`). The released
Tier C weights were trained with `--data mix` (84.3% recovery of held-out
Tier A labels); `s03` refuses to overwrite existing weights without
`--overwrite`. The annotation tool in `web/annotate` shows a piece's piano
roll, top-view video and 3D hand markers and records a finger per note; the
paper's 2,269-note audit used this tool to review and correct automatic
suggestions against video and 3D hand motion.

**Fingering evaluation correction (dataset v0.4.9).** The revised paper
supersedes the earlier 94.5% precision at 94.0% coverage. In v0.4.9,
Tier A assigned 1,667 of 2,269 reviewed notes (73.5% coverage) and matched
the reviewed hand and finger on 1,467 (88.0% strict precision). The release
skips Tier B. Tier C matched 395 of the remaining 602 notes, bringing
overall agreement to 1,862/2,269 (82.1%) at full coverage.
Compare `fingering.csv` with `fingering_human.csv` by note index within
each performance.

Those labels are released as
`fingering_human.csv` (`note_idx`, `onset`, `offset`, `pitch`, `hand`,
`finger`; same notes and order as `fingering.csv`) for the three audited
performances: P04 `clementi_op36_no1`, P06 `schubert_impromptu_op90_no4` and
P07 `mozart_k545_1` (all `graded/.../r1`).

### Face anonymization (10)

`10_face_blur/steps/s04_strict_blur.py` masks faces with a mosaic: EgoBlur
face boxes and pose head boxes, merged over neighbouring frames, with the
player's hands cut out. A coverage check flags any frame where a face that
two detectors agree on is not inside the mask, and a flagged clip is not
released. `--arm-guard` drops face detections on the player's arm, and
`--head-shape` masks the SAM 2 segment of the head instead of its whole box.

Where a face is seldom in view (the 240828 left camera looks down on the
keyboard), `s05_face_scan.py` first runs the face detectors alone and groups
their hits into episodes (`src/face_labels.py`). A reviewer labels each
episode as the player's face, another person's face, an arm or hand, or
something else. The labels are kept in `Data/Metadata/{dataset}/_face_labels.json`
by frame range and box, so they still apply after a re-scan. With
`--face-labels`, a clip is released unmasked when the scan found nothing or
when none of its episodes is a face. A clip with a face episode is masked as
usual, and each face episode's box is masked as well. A clip with an
unlabelled episode is skipped.

The coverage check only knows the faces a detector found, so a face cut by the
frame edge can pass unseen. `s06_fixed_zones.py` therefore paints the zones where
a face can enter (per session and camera, `ZONES`) black in every frame of the
2024 side views, on top of the mosaic, and checks that every frame keeps its time
stamp. `--timed` adds larger zones for given time intervals (240828 left and right cameras,
while the head leans over the keys). Look at sampled frames of the result before a release.

`--head-shape` cuts the head out of each frame on its own, so the mosaic can shrink for a few frames and
leave an ear or the neck sharp, which sampled frames and the coverage check both miss. `s07_hold_mask.py`
runs last: it reads the mosaic back from the clip on its 24 px grid, and masks a cell that is masked within
30 frames before and after. `--scan-only` lists what is still open, as `[frame, cells, x, y, w, h]`; much of it
is arm, keys or background, so look at the largest patch of each clip. Needs the unmasked clip.

### Release (12)

`pipeline/12_release/build_manifest.py --version X.Y.Z` writes
`Data/Release/vX.Y.Z/manifest.csv` (released path → source file in `Data/`;
nothing is copied), `performances.csv`, `participants.csv`, `repertoire.csv`,
`takes.csv`, `pieces.csv`, `videos.csv` and `summary.json`. The piece-level layout is

```
data/P<id>/<task>/<piece>/r<n>/      one performance (free repertoire: its take folder, below)
  audio.wav  midi.mid  hand.csv  body.csv  fingering.csv  [top.mp4]  [fingering_human.csv]  [contact.csv]
  [hand_imputed.csv  hand_imputed_mask.csv  fingering_imputed.csv]
  [body_imputed.csv  body_imputed_mask.csv  body_suspect_mask.csv]
  [kinematics.csv  kinematics_mask.csv]  [score_alignment.csv]
scores/<piece>.mxl  scores/<piece>_notes.csv
```

with the participant id (1–19), the task read from the piece (`technique1`
Fink exercises, `technique2` drills, `technique_extra`, `graded`, `free`) and
the participant's n-th performance of the piece. The release holds one
confirmed performance per participant, task, piece and round: `240828` one
per programme pass, `221112` one confirmed take per subject and piece,
`220819` every planned repeated take, and `240523` (amateur free repertoire)
whole takes, released once as their take folders. `top.mp4` is the overhead
view, unmasked since it shows no face (`220819`, `240523`, `240828`; the
`221112` camera named Top faces the player and is not released;
`--optional-in top=<sessions>` limits it further). The imputed files
(`--imputed-model TAG`) are the gap-filled hand motion, its mask (1 = filled)
and the fingering computed from it.

`kinematics.csv` (`09_visual3d/steps/s07_release_kinematics.py`) holds segment
centres and joint angles computed from the released filled motion.
`score_alignment.csv` and `scores/` (`11_score_alignment/export_release.py`)
link the notes of the graded performances to the reference scores. For three
scores `pdf_score.py` reads the notes from the vector PDF; the other eleven come
from Audiveris and are corrected against the same PDF, measure by measure, by
`repair_omr_scores.py`. `align_pdf_score.py` aligns the performances to them.
The uncorrected Audiveris scores stay in `Data/Score/set1_xml/`: the fingering
benchmark (`graded_fingering/`) uses their score ids.

A video clip runs on its camera's clock, and `videos.csv` ties each released clip
to the clock of the audio, MIDI and motion: MIDI t = clip t * `clock_rate` +
`video_offset_s`, the offset being the MIDI time shown by the clip's frame 0.
The 2024 decks run 29.97 fps non-drop timecode while the audio clock counts
timecode seconds, so their clips fall behind by 1 ms per second (`clock_rate` =
1 / 1.001; 1 for `220819`). `measure_video_offsets.py` measures the offsets
from the audio tracks (a blurred clip through its unblurred twin) and writes
`Data/Pipeline/12_release/video_offsets.csv`, which the manifest step requires
for every clip it lists. `240828` clips are measured one by one; they were cut by
timecode difference taken as seconds into the source file, so a line per camera
predicts the offset and stands in where the correlation fails (short repetitive
drills; `method` = `model`). `220819` and `240523` clips share the placement of
their camera recording on the take, so `take_video_offsets.py` measures it on
the whole take (`take_audio`). The camera's own audio-to-picture skew is not
included.

The full recordings are released as well: `build_trials.py` writes every take
of every released session, whole, to `Data/Pipeline/12_release/trials/` on the
clock the piece cuts use (time 0 = the take's audio start; motion at 120 fps),
with the audio muted wherever the piano is silent by the MIDI (each note kept
from 0.1 s before its onset to 0.5 s after it stops sounding, sustain pedal
included; 20 ms fades). `_common/midi_notes.py` reads and writes every MIDI file: a key press
shorter than a tick would otherwise be read back as held until its key is struck again.
`flag_suspect_hand.py --takes` writes the takes' suspect masks. `build_trials.py` checks that cutting these files at each piece
window reproduces the piece files. The manifest lists them as

```
data/P<id>/takes/<session>_<take>/   one whole take, e.g. takes/240828_T1_P13_t1/
  audio.wav  midi.mid  hand.csv  hand_suspect_mask.csv  body.csv
```

(221112 participants 14 and 18 have motion only; take-level video is not
released yet; a take without MIDI keeps its audio unmuted, marked
`audio_muted=false` in `takes.csv`), with `takes.csv` (one row per take) and `pieces.csv`: every
piece window cut in a take (start and end on the take clock, motion rows),
its piece id, task and status (`confirmed`, `retake`, `rejected`,
`practice_variant`, `not_a_piece`, ...), and `best` with the path of the
representative performance in the piece-level folders.

`upload_hf.py --version X.Y.Z --repo SKY-Piano/SKY-Piano` sends a version
straight from `Data/` (only changed files) and tags it `vX.Y.Z`;
`upload_zenodo.py` archives 1.0.0 on Zenodo. From 0.3.12 on, every CSV under
`data/` is published gzip-compressed as `<name>.csv.gz` (about 38 GB of CSV
become about 17 GB; pandas reads them as is). The manifest and the pipeline
keep the plain files: `gz_store.py` keeps the compressed copies in
`Data/Release/_gz/` and rewrites one only when its source changed, and both
uploads publish from there. Versions follow semantic
versioning: pre-1.0 versions add sessions and modalities as they pass Stage 05
and are finished, and 1.0.0 is the complete release described in the paper.
The dataset card on Hugging Face lists what each version contains.

## Reusable helpers

Most code is tied to this corpus. These helpers make no corpus-specific
assumptions and can be imported on their own (all in `pipeline/_common/`
unless noted):

- `midi_xcorr.py`: coarse-to-fine cross-correlation alignment of audio
  against MIDI
- `video_xcorr.py`: video alignment through the camera's audio track
- `transform.py` (in `pipeline/02_spatial/hand/src/`): 3D rotation, axis
  alignment and coordinate utilities
- `slicing.py`: `slice_audio` / `slice_midi` for cutting audio and MIDI by
  timestamps

The other modules in `_common/` are corpus-specific code shared across stages
(normalized-data paths, the known-absences registry of permanent capture
gaps, motion–MIDI correlation, score following, piece naming).

## Not included

- **Tipiano fine-tuning baseline.** The paper fine-tunes Tipiano on the
  professional cohort (5-fold leave-one-pianist-out) as a use case. Tipiano
  is still under review and has not been released, so the scripts that
  convert the dataset to its input format, run the folds and evaluate them
  will be added once it is published.
- **Internal review tools.** The review pages used to confirm syncs and piece
  cuts, and one-off audit scripts, are not released; their verdicts are
  recorded by Stage 05 and decide what the release contains.

## Acknowledgments

This work was supported by the Seoul National University Research Grant in
2021 and the Yamaha Corporation Research Grant. The pipeline builds on
[PianoVAM](https://arxiv.org/abs/2509.08800) (fingering scoring),
[SAITS](https://github.com/WenjieDu/SAITS) (imputation),
[EgoBlur](https://github.com/facebookresearch/EgoBlur) (face anonymization),
[Audiveris](https://audiveris.github.io/audiveris/) (OMR),
[Parangonar](https://github.com/sildater/parangonar) (note alignment) and the
[PIG dataset](https://doi.org/10.1016/j.ins.2019.12.068)
(Tier C prior).

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). The
dataset is licensed separately under CC BY-NC-ND 4.0 with an Additional
Permission for Research Use; its terms come with the dataset.

## Citation

```bibtex
@inproceedings{bae2026skypiano,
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
}
```
