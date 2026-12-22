# How the pipeline works

[Русская версия](PLAN_RU.md) · [Installation](README.md)

## Idea

An animated graphic novel does not need a video model. Good drawings, a moving camera, live voices, pauses and sound carry
the story, and one episode fits into the free weekly GPU quota. Everything creative is text in `projects/<name>`; everything
generated is in `output/<name>` and can be made again.

## Stages

| # | Stage | Program | Where | Result in `output/<name>` |
|---|---|---|---|---|
| 1 | storyboard: check, timing, text for the voices | `script.py` | computer | `shots.json` |
| 2 | animatic: rhythm without pictures and voices | `render.py` | computer | `<name>.mp4` (draft) |
| 3 | character cards, choice by eye | `images.py cards / pick` + job `img_klein` | Kaggle | `img/cards/` |
| 4 | shots, redo of bad ones | `images.py frames / redo` + job `img_klein` | Kaggle | `img/panels/` |
| 5 | invented voices, choice by ear | `voices.py design / pick` + job `voice_design` | Kaggle | `voice/ref/` |
| 6 | all lines, two takes, Whisper check | `voices.py lines` + job `voice_fish` | Kaggle | `voice/cand/`, `voice/asr.json` |
| 7 | best take, tempo, effects, loudness | `voices.py final` | computer | `voice/final/` |
| 8 | depth maps (optional) | `motion.py depth` | computer | `img/depth/` |
| 9 | sound mix, camera, titles, subtitles, check | `render.py` | computer | `<name>.mp4`, `<name>.srt` |

Stages 3-4 and 5-7 do not depend on each other. `render.py` works after any of them: what is missing is replaced with a
grey card or a blip.

## Folders

```
projects/<name>/project.json      settings: style, places, characters, voices, sounds, credits
projects/<name>/script/*.txt      storyboard, one file per scene
projects/<name>/overrides.json    corrections of single shots (optional)
tools/                            programs for your computer
kaggle/common/base.py             common part of the jobs: step log, time limits, result.json
kaggle/jobs/<job>/                job.json (settings) + job.py (code)
kaggle/data, build, results       what is sent and what is downloaded        (not in git)
examples/                         example only: demo and demo-ru, built like a project
input/cast, voices, music, sounds your photos, recordings, music, sounds     (not in git)
output/<name>/                    everything generated                       (not in git)
```

## How a Kaggle job travels

1. `images.py` or `voices.py` puts `plan.json` and the reference files into `kaggle/data/<name>`.
2. `kjob.py dataset` uploads this folder as a private dataset.
3. `kjob.py run` assembles one script (`# @include` lines are replaced with files), checks it for keys, checks the quota,
   sends the job with a hard time limit and waits.
4. The job writes `result.json` after every step, so a failure in the middle does not lose finished files.
5. The result is downloaded to `kaggle/results/<name>-<job>/v<N>`, the GPU time goes to `kaggle/ledger.jsonl`.

## Decisions worth keeping

**Pictures**
- FLUX.2 klein on a T4: fp16 for the transformer, fp32 for the VAE; the text encoder is unloaded before drawing.
- Each of the two T4 cards draws its half of the list. The models are loaded one after another, otherwise the RAM runs out.
- A character stays the same because its card is attached to every shot, not because of a long description.
- The words "exactly one person" are added to shots with one character: the model likes to draw twins.
- An expression has to be written into the description of the shot. A smiling card gives a smile even in a sad scene.
- An image model does not understand "no ...": describe what is there, do not mention what must be absent.
- Look for accidental logos: the words "green robot display" gave a famous mascot. Describe the thing itself instead.

**Voices**
- Direction in square brackets works: `[tired, dry]`, `[whispering]`. Words like "excited" or "fast" make the speech rush.
- Pauses are written into the text as "…".
- Capitals are not sent to the model, they spoil the delivery. Louder words are made afterwards by volume.
- Two takes and an automatic choice: fewest wrong words, natural length, no clipping. Whisper mishears laughter and
  names: listen to the listed lines and choose by hand with `voices.py take`.
- Some Russian words are spoken with the wrong stress even with a stress mark ("робот" was). Change the sentence.
- A reference voice of 10-15 seconds is enough. It must be clean, without music and other voices.

**Editing and sound**
- Length of a shot = speech + pauses, and never less than the number in the storyboard. Captions add reading time.
- Silence after a joke matters more than one more shot.
- Music and ambience go down under speech; on every line speech is at least 9 dB above them.
- Every scene needs an ambience (`AMB`), otherwise there is digital silence between the lines.
- The mix is -14 LUFS, the usual level of video sites, with a limiter for true peaks.
- The camera zoom is limited to 1.18, so that a 1344x768 picture stays sharp in a 1280x720 video.

## Numbers from real episodes (two T4, one hour = one hour of quota)

| Work | Time |
|---|---|
| 93 shots | 30 min |
| 12 shots | 8 min (most of it is loading) |
| 287 lines, two takes each, with the Whisper check | 50 min |
| 48 samples of invented voices | 19 min |

An episode of 35-40 minutes is about 600 shots and 300 lines: roughly 5 GPU hours with redone shots.

## Not included

- Face replacement and training of voice models. The demo does not need them, and they are easy to misuse.
- Video models (image-to-video), lip sync, generation of music and sounds. Add your own files in `project.json -> sound`.

## Ideas

- A job for image-to-video on a few key shots.
- A second voice model with a licence that allows commercial use.
- A page for choosing cards, shots and takes with the mouse.
