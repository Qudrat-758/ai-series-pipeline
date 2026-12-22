# AI series pipeline

[Русская версия](README_RU.md) · [How it works](PLAN.md)

Author: [Qudrat-758](https://github.com/Qudrat-758)

Turns a text storyboard into an animated graphic novel: painted shots with a moving camera, voices with emotion, music,
sounds, captions, titles and subtitles. The heavy models run on the **free GPUs of your own Kaggle account**; an ordinary
computer without a graphics card does everything else.

```
storyboard (txt) ──► pictures   FLUX.2 klein            ┐ Kaggle, free GPU
                 ──► voices     Qwen3-TTS, Fish Audio   ┘
                 ──► camera moves, sound mix, titles, subtitles   your computer ──► mp4 + srt
```

The repository is empty: you fill it with your own characters, voices, storyboard and your own Kaggle account.

| What is yours | Where it goes |
|---|---|
| Kaggle key | the file `.env` (sample: `.env.example`) |
| characters, places, voices, sounds, credits | `projects/my-series/project.json` |
| storyboard | `projects/my-series/script/` |
| photos and drawings of the characters (optional) | `input/cast/` |
| voice recordings (optional) | `input/voices/` |
| music, sounds (optional) | `input/music/`, `input/sounds/` |
| the finished video appears here | `output/my-series/` |

Each of these folders has a README: what to put there and how to write it. Separately, in `examples/`, there is an
**example**: a short scene with two invented characters, in English (`demo`) and in Russian (`demo-ru`).

**Status.** The jobs in `kaggle/jobs` are a cleaned-up copy of jobs that were used to make full episodes of 35-40 minutes.
After the clean-up the Russian demo was made from start to finish on Kaggle (December 2026, Windows 11). The English demo
uses the same jobs and pictures, but its voices were not recorded there. Kaggle changes from time to time, so start with
the smoke test and the demo.

## What you need

- Windows, macOS or Linux, 8 GB of memory, about 5 GB of free disk space. Tested on Windows 11.
- Python 3.11 or newer, git, ffmpeg.
- Your own free [Kaggle](https://www.kaggle.com) account with a **verified phone number**: without it Kaggle gives neither
  GPU nor internet access to jobs. The free quota is usually 30 GPU hours a week.

## Installation

**1. Programs.** Windows (PowerShell):

```powershell
winget install Python.Python.3.12
winget install Git.Git
winget install Gyan.FFmpeg
```

macOS: `brew install python git ffmpeg`. Debian/Ubuntu: `sudo apt install python3-venv git ffmpeg`.
Open a new terminal and check: `python --version`, `ffmpeg -version`.

**2. This repository.**

```powershell
git clone <URL of this repository>
cd ai-series-pipeline
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux the fourth line is `source .venv/bin/activate`. Activate the environment again in every new terminal.

**3. First video, no account needed.**

```powershell
python tools/render.py demo
```

In a minute or two you get `output/demo/demo.mp4`. It is an animatic: grey cards instead of pictures, blips instead of
voices, but the real timing, captions, music and titles. If it plays, the local part works.

**4. Your Kaggle key.** On kaggle.com open *Settings*, verify the phone number, then create a token in the *API* section.
Copy `.env.example` to `.env` and paste the token after `KAGGLE_API_TOKEN=`. The old kind of key (username + key) works too.
`.env` is ignored by git. Never show the key to anyone and never put it into the code.

```powershell
copy .env.example .env
notepad .env
python tools/kjob.py quota
python tools/kjob.py run smoke --project demo --max-hours 0.2
```

`quota` prints the GPU hours you have left, `smoke` checks the GPU and the internet on Kaggle.

## The demo with real pictures and voices

Together this took 0.43 GPU hours, plus the time in the Kaggle queue. Every redo adds about 0.1 hours: most of it is loading.

**Pictures.** First the character cards: reference portraits that keep a character the same in every shot.

```powershell
python tools/images.py cards demo
python tools/kjob.py dataset demo-img-in
python tools/kjob.py run img_klein --project demo --max-hours 1
python tools/images.py import demo
python tools/images.py sheet demo
```

Open `output/demo/img/sheets/cards_00.jpg`, choose a variant for each character, then draw the shots:

```powershell
python tools/images.py pick demo nora=1 bolt=2
python tools/images.py frames demo
python tools/kjob.py dataset demo-img-in
python tools/kjob.py run img_klein --project demo --max-hours 1
python tools/images.py import demo
```

A shot came out badly? `python tools/images.py redo demo 0106 --seeds 2,3,4`, then `dataset`, `run`, `import` again and
`python tools/images.py pick demo 0106=3`.

**Voices.** First the invented voices by description. Listen to `output/demo/voice/design/*.wav` and choose:

```powershell
python tools/voices.py design demo
python tools/kjob.py dataset demo-design-in
python tools/kjob.py run voice_design --project demo --max-hours 0.5
python tools/voices.py import demo
python tools/voices.py pick demo nora=1 bolt=2
```

Then all the lines. Every line is recorded twice, Whisper checks the words, the best take is chosen automatically:

```powershell
python tools/voices.py lines demo
python tools/kjob.py dataset demo-voice-in
python tools/kjob.py run voice_fish --project demo --max-hours 1
python tools/voices.py import demo
python tools/voices.py final demo
```

**Video.**

```powershell
python tools/render.py demo
```

Better camera moves (optional): `pip install -r requirements-depth.txt`, then `python tools/motion.py depth demo` before
`render`. The near and the far plane then move separately.

If a job waits in the queue for more than two hours, the program exits and tells you how to come back
(`kjob.py wait ...`). Do not cancel the job on the site: a new one goes to the end of the queue.

## Your own series

The folder `projects/my-series` is ready and empty. Fill in two things.

**1. `project.json`**: language, picture style, places, characters (appearance, card, voice), sounds, credits. What to write
in each field: [projects/my-series/README.md](projects/my-series/README.md).

**2. `script/s01.txt`**: the storyboard of the first scene. Create this file yourself, a template to copy is in
[projects/my-series/script/README.md](projects/my-series/script/README.md). This is a piece of the example:

```
== S01 The Last Biscuit | place: kitchen | time: night
SHOT 0105 2.5 cu | nora | Nora looks over her glasses, narrowed eyes | hold
  nora [quiet, dangerous] Bolt.
  ~ 0.5
  nora [angry] WHERE IS MY BISCUIT?!
```

- `SHOT` = number, shortest length in seconds, framing (`cu cu_low medium two wide low insert`) | who is in the picture |
  what is in the picture, in English | camera (`hold push push_slow push_fast pull pan_l pan_r tilt_up tilt_down shake
  whip flash flicker spin none`).
- `[quiet, dangerous]` = how to say it. A line in CAPITALS is shouted, a single word in CAPITALS is louder.
- `~ 0.5` = pause. `SFX`, `AMB`, `MUSIC` = sounds. The full description is at the top of `tools/script.py`.

`python tools/script.py stats my-series` shows the length, `python tools/render.py my-series` shows the rhythm. It is much
cheaper to fix the storyboard at this stage than after the pictures are drawn. Then the same commands as in the demo, with
`my-series` instead of `demo`.

For Russian there are automatic stress marks: `pip install ruaccent`.

Your own voice: put a clean recording of 10-15 seconds into `input/voices/` and set `ref_wav` and `ref_text` (its exact
words) in `project.json`. Your own picture of a character: put it into `input/cast/` and set `card_image`.

## People, voices and honesty

- Use the face or the voice of a real person only if this person clearly agreed to it. For a child, ask the parents.
- Tell the viewers that the video is made with AI.
- Datasets and jobs are created as private. Your materials still go to Kaggle: do not upload what must not leave your home.
- Before you publish your own copy: `python tools/check_secrets.py`.

## Models and licences

The code is under the [MIT licence](LICENSE). The models are not included, the jobs download them, and each has its own licence.
Check the current text yourself before use:

| What for | Model | Licence |
|---|---|---|
| pictures | FLUX.2 klein 4B | Apache 2.0 |
| invented voices | Qwen3-TTS 1.7B VoiceDesign | Apache 2.0 |
| lines | Fish Audio S2 Pro (weights) | Fish Audio Research License: **research and non-commercial use only**; show "Built with Fish Audio" |
| lines | fish-speech (code) | Fish Audio Community License |
| checking the words | Whisper large-v3-turbo | MIT |
| depth (optional) | Depth Anything V2 Small | Apache 2.0 |
| Russian stress (optional) | RUAccent | MIT |

So a video voiced with Fish Audio S2 Pro may not be sold or monetised without a separate licence from Fish Audio.

## Common problems

| Message | What to do |
|---|---|
| `the storyboard is empty` | put the file `s01.txt` into `projects/my-series/script/` |
| `fill in ...` | fill in the named field in `project.json` |
| `Kaggle does not see your account` | check `.env`: it must be named exactly `.env`, without `.txt` |
| `no GPU quota in the answer` | verify the phone number on Kaggle |
| `dataset ... is not ready` | run `kjob.py dataset ...` first and wait for "dataset is ready" |
| `both GPU slots are busy` | Kaggle runs two GPU jobs at a time: wait, or add `--wait-slot 5` |
| the job finished with an error | open `kaggle/results/<project>-<job>/v<N>/result.json` and `logs/` next to it |
| boxes instead of letters | set `FONT_FILE` in `.env` to a font that has your alphabet |
