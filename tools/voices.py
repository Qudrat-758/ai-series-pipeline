"""Voices: invented voices from a description, all lines of the episode, choice of takes, processing.

  python tools/voices.py design demo [nora bolt]   prepare voice samples from the descriptions in project.json
  python tools/voices.py import demo                copy downloaded samples / takes into output/<project>/voice/
  python tools/voices.py pick   demo nora=2 bolt=1   choose the reference voice of a character
  python tools/voices.py lines  demo [0102_1 ...]   prepare the lines (all that have no take yet, or the named ones)
  python tools/voices.py take   demo 0102_1=3       choose a take by hand instead of the automatic choice
  python tools/voices.py final  demo                best take -> effects, tempo, loudness -> voice/final/*.wav

"design" and "lines" fill kaggle/data/<project>-design-in and <project>-voice-in. Then:
  python tools/kjob.py dataset <project>-design-in    and    kjob.py run voice_design --project <project> --max-hours 0.5
  python tools/kjob.py dataset <project>-voice-in     and    kjob.py run voice_fish   --project <project> --max-hours 1

Voice settings of a character in project.json -> "voice":
  design       description of an invented voice (in English); sample - what it says in the sample (10-15 s of speech)
  ref_wav, ref_text   your own recording and its exact text instead of an invented voice.
                      Only your own voice or the voice of a person who agreed to it.
  effect       a name from EFFECTS below or a raw ffmpeg filter chain
  tempo        speed-up without changing the pitch, 1.0-1.3 (default 1.0); max_rate - never faster, syllables per second
"""
from __future__ import annotations

import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from common import DATA, Project, die, ff, has_filter, latest_result, need_ffmpeg, read_json, rel, write_json
from script import plan

SR = 48000
LANGUAGE = {"en": "English", "ru": "Russian", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
            "pt": "Portuguese", "ja": "Japanese", "ko": "Korean", "zh": "Chinese"}  # languages of Qwen3-TTS
EFFECTS = {
    "none": "",
    "deep": "rubberband=pitch=0.89:formant=preserved,highpass=f=60",
    "giant": "rubberband=pitch=0.86:formant=preserved,chorus=0.6:0.85:45|65:0.22|0.18:0.25|0.35:1.4|1.1,"
             "aecho=0.85:0.55:110|190:0.22|0.12,highpass=f=45",
    "robot": "rubberband=pitch=0.93:formant=preserved,chorus=0.7:0.85:14:0.16:0.4:1.6,aecho=0.75:0.6:11|19:0.22|0.15,"
             "highpass=f=70,equalizer=f=2600:t=q:w=1:g=2",
    "droid": "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75,"
             "highpass=f=150,lowpass=f=7500,acompressor=threshold=-20dB:ratio=4",
    "mask": "rubberband=pitch=0.94:formant=preserved,highpass=f=90,lowpass=f=6000,aecho=0.6:0.5:7|13:0.35|0.25,"
            "acompressor=threshold=-20dB:ratio=3:attack=5:release=80",
    "inner": "highpass=f=140,lowpass=f=7000,aecho=0.8:0.6:55|110|170:0.32|0.2|0.12",
    "ghost": "highpass=f=220,lowpass=f=6500,chorus=0.6:0.8:40|60:0.25|0.2:0.3|0.4:1.2|0.9,"
             "aecho=0.8:0.7:180|360|540:0.35|0.22|0.12",
    "small": "rubberband=pitch=1.19:formant=shifted,highpass=f=110",
}
MODES = {
    "vo": "lowpass=f=2600,highpass=f=120,aecho=0.7:0.45:38|74:0.35|0.22",
    "phone": "highpass=f=320,lowpass=f=3400,acompressor=threshold=-20dB:ratio=4:attack=5:release=80,volume=2dB,asoftclip=type=tanh",
    "radio": "highpass=f=450,lowpass=f=2900,acompressor=threshold=-22dB:ratio=6:attack=3:release=60,volume=4dB,asoftclip=type=tanh",
}


# ---------- preparing the Kaggle datasets ----------
def dataset_dir(name: str) -> Path:
    d = DATA / name
    d.mkdir(parents=True, exist_ok=True)
    for p in d.iterdir():  # only files prepared by this program live here
        if p.is_file():
            p.unlink()
    return d


def design(pr: Project, only):
    items = []
    if pr.lang not in LANGUAGE:
        die(f"Qwen3-TTS does not know the language '{pr.lang}' (known: {', '.join(LANGUAGE)})")
    for name, c in pr.chars.items():
        v = c.get("voice", {})
        if not v.get("design") or v.get("ref_wav") or (only and name not in only):
            continue
        if not v.get("sample"):
            die(f"{name}: project.json -> voice -> sample is empty")
        items += [{"name": f"{name}_s{k}", "text": v["sample"], "instruct": v["design"], "language": LANGUAGE[pr.lang],
                   "seed": k} for k in range(1, int(v.get("variants", 3)) + 1)]
    if not items:
        die(f"no invented voices: fill in voice -> 'design' and 'sample' in {rel(pr.dir / 'project.json')}")
    d = dataset_dir(f"{pr.name}-design-in")
    write_json(d / "plan.json", {"items": items})
    print(f"{rel(d)}: {len(items)} samples. Next:\n  python tools/kjob.py dataset {d.name}\n"
          f"  python tools/kjob.py run voice_design --project {pr.name} --max-hours 0.5")


def reference(pr: Project, name: str):
    """(wav, text) of the reference voice, or None."""
    v = pr.chars[name].get("voice", {})
    if v.get("ref_wav"):
        if not v.get("ref_text"):
            die(f"{name}: ref_text (the exact words of ref_wav) is missing in project.json")
        return pr.path(v["ref_wav"]), v["ref_text"]
    wav = pr.voice / "ref" / f"{name}.wav"
    return (wav, v.get("sample", "")) if wav.exists() else None


def takes_of(pr: Project, line: str):
    return sorted((pr.voice / "cand").glob(f"{line}_t*.wav"), key=lambda p: int(p.stem.rsplit("_t", 1)[1]))


def lines(pr: Project, only):
    _, shots = plan(pr, stress=True)
    voices, items, missing = {}, [], []
    for sh in shots:
        for ev in sh["events"]:
            if "who" not in ev or (only and ev["name"] not in only):
                continue
            have = takes_of(pr, ev["name"])
            if have and not only:
                continue
            ref = reference(pr, ev["who"])
            if not ref or not ref[0].exists():
                missing.append(ev["who"])
                continue
            voices[ev["who"]] = ref
            last = int(have[-1].stem.rsplit("_t", 1)[1]) if have else 0
            items.append({"name": ev["name"], "voice": ev["who"], "n": 2, "seed": 11 + last, "take0": last,
                          "text": (f"[{ev['tags']}] " if ev["tags"] else "") + ev["voice_text"]})
    if missing:
        die(f"no reference voice for: {', '.join(sorted(set(missing)))}. First: voices.py design, import, pick")
    if not items:
        print("every line already has a take")
        return
    d = dataset_dir(f"{pr.name}-voice-in")
    for name, (wav, _) in voices.items():
        shutil.copy2(wav, d / f"ref_{name}.wav")
    write_json(d / "plan.json", {"language": pr.lang, "lines": items,
                                 "voices": {n: {"ref": f"ref_{n}.wav", "ref_text": t} for n, (_, t) in voices.items()}})
    print(f"{rel(d)}: {len(items)} lines, voices: {', '.join(voices)}. Next:\n  python tools/kjob.py dataset {d.name}\n"
          f"  python tools/kjob.py run voice_fish --project {pr.name} --max-hours 1")


def import_result(pr: Project, folder=None):
    found = [Path(folder)] if folder else []
    if not found:
        for job in ("voice_design", "voice_fish"):
            if (DATA.parent / "results" / f"{pr.name}-{job}").exists():
                found.append(latest_result(pr.name, job))
    if not found:
        die("nothing downloaded yet: run voice_design or voice_fish with tools/kjob.py")
    for src in found:
        for sub, dst in (("design", pr.voice / "design"), ("cand", pr.voice / "cand")):
            files = sorted(src.rglob(f"{sub}/*.wav"))
            if files:
                dst.mkdir(parents=True, exist_ok=True)
                for f in files:
                    shutil.copy2(f, dst / f.name)
                print(f"{rel(src)}: {len(files)} files -> {rel(dst)}")
        heard = read_json(pr.voice / "asr.json", {})
        for f in src.rglob("asr_w*.json"):
            heard.update(read_json(f))
        if heard:
            write_json(pr.voice / "asr.json", heard)


def pick(pr: Project, pairs):
    for pair in pairs:
        name, _, k = pair.partition("=")
        src = pr.voice / "design" / f"{name}_s{k}.wav"
        if not src.exists():
            die(f"no sample {rel(src)}")
        dst = pr.voice / "ref" / f"{name}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"{name}: sample {k} -> {rel(dst)}")


def take(pr: Project, pairs):
    manual = read_json(pr.voice / "takes_manual.json", {})
    for pair in pairs:
        line, _, k = pair.partition("=")
        if not (pr.voice / "cand" / f"{line}_t{k}.wav").exists():
            die(f"no take {line}_t{k}")
        manual[line] = f"{line}_t{k}"
    write_json(pr.voice / "takes_manual.json", manual)
    print("takes chosen by hand:", ", ".join(manual.values()))


# ---------- choosing the best take ----------
def words_of(s: str, same: dict | None = None):
    s = s.lower().replace("ё", "е").replace("\u0301", "").replace("’", "'")
    return [(same or {}).get(w, w) for w in re.findall(r"[^\W_]+(?:'[^\W_]+)?", s)]


def cer(a, b):
    """Character error rate between two word lists."""
    a, b = " ".join(a), " ".join(b)
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)] / max(1, len(b))


def syllables(text: str) -> int:
    ru = len(re.findall("[аеёиоуыэюя]", text.lower()))
    return max(1, ru + len(re.findall("[aeiouy]+", text.lower())))


def mono(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(1), sr


def trim(x, sr, thr_db=-45.0, pre=0.06, post=0.14):
    """Cut the silence at the edges. Returns (sound, how many samples were cut at the start)."""
    hop = int(0.02 * sr)
    if len(x) < hop * 3:
        return x, 0
    rms = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, mode="same")[::hop] + 1e-12)
    act = np.where(20 * np.log10(rms / (rms.max() + 1e-9)) > thr_db)[0]
    if not len(act):
        return x, 0
    a = max(0, act[0] * hop - int(pre * sr))
    return x[a:min(len(x), act[-1] * hop + hop + int(post * sr))], a


def choose(pr: Project, events):
    """The take where Whisper hears the right words, with a natural length and without clipping."""
    heard = read_json(pr.voice / "asr.json", {})
    manual = read_json(pr.voice / "takes_manual.json", {})
    same = pr.cfg.get("same_words", {})  # words Whisper spells differently: {"okay": "ok"}
    picked, redo = {}, []
    for ev in events:
        best = None
        for f in takes_of(pr, ev["name"]):
            x, sr = mono(f)
            dur = len(trim(x, sr)[0]) / sr
            err = cer(words_of(heard[f.stem]["text"], same), words_of(ev["text"], same)) if f.stem in heard else None
            expected = syllables(ev["text"]) / 4.6 + 0.3
            score = 10 * (err or 0) + 0.6 * abs(math.log(max(dur, 0.2) / expected)) + \
                (3 if dur > 2.3 * expected + 1.0 else 0) + 50 * float(np.mean(np.abs(x) > 0.995))
            row = {"take": f.stem, "cer": None if err is None else round(err, 3), "dur": round(dur, 2),
                   "score": round(score, 3), "heard": heard.get(f.stem, {}).get("text")}
            if manual.get(ev["name"]) == f.stem:
                best = {**row, "manual": True}
                break
            if best is None or score < best["score"]:
                best = row
        if best:
            picked[ev["name"]] = best
            if (best["cer"] or 0) > 0.12 and not best.get("manual"):
                redo.append(ev["name"])
    write_json(pr.voice / "pick.json", {"pick": picked, "redo": redo})
    return picked, redo


# ---------- processing ----------
def loudness(x, sr):
    import pyloudnorm as pyln
    if len(x) < int(0.45 * sr):
        x = np.concatenate([x, np.zeros(int(0.45 * sr) - len(x) + 1, dtype=x.dtype)])
    return float(pyln.Meter(sr).integrated_loudness(x))


def louder_words(x, sr, words, targets, offset, gain_db=4.0):
    """+dB on the words written in capitals (borders from Whisper), 30 ms ramps."""
    wanted = {w for t in targets for w in words_of(t)}
    env, g, fade = np.ones(len(x), np.float32), 10 ** (gain_db / 20), int(0.03 * sr)
    for w, s, e in words:
        a, b = max(0, int((s - offset) * sr)), min(len(x), int((e - offset) * sr))
        if not wanted & set(words_of(w)) or b - a < fade * 2:
            continue
        shape = np.full(b - a, g, np.float32)
        shape[:fade], shape[-fade:] = np.linspace(1, g, fade), np.linspace(g, 1, fade)
        env[a:b] = np.maximum(env[a:b], shape)
    return x * env


def target_lufs(ev):
    tags = ev["tags"].lower()
    if ev.get("shout") or re.search("shout|scream|yell", tags):
        return -15.0
    return -21.0 if re.search("whisper|quiet|soft|tender|sleepy", tags) else -18.0


def effect_chain(name: str, tempo: float) -> str:
    chain = EFFECTS.get(name, name)  # an unknown name is used as a raw ffmpeg filter chain
    if not has_filter("rubberband"):
        if "rubberband" in chain:
            print("note: this ffmpeg has no 'rubberband' filter, the pitch is not changed")
            chain = ",".join(x for x in chain.split(",") if not x.startswith("rubberband"))
        speed = f"atempo={tempo:.3f}"
    else:
        speed = f"rubberband=tempo={tempo:.3f}:formant=preserved"
    parts = ["highpass=f=70"] + ([speed] if tempo > 1.01 else []) + ([chain] if chain else [])
    return ",".join(parts)


def filtered(x, sr, chain, tmp: Path):
    sf.write(tmp / "a.wav", x, sr, subtype="FLOAT")
    ff("-i", tmp / "a.wav", "-af", chain, "-ar", SR, "-ac", 1, "-c:a", "pcm_f32le", tmp / "b.wav")
    return mono(tmp / "b.wav")[0]


def final(pr: Project):
    need_ffmpeg()
    _, shots = plan(pr)
    events = [ev for sh in shots for ev in sh["events"] if "who" in ev]
    picked, redo = choose(pr, events)
    heard = read_json(pr.voice / "asr.json", {})
    done = {}
    (pr.voice / "final").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for ev in events:
            p = picked.get(ev["name"])
            if not p:
                continue
            v = pr.chars[ev["who"]].get("voice", {})
            x, sr = mono(pr.voice / "cand" / f"{p['take']}.wav")
            y, cut = trim(x, sr)
            y = louder_words(y, sr, heard.get(p["take"], {}).get("words", []), ev["accent"], cut / sr)
            rate = syllables(ev["text"]) / max(0.3, len(y) / sr)
            tempo = min(float(v.get("tempo", 1.0)), max(1.0, float(v.get("max_rate", 6.8)) / rate))
            z = filtered(y, sr, effect_chain(v.get("effect", "none"), tempo), Path(td))
            if ev["mode"] in MODES:
                z = filtered(z, SR, MODES[ev["mode"]], Path(td))
            level = loudness(z, SR)
            if level > -60:
                z = z * 10 ** ((float(v.get("lufs", target_lufs(ev))) - level) / 20)
                if np.abs(z).max() > 1.18:  # one click must not make the whole line quiet: limiter
                    z = filtered(z * 0.25, SR, "alimiter=level_in=4:limit=0.85:attack=2:release=60:level=disabled", Path(td))
            z = z * min(1.0, 0.89 / (np.abs(z).max() + 1e-9))
            sf.write(pr.voice / "final" / f"{ev['name']}.wav", z, SR, subtype="PCM_16")
            done[ev["name"]] = {"take": p["take"], "dur": round(len(z) / SR, 3), "tempo": round(tempo, 3)}
            print(f"{ev['name']} {ev['who']}: {p['take']}, {len(z) / SR:.2f} s, x{tempo:.2f}, heard: {p['heard']}")
    write_json(pr.voice / "final.json", done)
    print(f"lines ready: {len(done)} of {len(events)}")
    if redo:
        print(f"Whisper heard other words, listen to them: {', '.join(redo)}\n"
              f"  other take: voices.py take {pr.name} <line>=<number>;  new takes: voices.py lines {pr.name} {' '.join(redo)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    actions = {"design": lambda p, r: design(p, set(r)), "lines": lambda p, r: lines(p, set(r)),
               "import": lambda p, r: import_result(p, *r[:1]), "pick": pick, "take": take, "final": lambda p, r: final(p)}
    if len(a) < 2 or a[0] not in actions:
        sys.exit(__doc__)
    actions[a[0]](Project(a[1]), a[2:])
