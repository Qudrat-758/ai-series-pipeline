"""Timeline, sound mix, subtitles, check.

  python tools/build.py timeline demo [S01 ...]    when every shot and line starts
  python tools/build.py audio    demo [S01 ...]    voices + music + ambience + sounds -> output/<project>/build/mix_<part>.wav
  python tools/build.py srt      demo [S01 ...]    subtitles
  python tools/build.py check    demo [S01 ...] [--whisper]    loudness, clipping, silence, speech over music

Without scene names - the whole episode ("all"). A line that has no voice yet gets a "blip" voice of the right length,
so the rhythm can be judged before any GPU time is spent. The mix is normalised to -14 LUFS.
Sounds - project.json -> "sound": {"sfx": {name: [file, dB]}, "amb": {name: [file, dB, {options}]}, "music": {...}}.
Options: duck - how many dB quieter under speech; loop; fade_in - seconds; hit - second of the file that must fall on the
event time; speaker - music from a small loudspeaker; voc - separate vocal track that disappears under speech.
In the storyboard: MUSIC theme@0.5, MUSIC theme:12.5@0 (start from 12.5 s of the file), MUSIC stop@2 | cut@2 | tapestop@2.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

import sfx_synth
from common import Project, die, ff, need_ffmpeg, read_json, rel, write_json
from script import GAP, LEAD, TAIL, line_estimate, plan

SR = 48000
TARGET_LUFS = -14.0
SFX_HIT = 0.45           # s: the beginning of a sound keeps its loudness
SFX_TAIL_DUCK_DB = 12    # dB: how much quieter its tail is under speech
VOC_DUCK_DB = 35         # dB: a singer under the lines of the characters
MIN_SPEECH_DB = 9.0      # dB: speech over music and ambience, at least, on every line
VOICE_COMP = "acompressor=threshold=-14dB:ratio=3:attack=5:release=100:knee=6:detection=rms:makeup=1"


def timeline(pr: Project, only=None):
    _, shots = plan(pr)
    if only:
        unknown = set(only) - {s["scene"] for s in shots}
        if unknown:
            die(f"no such scene: {', '.join(sorted(unknown))}")
        shots = [s for s in shots if s["scene"] in only]
    voices = read_json(pr.voice / "final.json", {})
    t, out = 0.0, []
    for sh in shots:
        cur, lines = LEAD, []
        for ev in sh["events"]:
            if "pause" in ev:
                cur += ev["pause"]
            elif "who" in ev:
                have = ev["name"] in voices and (pr.voice / "final" / f"{ev['name']}.wav").exists()
                d = voices[ev["name"]]["dur"] if have else line_estimate(ev["text"])
                lines.append({"name": ev["name"], "who": ev["who"], "text": ev["text"], "start": round(t + cur, 3),
                              "dur": round(d, 3), "have": have})
                cur += d + GAP
        dur = round(max(sh["min"], cur - GAP + TAIL if lines else 0.0), 3)
        out.append({k: sh[k] for k in ("id", "scene", "framing", "chars", "prompt", "cam")} |
                   {"start": round(t, 3), "dur": dur, "lines": lines,
                    "events": [e for e in sh["events"] if "who" not in e and "pause" not in e]})
        t += dur
    tag = "_".join(only) if only else "all"
    write_json(pr.build / f"timeline_{tag}.json", {"total": round(t, 3), "shots": out})
    return out, t, tag


# ---------- sounds ----------
def read(pr: Project, name: str):
    """Stereo float32 at 48 kHz."""
    if name.startswith("synth:"):
        return sfx_synth.make(name[6:]).copy()
    p = pr.path(name)
    if not p.exists():
        die(f"sound file not found: {name}")
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    if sr != SR:
        pos = np.linspace(0, len(x) - 1, int(round(len(x) * SR / sr)))
        x = np.stack([np.interp(pos, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)
    return np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]


def blips(who: str, dur: float):
    """Placeholder voice: soft syllable-like blips, every character has its own pitch."""
    f0 = 170 + sum(map(ord, who)) % 7 * 28
    x = np.zeros(int(dur * SR), np.float32)
    rng = np.random.default_rng(sum(map(ord, who)))
    for i in range(0, max(1, len(x) - int(0.1 * SR)), int(0.16 * SR)):
        b = sfx_synth.tone(f0 * rng.uniform(0.9, 1.15), 0.09, a=0.01, r=0.04, harm=0.3) * 0.12
        x[i:i + len(b)] += b[: len(x) - i]
    return np.stack([x, x], 1)


def place(buf, x, at, gain_db=0.0):
    i = int(round(at * SR))
    if i < 0:
        x, i = x[-i:], 0
    n = min(len(x), len(buf) - i)
    if n > 0:
        buf[i:i + n] += x[:n] * (10 ** (gain_db / 20))


def tapestop(x, dur=0.6):
    """A tape that stops: the speed falls to zero."""
    pos = np.cumsum(np.linspace(1.0, 0.0, int(dur * SR)) ** 1.3)
    pos = pos[pos < len(x) - 1]
    return np.stack([np.interp(pos, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)


def through_ffmpeg(pr: Project, x, chain):
    a, b = pr.build / "_tmp_a.wav", pr.build / "_tmp_b.wav"
    sf.write(a, x, SR, subtype="FLOAT")
    ff("-i", a, "-af", chain, "-ar", SR, "-c:a", "pcm_f32le", b)
    y, _ = sf.read(b, dtype="float32", always_2d=True)
    a.unlink()
    b.unlink()
    out = np.zeros_like(x)
    out[: min(len(y), len(out))] = y[: len(out)]
    return out


def smooth(active, n, att=0.08, rel_=0.5):
    """Envelope 0..1 from 10 ms flags: quickly on, slowly off."""
    a, r, v = math.exp(-0.01 / att), math.exp(-0.01 / rel_), 0.0
    e = np.zeros(len(active), np.float32)
    for i, on in enumerate(active):
        v = float(on) + (v - float(on)) * (a if on > v else r)
        e[i] = v
    e = np.repeat(e, int(0.01 * SR))[:n]
    return np.pad(e, (0, n - len(e)))[:, None]


def duck_gain(env, db):
    return 1 - env * (1 - 10 ** (-db / 20))


def audio(pr: Project, only=None):
    import pyloudnorm as pyln
    need_ffmpeg()
    shots, total, tag = timeline(pr, only)
    sound = pr.cfg.get("sound", {})
    n = int((total + 2.0) * SR)
    voice, music, amb, sfx, sfx_tail = (np.zeros((n, 2), np.float32) for _ in range(5))
    talk = np.zeros(int(n / (0.01 * SR)) + 1, bool)
    for ln in (x for sh in shots for x in sh["lines"]):
        x = read(pr, str(pr.voice / "final" / f"{ln['name']}.wav")) if ln["have"] else blips(ln["who"], ln["dur"])
        place(voice, x, ln["start"])
        talk[int(ln["start"] / 0.01): int((ln["start"] + ln["dur"]) / 0.01) + 1] = True
    if talk.any():
        voice = through_ffmpeg(pr, voice, VOICE_COMP)
    duck = smooth(talk, n)
    # the singer comes back slowly, otherwise he "blinks" between the lines
    duck_voc = smooth(np.convolve(talk.astype(float), np.ones(150))[: len(talk)] > 0, n, att=0.15, rel_=1.5)
    scene_end = {sh["scene"]: sh["start"] + sh["dur"] for sh in shots}

    playing = None  # [sound, start sample, duck dB]

    def close_music(at, mode="stop"):
        nonlocal playing
        if not playing:
            return
        x, i0, dk = playing
        playing = None
        k = int(at * SR) - i0
        if k <= 0:
            return
        part = x[:k].copy()
        if mode == "tapestop":
            part = np.concatenate([part, tapestop(x[k:])]) if k < len(x) - 1 else part
        else:
            f = min(len(part), int((0.03 if mode == "cut" else 0.8) * SR))
            part[len(part) - f:] *= np.linspace(1, 0, f)[:, None]
        seg = np.zeros((n, 4), np.float32)
        place(seg, part, i0 / SR)
        music[:] += seg[:, :2] * duck_gain(duck, dk) + seg[:, 2:] * duck_gain(duck_voc, VOC_DUCK_DB)

    for sh in shots:
        for ev in sh["events"]:
            at = sh["start"] + ev.get("t", 0.0)
            if "sfx" in ev:
                f, g = sound["sfx"][ev["sfx"]][:2]
                x = read(pr, f)
                w = np.interp(np.arange(len(x)) / SR, [0, SFX_HIT, SFX_HIT + 0.1], [1, 1, 0]).astype(np.float32)[:, None]
                place(sfx, x * w, at, g)
                place(sfx_tail, x * (1 - w), at, g)
            elif "amb" in ev and ev["amb"] != "stop":
                f, g, *o = sound["amb"][ev["amb"]]
                stops = [s2["start"] + e2.get("t", 0) for s2 in shots if s2["scene"] == sh["scene"]
                         for e2 in s2["events"] if e2.get("amb") == "stop"]
                end = min([scene_end[sh["scene"]]] + [s for s in stops if s > at])
                x = read(pr, f)
                k = int((end - at) * SR)
                x = np.tile(x, (k // len(x) + 1, 1))[:k]
                fi, fo = min(k, SR), min(k, int(0.4 * SR))
                x[:fi] *= np.linspace(0, 1, fi)[:, None]
                x[k - fo:] *= np.linspace(1, 0, fo)[:, None]
                seg = np.zeros_like(amb)
                place(seg, x, at, g)
                amb += seg * duck_gain(duck, (o[0] if o else {}).get("duck", 3))
            elif "music" in ev:
                if ev["music"] in ("stop", "tapestop", "cut"):
                    close_music(at, ev["music"])
                    continue
                close_music(at)
                name, _, offs = ev["music"].partition(":")
                f, g, *o = sound["music"][name]
                o = o[0] if o else {}
                x = read(pr, f) * 10 ** (g / 20)
                if o.get("speaker"):
                    x = through_ffmpeg(pr, x, "highpass=f=280,lowpass=f=5500,volume=3dB,asoftclip=type=tanh,volume=-3dB,"
                                              "aecho=0.8:0.5:18:0.25")
                v = read(pr, o["voc"]) * 10 ** (g / 20) if o.get("voc") else np.zeros_like(x)
                v = np.pad(v, ((0, max(0, len(x) - len(v))), (0, 0)))[: len(x)]
                x = np.concatenate([x, v], 1)
                x, start = (x[int(float(offs) * SR):], at) if offs else (x, at - o.get("hit", 0.0))
                if o.get("loop"):
                    x = np.tile(x, (int((total - start) * SR / len(x)) + 1, 1))
                fi = max(1, int(o.get("fade_in", 0.02) * SR))
                x[:fi] *= np.linspace(0, 1, fi)[:, None]
                playing = [x, int(round(start * SR)), o.get("duck", 6)]
    close_music(total)
    sfx += sfx_tail * duck_gain(duck, SFX_TAIL_DUCK_DB)

    # where a quiet line would drown in music and ambience, they go further down only for the length of that line
    bed, ramp = np.ones(n, np.float32), int(0.25 * SR)
    for ln in (x for sh in shots for x in sh["lines"]):
        i, j = int(ln["start"] * SR), int((ln["start"] + ln["dur"]) * SR)
        if j - i < int(0.3 * SR):
            continue
        over = 10 * np.log10((np.mean(voice[i:j] ** 2) + 1e-12) / (np.mean((music[i:j] + amb[i:j]) ** 2) + 1e-12))
        need = MIN_SPEECH_DB + (3.0 if ln["dur"] < 1.2 else 0.0)
        if over < need:
            g = 10 ** (-min(12.0, need - over) / 20)
            lo, hi = max(0, i - ramp), min(n, j + ramp)
            curve = np.interp(np.arange(lo, hi), [i - ramp, i, j, j + ramp], [1, g, g, 1])
            bed[lo:hi] = np.minimum(bed[lo:hi], curve)
    music *= bed[:, None]
    amb *= bed[:, None]

    m = int((total + 0.5) * SR)
    mix = (voice + music + amb + sfx)[:m]
    meter = pyln.Meter(SR)
    out, raw = pr.build / f"mix_{tag}.wav", pr.build / "_tmp_mix.wav"
    level = meter.integrated_loudness(mix)
    if not math.isfinite(level):
        die("the mix is silent: no lines, music or sounds in these scenes")
    mix = mix * 10 ** ((TARGET_LUFS - level) / 20)
    for _ in range(3):  # the limiter works at 192 kHz (true peaks) and takes some loudness away: repeat with more gain
        sf.write(raw, mix, SR, subtype="FLOAT")
        ff("-i", raw, "-af", f"aresample=192000,alimiter=limit=0.75:attack=3:release=60:level=disabled,aresample={SR}",
           "-ar", SR, "-c:a", "pcm_s16le", out)
        got = meter.integrated_loudness(sf.read(out, dtype="float32")[0])
        if abs(got - TARGET_LUFS) <= 0.3:
            break
        mix = mix * 10 ** ((TARGET_LUFS - got) / 20)
    raw.unlink()
    for part, arr in (("voice", voice), ("bed", music + amb)):
        sf.write(pr.build / f"stem_{tag}_{part}.wav", arr[:m], SR, subtype="FLOAT")
    have = [x["have"] for sh in shots for x in sh["lines"]]
    print(f"mix: {rel(out)}, {total:.1f} s, {got:.1f} LUFS, real voices {sum(have)} of {len(have)}")
    return out


def srt(pr: Project, only=None):
    shots, _, tag = timeline(pr, only)
    cues = [(ln["start"], ln["dur"], ln["text"]) for sh in shots for ln in sh["lines"]]

    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    out = []
    for k, (t0, d, text) in enumerate(cues):
        t1 = max(t0 + d + 0.3, t0 + 1.0)
        if k + 1 < len(cues):
            t1 = max(min(t1, cues[k + 1][0] - 0.04), t0 + 0.3)
        out.append(f"{k + 1}\n{ts(t0)} --> {ts(t1)}\n{text}\n")
    f = pr.build / f"subs_{tag}.srt"
    f.write_text("\n".join(out), "utf-8")
    print(f"subtitles: {rel(f)}, {len(out)}")
    return f


def ffmpeg_log(*args):
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stderr


def check(pr: Project, only=None, whisper_model=None):
    need_ffmpeg()
    shots, total, tag = timeline(pr, only)
    f = pr.build / f"mix_{tag}.wav"
    if not f.exists():
        die(f"no {rel(f)}: run 'build.py audio' first")
    log = ffmpeg_log("-i", f, "-af", "ebur128=peak=true", "-f", "null", "-")
    summary = log[log.rfind("Summary:"):]
    num = lambda k: float(re.search(k + r":\s+(-?[\d.]+)", summary).group(1))  # noqa: E731
    x, _ = sf.read(f, dtype="float32", always_2d=True)
    v, _ = sf.read(pr.build / f"stem_{tag}_voice.wav", dtype="float32", always_2d=True)
    b, _ = sf.read(pr.build / f"stem_{tag}_bed.wav", dtype="float32", always_2d=True)
    over = []
    for ln in (y for sh in shots for y in sh["lines"]):
        i, j = int(ln["start"] * SR), int((ln["start"] + ln["dur"]) * SR)
        over.append(10 * math.log10((float(np.mean(v[i:j] ** 2)) + 1e-12) / (float(np.mean(b[i:j] ** 2)) + 1e-12)))
    rep = {"length_s": round(total, 2), "lufs": num("I"), "true_peak_dbfs": num("Peak"),
           "clipped_samples": int((np.abs(x) >= 0.999).sum()),
           "speech_over_bed_db_min": round(min(over), 1) if over else None,
           "silences_over_2s": len(re.findall("silence_end", ffmpeg_log("-i", f, "-af", "silencedetect=noise=-50dB:d=2.0",
                                                                       "-f", "null", "-")))}
    if whisper_model:  # every line is cut out of the finished mix: on a long file with music Whisper invents words
        import whisper

        from voices import cer, words_of
        model, bad = whisper.load_model(whisper_model, device="cpu"), []
        for ln in (y for sh in shots for y in sh["lines"] if y["have"]):
            seg = x[max(0, int((ln["start"] - 0.25) * SR)): int((ln["start"] + ln["dur"] + 0.35) * SR)].mean(1)
            seg = np.interp(np.arange(0, len(seg), SR / 16000), np.arange(len(seg)), seg).astype(np.float32)
            heard = model.transcribe(seg, language=pr.lang, fp16=False, temperature=0.0,
                                     condition_on_previous_text=False)["text"].strip()
            if cer(words_of(heard), words_of(ln["text"])) > 0.15:
                bad.append({"line": ln["name"], "text": ln["text"], "heard": heard})
        rep["lines_heard_wrong"] = bad
    write_json(pr.build / f"check_{tag}.json", rep)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--whisper"]
    if len(a) < 2 or a[0] not in ("timeline", "audio", "srt", "check"):
        sys.exit(__doc__)
    project, scenes = Project(a[1]), a[2:] or None
    if a[0] == "timeline":
        made, length, _ = timeline(project, scenes)
        print(f"shots {len(made)}, length {length:.1f} s ({length / 60:.1f} min)")
    elif a[0] == "check":
        check(project, scenes, "large-v3-turbo" if "--whisper" in sys.argv else None)
    else:
        {"audio": audio, "srt": srt}[a[0]](project, scenes)
