"""Simple sounds made by formulas (no network, no GPU, no licences): interface beeps, knocks, wind, a soft theme.

  python tools/sfx_synth.py            list of names
  python tools/sfx_synth.py out_dir    save all of them as wav files

In project.json a sound "synth:<name>" is taken from here; any other value is a path to your own wav/flac/ogg/mp3 file.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 48000


def t(d):
    return np.arange(int(d * SR)) / SR


def env(x, a=0.005, r=0.05):
    n, na, nr = len(x), int(a * SR), int(r * SR)
    e = np.ones(n)
    e[:na] = np.linspace(0, 1, na)
    e[n - nr:] *= np.linspace(1, 0, nr)
    return x * e


def tone(f, d, a=0.005, r=0.05, harm=0.0):
    return env(np.sin(2 * np.pi * f * t(d)) + harm * np.sin(4 * np.pi * f * t(d)), a, r)


def bell(f, d):
    tt = t(d)
    x = sum(w * np.sin(2 * np.pi * f * k * tt) * np.exp(-tt * (3 + 2 * k)) for k, w in ((1, 1), (2.76, 0.4), (5.4, 0.2)))
    return env(x, 0.002, 0.05)


def noise(d, seed=3):
    return np.random.default_rng(seed).standard_normal(int(d * SR))


def lowpass(x, fc):
    """Smooth spectral low-pass; the result also loops without a click."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(X / (1 + (f / fc) ** 4), len(x))


def sweep(f0, f1, d):
    f = f0 * (f1 / f0) ** (t(d) / d)
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def cat(*xs, gap=0.0):
    return np.concatenate([y for x in xs for y in (x, np.zeros(int(gap * SR)))])


def thump(f=110, d=0.18):
    return np.exp(-t(d) * 38) * np.sin(2 * np.pi * np.cumsum(np.linspace(f * 1.8, f, int(d * SR))) / SR) + \
        0.25 * np.exp(-t(d) * 120) * lowpass(noise(d), 2500)


def hum():
    d = 8.0  # whole numbers of periods in 8 s: loops without a seam
    x = sum(w * np.sin(2 * np.pi * f * t(d)) for f, w in ((55, 0.5), (82.5, 0.25), (110, 0.18), (165.25, 0.06)))
    return x * (1 + 0.12 * np.sin(2 * np.pi * 0.25 * t(d))) + 0.9 * lowpass(noise(d), 300)


def storm():
    """12 s of wind and rain, loops."""
    d = 12.0
    gusts = 0.6 + 0.4 * np.sin(2 * np.pi * t(d) / 6) * np.sin(2 * np.pi * t(d) / 4)
    wind, rain = lowpass(noise(d, 5), 350), noise(d, 6) - lowpass(noise(d, 6), 2500)
    return wind / wind.std() * gusts + 0.12 * rain / rain.std()


def theme():
    """16 s of slow soft chords, loops."""
    chords = ((220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (130.81, 196.0, 329.63), (196.0, 246.94, 293.66))
    out = []
    for ch in chords:
        tt = t(4.0)
        pad = sum(np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt) + 0.5 * np.sin(np.pi * f * tt) for f in ch)
        pad = env(pad, 0.6, 0.9) * 0.25
        for k, f in enumerate((ch[0], ch[2], ch[1], ch[2])):
            b = bell(f * 2, 1.0) * 0.5
            i = int(k * SR)
            pad[i:i + len(b)] += b
        out.append(pad)
    return np.concatenate(out)


SOUNDS = {
    "beep": lambda: tone(1000, 0.18, r=0.03, harm=0.2),
    "error": lambda: cat(tone(420, 0.16, harm=0.4), tone(300, 0.26, harm=0.4), gap=0.06),
    "chime": lambda: cat(bell(988, 0.22), bell(1319, 0.22), bell(1760, 0.8)),
    "alarm": lambda: np.concatenate([tone(880 if i % 2 == 0 else 660, 0.25, harm=0.3) for i in range(8)]),
    "whoosh": lambda: env(lowpass(noise(0.6), 1800) * np.hanning(int(0.6 * SR)), 0.01, 0.1),
    "radio": lambda: cat(tone(1200, 0.09, r=0.01), tone(1600, 0.12, r=0.02)),
    "pop": lambda: np.exp(-t(0.12) * 60) * np.sin(2 * np.pi * np.cumsum(np.linspace(900, 250, int(0.12 * SR))) / SR),
    "knock": lambda: cat(thump(), thump(), thump(100), gap=0.1),
    "hatch": lambda: cat(env(lowpass(noise(0.7), 3500) * np.linspace(1, 0.2, int(0.7 * SR)), 0.02, 0.2), thump(70, 0.4)),
    "crunch": lambda: cat(*[env(lowpass(noise(0.05, s), 5000) * np.exp(-t(0.05) * 50), 0.001, 0.01) for s in range(7)], gap=0.03),
    "ring": lambda: cat(env(np.sin(2 * np.pi * 425 * t(1.0)), 0.02, 0.05), np.zeros(int(1.2 * SR)),
                        env(np.sin(2 * np.pi * 425 * t(1.0)), 0.02, 0.05)),
    "hit": lambda: np.exp(-t(2.5) * 1.6) * (np.sin(2 * np.pi * 48 * t(2.5)) + 0.4 * np.sin(2 * np.pi * 96 * t(2.5))) +
    0.3 * np.exp(-t(2.5) * 9) * lowpass(noise(2.5), 1500),
    "hum": hum,
    "storm": storm,
    "theme": theme,
}


@lru_cache(None)
def make(name: str):
    """Stereo float32, 48 kHz, peak -3 dBFS."""
    if name not in SOUNDS:
        raise KeyError(f"no synthetic sound '{name}' (known: {', '.join(SOUNDS)})")
    x = SOUNDS[name]()
    x = x / (np.abs(x).max() + 1e-9) * 10 ** (-3 / 20)
    return np.stack([x, x], 1).astype(np.float32)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(", ".join(SOUNDS))
    else:
        import soundfile as sf
        out = Path(sys.argv[1])
        out.mkdir(parents=True, exist_ok=True)
        for n in SOUNDS:
            sf.write(out / f"{n}.wav", make(n), SR)
        print(f"{len(SOUNDS)} files in {out}")
