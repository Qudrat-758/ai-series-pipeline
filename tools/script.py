"""Storyboard: projects/<name>/script/*.txt -> output/<name>/shots.json

  python tools/script.py plan  demo      parse the storyboard, prepare the text for the voices
  python tools/script.py stats demo      number of shots and lines, estimated length

Scene file format (lines starting with # are comments):
  == S01 Title | place: kitchen | time: night
  SHOT 0101 2.5 medium | nora, bolt | <what is in the picture, in English> | push
    nora [tired, dry] Who ate the last biscuit?       line: character [voice directions] text
    bolt_radio [cheerful] Not me!                      _radio, _phone - voice from a device, _vo - behind a wall
    ~ 0.6                                             pause in seconds at this place
    SFX beep@0.4 knock@1.2                            sound@seconds from the start of the shot
    AMB storm | MUSIC theme@0.5 | MUSIC stop@2     ambience until the end of the scene, music
SHOT: id, shortest length in seconds, framing | characters in the picture (or -) | description | camera
The description may start with captions drawn over the picture (they do not go to the image model):
  CAP[narrator box at the top]:  CAPLOW[the same at the bottom]:  SCREEN[text on a screen]:  NAME[Name — who it is]:
PLACE[name from project.json -> locations, or your own words]: - this shot happens elsewhere, not in the
place of the scene. PLACE[]: - no place and no time of day are added.
The description may also be a card: TITLE: small line / Big line     CREDITS (rows come from project.json)     framing "black" - black frame
Shot length = max(number after the id, lead-in + lines + pauses + tail).
CAPITALS: the whole line in capitals = shouting; single words in capitals = louder words.
"""
from __future__ import annotations

import re
import sys

from common import Project, die, rel, write_json

LEAD, GAP, TAIL = 0.3, 0.4, 0.8  # silence before the first line, between lines, after the last one
MODES = ("_phone", "_vo", "_radio")
CAPTION = re.compile(r"^(NAME|CAPLOW|CAP|SCREEN|PLACE)\[([^\]]*)\]:?\s*")
DRAWN = ("title", "black", "credits")  # shots without a generated picture


def is_drawn(sh) -> bool:
    return sh["framing"] in DRAWN or sh["cam"] in DRAWN or sh["prompt"].startswith(("TITLE", "CREDITS"))


def split_captions(prompt):
    """[(kind, text), ...], description without captions."""
    caps = []
    while True:
        m = CAPTION.match(prompt)
        if not m:
            return caps, prompt
        caps.append((m.group(1), m.group(2).strip()))
        prompt = prompt[m.end():]


def parse(pr: Project):
    files = sorted((pr.dir / "script").glob("*.txt"))
    if not files:
        die(f"the storyboard is empty: put s01.txt into {rel(pr.dir / 'script')}/ (see README.md in that folder)")
    scenes, shots, cur, sc = [], [], None, None
    for f in files:
        for n, raw in enumerate(f.read_text("utf-8-sig").splitlines(), 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            where = f"{f.name}:{n}"
            if s.startswith("=="):
                head, *kv = [p.strip() for p in s[2:].split("|")]
                sid, _, title = head.partition(" ")
                if any(":" not in p for p in kv):
                    die(f"{where}: after the scene title write 'place: ...' and 'time: ...'")
                sc = {"id": sid, "title": title, **{k.strip(): v.strip() for k, v in (p.split(":", 1) for p in kv)}}
                scenes.append(sc)
                cur = None
                continue
            if s.startswith("SHOT"):
                if sc is None:
                    die(f"{where}: SHOT before the first scene line '== S01 ...'")
                parts = [p.strip() for p in s[4:].split("|")]
                head = parts[0].split()
                if len(parts) != 4 or len(head) != 3 or not re.fullmatch(r"\d+(\.\d+)?", head[1]):
                    die(f"{where}: expected 'SHOT <id> <seconds> <framing> | characters | description | camera'")
                chars = [] if parts[1] in ("-", "") else [c.strip() for c in parts[1].split(",")]
                for c in chars:
                    if c not in pr.chars:
                        die(f"{where}: character '{c}' is not described in project.json")
                cur = {"id": head[0], "scene": sc["id"], "min": float(head[1]), "framing": head[2], "chars": chars,
                       "prompt": parts[2], "cam": parts[3], "events": []}
                if any(x["id"] == cur["id"] for x in shots):
                    die(f"{where}: shot id {cur['id']} is used twice")
                for kind, text in split_captions(parts[2])[0]:
                    if kind in ("CAP", "CAPLOW", "SCREEN"):  # enough time to read: about 14 characters per second
                        cur["min"] = max(cur["min"], round(1.2 + len(text) / 14, 1))
                shots.append(cur)
                continue
            if cur is None:
                die(f"{where}: this line must come after a SHOT line")
            if s.startswith("~"):
                cur["events"].append({"pause": float(s[1:])})
            elif s.startswith(("SFX ", "AMB ", "MUSIC ")):
                kind, rest = s.split(" ", 1)
                for tok in rest.split():
                    name, _, t = tok.partition("@")
                    known = pr.cfg.get("sound", {}).get(kind.lower(), {})
                    if name.split(":")[0] not in {*known, "stop", "cut", "tapestop"}:
                        die(f"{where}: {kind} '{name}' is not listed in project.json -> sound -> {kind.lower()}")
                    cur["events"].append({kind.lower(): name, "t": float(t) if t else 0.0})
            else:
                m = re.match(r"([a-z][a-z0-9_]*)\s*(?:\[([^\]]*)\])?\s*(.+)$", s)
                if not m:
                    die(f"{where}: cannot understand the line: {s}")
                who, tags, text = m.groups()
                mode = "plain"
                for suf in MODES:
                    if who.endswith(suf) and who not in pr.chars:
                        who, mode = who[: -len(suf)], suf[1:]
                if who not in pr.chars:
                    die(f"{where}: '{who}' speaks, but is not described in project.json")
                k = sum("who" in e for e in cur["events"]) + 1
                cur["events"].append({"who": who, "mode": mode, "tags": tags or "", "text": text.strip(),
                                      "name": f"{cur['id']}_{k}"})
    return scenes, shots


def caps_info(text):
    """(is the whole line shouted, [words to make louder])"""
    letters = [c for c in text if c.isalpha()]
    shout = len(letters) >= 3 and sum(c.isupper() for c in letters) / len(letters) > 0.7
    words = [w for w in re.findall(r"[^\W\d_]{2,}", text) if w.isupper()]
    return shout, [] if shout else words


def voice_text(text, stress=None):
    """Text for the voice model: no words in capitals (they spoil the delivery), optional stress marks."""
    t = re.sub(r"[^\W\d_]{2,}", lambda m: m.group(0).lower() if m.group(0).isupper() else m.group(0), text)
    t = t[:1].upper() + t[1:]
    t = re.sub(r"([.!?]\s+)([^\W\d_])", lambda m: m.group(1) + m.group(2).upper(), t)
    return stress(t) if stress else t


def russian_stress():
    """RUAccent puts '+' before the stressed vowel; the voice model reads U+0301 after it."""
    try:
        from ruaccent import RUAccent
    except ImportError:
        print("note: 'ruaccent' is not installed, no stress marks (pip install ruaccent)")
        return None
    acc = RUAccent()
    acc.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)
    vowels = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"

    def mark(t):
        out = []
        for tok in re.split(r"(\s+)", acc.process_all(t)):
            if "+" in tok and sum(c in vowels for c in tok) >= 2 and "ё" not in tok.lower():
                tok = re.sub(rf"\+([{vowels}])", "\\1\u0301", tok)
            out.append(tok.replace("+", ""))
        return "".join(out)
    return mark


def plan(pr: Project, stress: bool = False):
    """Parse everything and write shots.json. stress=True - add Russian stress marks (slow, needs ruaccent)."""
    scenes, shots = parse(pr)
    mark = russian_stress() if stress and pr.lang == "ru" else None
    fixes = pr.cfg.get("voice_text", {})  # manual text for the voice model: {"0102_1": "text"}
    for sh in shots:
        for ev in sh["events"]:
            if "who" in ev:
                ev["shout"], ev["accent"] = caps_info(ev["text"])
                if ev["shout"] and not re.search("shout|scream|yell", ev["tags"]):
                    ev["tags"] = ", ".join(x for x in (ev["tags"], "shouting") if x)
                ev["voice_text"] = fixes.get(ev["name"]) or voice_text(ev["text"], mark)
    write_json(pr.out / "shots.json", {"scenes": scenes, "shots": shots})
    return scenes, shots


def line_estimate(text) -> float:
    return 0.42 * len(text.split()) + 0.3


def stats(pr: Project):
    scenes, shots = parse(pr)
    lines = [e for s in shots for e in s["events"] if "who" in e]
    sec = 0.0
    for s in shots:
        talk = [line_estimate(e["text"]) + GAP for e in s["events"] if "who" in e]
        pauses = sum(e.get("pause", 0) for e in s["events"])
        sec += max(s["min"], LEAD + sum(talk) - GAP + pauses + TAIL if talk else 0)
    print(f"scenes {len(scenes)}, shots {len(shots)} (pictures to generate: {sum(not is_drawn(s) for s in shots)}), "
          f"lines {len(lines)}, about {sec:.0f} s = {sec / 60:.1f} min")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("plan", "stats"):
        sys.exit(__doc__)
    project = Project(sys.argv[2])
    if sys.argv[1] == "stats":
        stats(project)
    else:
        _, made = plan(project)
        print(f"shots.json: {len(made)} shots")
