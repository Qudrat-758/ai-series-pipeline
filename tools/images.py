"""Pictures: character cards and shots, drawn by FLUX.2 klein on Kaggle (job img_klein).

  python tools/images.py cards  demo [nora bolt]     prepare the character cards (several variants of each)
  python tools/images.py frames demo [S01 ...]        prepare the shots that have no picture yet
  python tools/images.py redo   demo 0102 0105 --seeds 2,3,4     prepare new variants of these shots
  python tools/images.py import demo                  copy the downloaded pictures into output/<project>/img/
  python tools/images.py pick   demo nora=2 0103=3    choose a card variant or a shot variant
  python tools/images.py sheet  demo                  contact sheets for a quick look: output/<project>/img/sheets/

"cards", "frames" and "redo" only fill the folder kaggle/data/<project>-img-in. Then:
  python tools/kjob.py dataset <project>-img-in
  python tools/kjob.py run img_klein --project <project> --max-hours 1

A card is the reference picture that keeps the character the same in every shot. It is drawn from the text in
project.json ("card") or from your own picture ("card_image" - only with the consent of the person in it).
Fine tuning of single shots - projects/<name>/overrides.json:
  {"0105": {"seed": 7, "prompt_add": "...", "prompt": "<whole new description>", "chars": ["nora"], "reuse": "0102"}}
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from common import DATA, Project, die, font, latest_result, read_json, rel, write_json
from script import is_drawn, plan, split_captions

STYLE = ("Semi-realistic digital painting for a cinematic graphic novel: realistic proportions and anatomy, painterly "
         "brush texture, thin subtle dark outlines, warm amber key light, deep blue shadows, rim light, high detail, "
         "no text, no speech bubbles.")
FRAMING = {"cu": "Close-up shot", "cu_low": "Low-angle close-up", "medium": "Medium shot", "wide": "Wide shot",
           "low": "Low-angle shot", "insert": "Insert close-up shot", "two": "Two-shot"}
W, H = 1344, 768
EXTRAS = r"\b(crowd|people|men|women|soldiers?|guards?|passengers?|workers?|children|team)\b"


def dataset_dir(pr: Project) -> Path:
    d = DATA / f"{pr.name}-img-in"
    d.mkdir(parents=True, exist_ok=True)
    for p in d.iterdir():  # only files prepared by this program live here
        if p.is_file():
            p.unlink()
    return d


def finish(pr: Project, d: Path, items: list) -> None:
    if not items:
        print("nothing to draw: everything is ready")
        return
    write_json(d / "plan.json", {"items": items})
    print(f"{rel(d)}: {len(items)} pictures to draw. Next:\n"
          f"  python tools/kjob.py dataset {d.name}\n"
          f"  python tools/kjob.py run img_klein --project {pr.name} --max-hours 1")


def cards(pr: Project, only):
    d, items = dataset_dir(pr), []
    style = pr.cfg.get("style") or STYLE
    for name, c in pr.chars.items():
        if (only and name not in only) or not (c.get("card") or c.get("card_image")):
            continue
        images = []
        if c.get("card_image"):
            src = pr.path(c["card_image"])
            if not src.exists():
                die(f"{name}: card_image not found: {c['card_image']}")
            shutil.copy2(src, d / f"src_{name}{src.suffix.lower()}")
            images = [f"src_{name}{src.suffix.lower()}"]
        what = c.get("card") or ("Redraw the character from the picture as a painted head-and-shoulders portrait, keep the "
                                 "face, hair and clothes exactly the same.")
        frame = ("Full view of the whole object, plain dark teal studio background, no people." if c.get("object") else
                 "Head-and-shoulders portrait, plain dark teal background, one person only.")
        for seed in c.get("card_seeds", [1, 2, 3]):
            items.append({"name": f"{name}_s{seed}", "seed": seed, "w": 1024, "h": 1024, "images": images,
                          "prompt": f"{what} {frame} {style}"})
    if not items:
        die(f"no character to draw: fill in 'card' or 'card_image' in {rel(pr.dir / 'project.json')}")
    finish(pr, d, items)


def shot_prompt(pr: Project, sh, scene):
    """(prompt, [characters whose cards are attached])"""
    o = pr.overrides.get(sh["id"], {})
    marks, text = split_captions(sh["prompt"])
    text = o.get("prompt") or text
    if o.get("prompt_add"):
        text += " " + o["prompt_add"]
    chars = list(o.get("chars", sh["chars"]))
    if "chars" not in o and sh["framing"] != "insert":  # named in the description = is in the picture: attach the card
        for name, c in pr.chars.items():
            if name not in chars and any(re.search(rf"\b{re.escape(a)}\b(?!'s)", text) for a in c.get("names", []) if a):
                chars.append(name)
    chars = [c for c in chars if (pr.cards / f"{c}.png").exists()]
    if text[-1:] not in ".!?":
        text += "."
    own = [t for kind, t in marks if kind == "PLACE"]  # PLACE[...]: this shot happens elsewhere
    key = own[0] if own else scene.get("place", "")
    place = pr.cfg.get("locations", {}).get(key, key)
    time_ = pr.cfg.get("times", {}).get(scene.get("time", ""), scene.get("time", ""))
    if own and not own[0]:  # PLACE[]: only the description counts
        time_ = ""
    where = ", ".join(x for x in (place, time_) if x)
    setting = f" Setting: {where}." if where else ""
    framing = FRAMING.get(sh["framing"], "Shot")
    style = pr.cfg.get("style") or STYLE
    if not chars:
        return f"{framing}: {text}{setting} {style}", []
    desc = lambda c: o.get("desc", {}).get(c) or pr.chars[c]["desc"]  # noqa: E731
    who = " ".join(f"{desc(c)} - as in Picture {i + 1}." for i, c in enumerate(chars[:3]))
    if len(chars) > 3:
        who += " Also in the scene: " + "; ".join(desc(c) for c in chars[3:]) + "."
    people = [c for c in chars if not pr.chars[c].get("object")]
    solo = ""
    if len(chars) == 1 and people and not re.search(EXTRAS, text, re.I):
        solo = " Exactly one person in the picture, shown only once: no twins, no copies, no mirror doubles."
    elif len(chars) > 1:
        solo = " Each character appears only once in the picture."
    return (f"Create a new 16:9 cinematic graphic novel panel. {who} {framing}: {text}{solo}{setting} "
            f"Plain clothes without logos or emblems. {style}"), chars[:3]


def frames(pr: Project, only, redo=None, seeds=None):
    scenes, shots = plan(pr)
    by_id = {s["id"]: s for s in scenes}
    no_card = sorted(c for sh in shots for c in sh["chars"]
                     if (pr.chars[c].get("card") or pr.chars[c].get("card_image")) and not (pr.cards / f"{c}.png").exists())
    if no_card:
        die(f"no chosen card for: {', '.join(dict.fromkeys(no_card))}. First: images.py cards, import, pick")
    no_desc = sorted({c for sh in shots for c in sh["chars"] if not pr.chars[c].get("desc")})
    if no_desc:
        die(f"fill in 'desc' (appearance) in {rel(pr.dir / 'project.json')} for: {', '.join(no_desc)}")
    d, items, used = dataset_dir(pr), [], set()
    for sh in shots:
        o = pr.overrides.get(sh["id"], {})
        if is_drawn(sh) or o.get("reuse") or (only and sh["scene"] not in only) or (redo and sh["id"] not in redo):
            continue
        if not redo and (pr.panels / f"{sh['id']}.png").exists():
            continue
        prompt, chars = shot_prompt(pr, sh, by_id[sh["scene"]])
        used |= set(chars)
        base = {"w": W, "h": H, "images": [f"card_{c}.png" for c in chars], "prompt": prompt}
        if redo:
            items += [{**base, "name": f"{sh['id']}_s{s}", "seed": s} for s in seeds]
        else:
            items.append({**base, "name": sh["id"], "seed": int(o.get("seed", 1))})
    for c in used:
        shutil.copy2(pr.cards / f"{c}.png", d / f"card_{c}.png")
    finish(pr, d, items)


def import_result(pr: Project, folder=None):
    src = Path(folder) if folder else latest_result(pr.name, "img_klein")
    n = {"cards": 0, "variants": 0, "panels": 0}
    for f in sorted(src.rglob("img/*.png")):
        m = re.fullmatch(r"(.+)_s\d+", f.stem)
        kind = "panels" if not m else "cards" if m.group(1) in pr.chars else "variants"
        dst = {"cards": pr.cards / "variants", "variants": pr.out / "img" / "variants", "panels": pr.panels}[kind]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / f.name)
        n[kind] += 1
    reuse(pr)
    print(f"from {rel(src)}: card variants {n['cards']}, shots {n['panels']}, shot variants {n['variants']}")
    if n["cards"] or n["variants"]:
        print(f"look at the variants (tools/images.py sheet {pr.name}) and choose: python tools/images.py pick {pr.name} name=number")


def reuse(pr: Project):
    for sid, o in pr.overrides.items():
        if o.get("reuse") and (pr.panels / f"{o['reuse']}.png").exists():
            shutil.copy2(pr.panels / f"{o['reuse']}.png", pr.panels / f"{sid}.png")


def pick(pr: Project, pairs):
    for pair in pairs:
        name, _, k = pair.partition("=")
        card = name in pr.chars
        src = (pr.cards / "variants" if card else pr.out / "img" / "variants") / f"{name}_s{k}.png"
        if not src.exists():
            die(f"no variant {rel(src)}")
        dst = (pr.cards if card else pr.panels) / f"{name}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"{name}: variant {k} -> {rel(dst)}")
    reuse(pr)


def sheet(pr: Project):
    from PIL import Image, ImageDraw
    shots = {s["id"]: s for s in read_json(pr.out / "shots.json", {"shots": []})["shots"]}
    dst = pr.out / "img" / "sheets"
    dst.mkdir(parents=True, exist_ok=True)
    w, h, cols, rows, f = 384, 220, 4, 4, font("bold", 15)
    for kind, src in (("cards", pr.cards / "variants"), ("shots", pr.panels), ("variants", pr.out / "img" / "variants")):
        files = sorted(src.glob("*.png"))
        for b in range(0, len(files), cols * rows):
            part = files[b:b + cols * rows]
            im = Image.new("RGB", (w * cols, (h + 20) * ((len(part) + cols - 1) // cols)), "black")
            dr = ImageDraw.Draw(im)
            for i, p in enumerate(part):
                x, y = i % cols * w, i // cols * (h + 20)
                pic = Image.open(p).convert("RGB")
                pic.thumbnail((w, h))
                im.paste(pic, (x, y + 20))
                sh = shots.get(p.stem.split("_")[0], {})
                dr.text((x + 3, y + 1), f"{p.stem} {sh.get('framing', '')} {','.join(sh.get('chars', []))}"[:46], font=f, fill="yellow")
            out = dst / f"{kind}_{b // (cols * rows):02d}.jpg"
            im.save(out, quality=88)
            print(rel(out), len(part))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    cmd, project, rest = a[0], Project(a[1]), a[2:]
    if cmd == "cards":
        cards(project, set(rest))
    elif cmd == "frames":
        frames(project, set(rest))
    elif cmd == "redo":
        sd = [2, 3, 4]
        if "--seeds" in rest:
            i = rest.index("--seeds")
            sd = [int(x) for x in rest[i + 1].split(",")]
            rest = rest[:i] + rest[i + 2:]
        if not rest:
            die("name the shots: images.py redo demo 0102 0105")
        frames(project, set(), redo=set(rest), seeds=sd)
    elif cmd == "import":
        import_result(project, *rest[:1])
    elif cmd == "pick":
        pick(project, rest)
    elif cmd == "sheet":
        sheet(project)
    else:
        sys.exit(__doc__)
