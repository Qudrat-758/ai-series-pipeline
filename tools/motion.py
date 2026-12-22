"""Moving pictures without a video model: parallax by a depth map + camera move + effects -> 1280x720, 24 fps.

  python tools/motion.py depth demo [0102 ...]    depth maps (optional: pip install -r requirements-depth.txt)
  python tools/motion.py video demo [S01 ...]     video of the scenes by build/timeline_all.json
  python tools/motion.py join  demo [S01 ...]     scenes + mix -> output/<project>/<project>.mp4

Picture of a shot: output/<project>/img/panels/<id>.png; while there is none, a grey card with the description is shown.
Camera (last field of the SHOT line): hold none push push_slow push_fast pull pan_r pan_l tilt_up tilt_down shake whip
flash flicker spin | title black. Without a depth map the camera moves over a flat picture.
"""
from __future__ import annotations

import math
import subprocess
import sys

import numpy as np

from common import ROOT, Project, die, ff, font, imread, need_ffmpeg, read_json, rel
from script import split_captions

W, H, FPS = 1280, 720, 24
GOLD, CREAM = (240, 200, 120), (245, 236, 220)
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"  # Apache 2.0

# start (cx, cy, zoom), end (cx, cy, zoom), parallax (share of the width), growth of the near plane.
# The zoom stays below 1.18: a 1344x768 picture then still covers the screen without visible blur.
CAM = {
    "hold": ((0.5, 0.5, 1.03), (0.5, 0.5, 1.06), 0.010, 0.02),
    "none": ((0.5, 0.5, 1.0), (0.5, 0.5, 1.0), 0.0, 0.0),
    "push": ((0.5, 0.5, 1.03), (0.5, 0.48, 1.14), 0.012, 0.06),
    "push_slow": ((0.5, 0.5, 1.02), (0.5, 0.49, 1.08), 0.010, 0.04),
    "push_fast": ((0.5, 0.5, 1.0), (0.5, 0.47, 1.18), 0.0, 0.08),
    "pull": ((0.5, 0.48, 1.14), (0.5, 0.5, 1.03), 0.012, -0.05),
    "pan_r": ((0.43, 0.5, 1.16), (0.57, 0.5, 1.16), 0.030, 0.0),
    "pan_l": ((0.57, 0.5, 1.16), (0.43, 0.5, 1.16), -0.030, 0.0),
    "tilt_up": ((0.5, 0.60, 1.16), (0.5, 0.40, 1.16), 0.0, 0.03),
    "tilt_down": ((0.5, 0.40, 1.16), (0.5, 0.60, 1.16), 0.0, 0.03),
    "shake": ((0.5, 0.5, 1.10), (0.5, 0.5, 1.13), 0.0, 0.02),
    "whip": ((0.5, 0.5, 1.06), (0.5, 0.5, 1.09), 0.0, 0.02),
    "flash": ((0.5, 0.5, 1.03), (0.5, 0.5, 1.12), 0.0, 0.05),
    "flicker": ((0.5, 0.5, 1.04), (0.5, 0.5, 1.08), 0.008, 0.02),
    "spin": ((0.5, 0.5, 1.06), (0.5, 0.5, 1.18), 0.0, 0.0),
}


def depth(pr: Project, ids):
    try:
        import cv2
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError:
        die("depth maps need extra packages: pip install -r requirements-depth.txt")
    local = ROOT / "models" / "depth"
    src = str(local) if local.exists() else DEPTH_MODEL
    proc, model = AutoImageProcessor.from_pretrained(src), AutoModelForDepthEstimation.from_pretrained(src).eval()
    dst = pr.out / "img" / "depth"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(pr.panels.glob("*.png")):
        out = dst / f"{p.stem}.npy"
        if (ids and p.stem not in ids) or (out.exists() and out.stat().st_mtime > p.stat().st_mtime):
            continue
        img = imread(p)
        with torch.no_grad():
            d = model(**proc(images=img[:, :, ::-1].copy(), return_tensors="pt")).predicted_depth[0].numpy()
        d = cv2.resize(d, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        d = (d - d.min()) / max(1e-6, d.max() - d.min())  # 1 = near
        np.save(out, cv2.GaussianBlur(d.astype(np.float32), (0, 0), 3).astype(np.float16))  # soft edges: fewer tears
        n += 1
        print("depth", p.stem, flush=True)
    print("depth maps made:", n)


# ---------- drawn cards and captions ----------
def bgr(im):
    return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()


def rgba(fr):
    from PIL import Image
    return Image.fromarray(fr[:, :, ::-1].copy()).convert("RGBA")


def wrap(dr, text, f, width):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if cur and dr.textlength(t, font=f) > width:
            out.append(cur)
            cur = w
        else:
            cur = t
    return out + ([cur] if cur else [])


def fit(dr, text, kind, size, width):
    f = font(kind, size)
    while dr.textlength(text, font=f) > width and size > 24:
        size -= 4
        f = font(kind, size)
    return f, size


def placeholder(sh):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1344, 768), (52, 56, 64))
    dr = ImageDraw.Draw(im)
    dr.text((150, 150), f"SHOT {sh['id']}   {sh['framing']}   {', '.join(sh['chars']) or '-'}", font=font("bold", 40), fill=GOLD)
    y = 240
    for ln in wrap(dr, split_captions(sh["prompt"])[1], font("text", 32), 1040):
        dr.text((150, y), ln, font=font("text", 32), fill=(214, 216, 220))
        y += 46
    dr.text((150, 600), "no picture yet", font=font("italic", 26), fill=(140, 146, 156))
    return bgr(im)


def title_card(text):
    """TITLE: small line / Big line"""
    from PIL import Image, ImageDraw, ImageFilter
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.clip(1 - np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 1.6, 0, 1) ** 2
    im = Image.fromarray(np.stack([10 + 8 * glow, 6 + 22 * glow, 8 + 40 * glow], -1).astype(np.uint8)).convert("RGBA")
    dr = ImageDraw.Draw(im)
    parts = [p.strip() for p in text.split(" / ") if p.strip()]
    rows = [(p, *fit(dr, p, "title", 92 if i == len(parts) - 1 else 46, W * 0.86),
             GOLD if i == len(parts) - 1 else CREAM) for i, p in enumerate(parts)]
    y0 = (H - sum(s * 1.3 for _, _, s, _ in rows)) / 2
    shadow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    for layer, dx, dy in ((shadow, 4, 5), (None, 0, 0)):
        if layer is None:
            im = Image.alpha_composite(im, shadow.filter(ImageFilter.GaussianBlur(6)))
        d2, y = ImageDraw.Draw(layer or im), y0
        for s, f, size, col in rows:
            d2.text(((W - dr.textlength(s, font=f)) / 2 + dx, y + dy), s, font=f, fill=(0, 0, 0, 200) if layer else col)
            y += size * 1.3
    return bgr(im)


def credits_strip(rows):
    """A tall picture that scrolls up. Rows: [["big", text], ["head", text], ["row", text], ["gap", ""]]."""
    from PIL import Image, ImageDraw
    st = {"big": ("title", 64, GOLD, 1.9), "mid": ("title", 40, CREAM, 1.6), "head": ("bold", 34, (215, 160, 70), 1.5),
          "row": ("text", 34, (230, 228, 222), 1.35), "gap": ("text", 34, CREAM, 1.6)}
    im = Image.new("RGB", (W, int(sum(st[k][1] * st[k][3] for k, _ in rows)) + 2 * H), (6, 6, 10))
    dr, y = ImageDraw.Draw(im), H
    for k, text in rows:
        kind, size, col, lh = st[k]
        if text:
            f, _ = fit(dr, text, kind, size, W * 0.88)
            dr.text(((W - dr.textlength(text, font=f)) / 2, y), text, font=f, fill=col)
        y += int(size * lh)
    return bgr(im)


def caption_layer(kind, text):
    """Transparent layer with a caption, drawn once per shot."""
    from PIL import Image, ImageDraw, ImageFilter
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    if kind == "NAME":
        name, _, sub = (x.strip() for x in text.partition("—"))
        f1, f2 = font("bold", 54), font("italic", 30)
        w = max(dr.textlength(name, font=f1), dr.textlength(sub, font=f2)) + 70
        dr.rectangle((60, H - 190, 60 + w, H - 62), fill=(8, 8, 14, 170))
        dr.rectangle((60, H - 190, 68, H - 62), fill=(215, 160, 70, 255))
        dr.text((90, H - 182), name, font=f1, fill=CREAM)
        dr.text((92, H - 112), sub, font=f2, fill=(225, 190, 130))
    elif kind in ("CAP", "CAPLOW"):
        f = font("italic", 38)
        lines = wrap(dr, text, f, W * 0.74)
        bw, bh = max(dr.textlength(x, font=f) for x in lines) + 64, 50 * len(lines) + 36
        x0, y0 = (W - bw) / 2, 34 if kind == "CAP" else H - bh - 40
        dr.rectangle((x0, y0, x0 + bw, y0 + bh), fill=(12, 10, 8, 190))
        dr.rectangle((x0, y0, x0 + bw, y0 + 4), fill=(215, 160, 70, 255))
        for k, ln in enumerate(lines):
            dr.text(((W - dr.textlength(ln, font=f)) / 2, y0 + 18 + k * 50), ln, font=f, fill=CREAM)
    else:  # SCREEN: glowing text of a display
        f = font("mono", 50)
        lines = wrap(dr, text, f, W * 0.8)
        y0 = (H - 64 * len(lines)) / 2
        for k, ln in enumerate(lines):
            dr.text(((W - dr.textlength(ln, font=f)) / 2, y0 + k * 64), ln, font=f, fill=(120, 255, 200))
        back = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(back).rectangle((0, y0 - 30, W, y0 + 64 * len(lines) + 24), fill=(0, 8, 6, 150))
        ov = Image.alpha_composite(Image.alpha_composite(back, ov.filter(ImageFilter.GaussianBlur(9))), ov)
    a = np.asarray(ov).astype(np.float32)
    return a[:, :, 2::-1].copy(), a[:, :, 3:] / 255


def ease(t):
    return t * t * (3 - 2 * t)


class Shot:
    def __init__(self, pr: Project, sh):
        self.sh = sh
        self.cam = sh["cam"] if sh["cam"] in CAM else "hold"
        caps, prompt = split_captions(sh["prompt"])
        self.kind = "title" if sh["cam"] == "title" or prompt.startswith("TITLE") else \
            "credits" if sh["framing"] == "credits" or prompt.startswith("CREDITS") else \
            "black" if "black" in (sh["cam"], sh["framing"]) else "img"
        self.caps = [caption_layer(kind, text) for kind, text in caps if kind != "PLACE"]
        if self.kind == "credits":
            self.strip = credits_strip(pr.cfg.get("credits") or [["big", pr.cfg.get("title") or pr.name]])
        elif self.kind == "title":
            self.card = title_card(prompt.split(":", 1)[-1].strip())
        elif self.kind == "img":
            import cv2
            p = pr.panels / f"{sh['id']}.png"
            img = imread(p) if p.exists() else placeholder(sh)
            self.img = img.astype(np.float32)
            dp = pr.out / "img" / "depth" / f"{sh['id']}.npy"
            d = np.load(dp).astype(np.float32) if p.exists() and dp.exists() else np.full(img.shape[:2], 0.5, np.float32)
            if d.shape != img.shape[:2]:
                d = cv2.resize(d, (img.shape[1], img.shape[0]))
            self.d = d - float(np.median(d))
            self.rng = np.random.default_rng(sum(map(ord, sh["id"])))
            self.u, self.v = np.meshgrid(np.arange(W, dtype=np.float32) - W / 2, np.arange(H, dtype=np.float32) - H / 2)

    def picture(self, i, n, vig):
        import cv2
        t_lin, sec = i / max(1, n - 1), i / FPS
        c0, c1, px, pz = CAM[self.cam]
        t = 1 - (1 - min(1.0, t_lin / 0.35)) ** 3 if self.cam == "push_fast" else ease(t_lin)
        cx, cy, z = [a + (b - a) * t for a, b in zip(c0, c1)]
        ih, iw = self.img.shape[:2]
        sc = min(iw / W, ih / H) / z
        ox = oy = rot = 0.0
        if self.cam == "shake":
            amp = 0.022 * math.exp(-2.2 * t_lin) + 0.004
            ox, oy = self.rng.normal(0, amp, 2)
            rot = self.rng.normal(0, 0.6) * amp * 40
        if self.cam == "whip" and t_lin < 0.12:
            ox = (1 - t_lin / 0.12) ** 2 * -0.25
        if self.cam == "spin":
            rot = 10 * ease(t_lin)
        u, v = self.u, self.v
        if rot:
            a = math.radians(rot)
            u, v = u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a)
        bx, by = (cx + ox) * iw, (cy + oy) * ih
        xs, ys = (bx + u * sc).astype(np.float32), (by + v * sc).astype(np.float32)
        if px or pz:
            dd = cv2.remap(self.d, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            k = 1.0 / (1.0 + pz * t * dd)
            xs = (bx + u * sc * k - px * (t - 0.5) * dd * iw).astype(np.float32)
            ys = (by + v * sc * k).astype(np.float32)
        fr = cv2.remap(self.img, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if self.cam == "whip" and t_lin < 0.12:
            fr = cv2.blur(fr, (int(60 * (1 - t_lin / 0.12)) * 2 + 1, 1))
        if self.cam == "flash" and sec < 0.4:
            fr = fr * (sec / 0.4) + 255 * (1 - sec / 0.4)
        if self.cam == "flicker":
            fr = fr * (0.35 + 0.65 * (math.sin(sec * 23) > -0.2) * (0.8 + 0.2 * math.sin(sec * 61)))
        return fr * vig

    def frame(self, i, n, vig):
        if self.kind == "credits":  # scrolls up, the last 3 seconds stand still
            stop = self.strip.shape[0] - H - H // 2
            y = int(min(stop, stop * i / max(1, n - 1 - 3 * FPS)))
            fr = self.strip[y:y + H].astype(np.float32) * min(1.0, (n - 1 - i) / 24)
        elif self.kind == "title":
            fr = self.card.astype(np.float32) * (max(0.0, min(1.0, i / 8, (n - 1 - i) / 8)) if n > 16 else 1.0)
        elif self.kind == "black":
            fr = np.zeros((H, W, 3), np.float32)
        else:
            fr = self.picture(i, n, vig)
        a = min(1.0, max(0.0, (i / FPS - 0.25) / 0.3)) * min(1.0, (n - i) / 8)
        for color, alpha in self.caps:
            fr = fr * (1 - alpha * a) + color * alpha * a
        return np.clip(fr, 0, 255).astype(np.uint8)


def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    return (1 - 0.22 * np.clip(r - 0.55, 0, 1) ** 1.5)[:, :, None].astype(np.float32)


def video(pr: Project, scenes, tag="all"):
    need_ffmpeg()
    vd, vig, by_scene = pr.out / "video", vignette(), {}
    vd.mkdir(parents=True, exist_ok=True)
    for sh in read_json(pr.build / f"timeline_{tag}.json")["shots"]:
        by_scene.setdefault(sh["scene"], []).append(sh)
    for sc, shots in by_scene.items():
        if scenes and sc not in scenes:
            continue
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                                "-pix_fmt", "yuv420p", str(vd / f"{sc}.mp4")], stdin=subprocess.PIPE)
        total = 0
        for sh in shots:  # borders are rounded on the common time scale: sound and picture do not drift apart
            n = round((sh["start"] + sh["dur"]) * FPS) - round(sh["start"] * FPS)
            s = Shot(pr, sh)
            for i in range(n):
                enc.stdin.write(s.frame(i, n, vig).tobytes())
            total += n
        enc.stdin.close()
        if enc.wait() != 0:
            die(f"ffmpeg could not write the video of {sc}")
        print(f"{sc}: {total} frames = {total / FPS:.1f} s", flush=True)


def join(pr: Project, tag="all"):
    vd = pr.out / "video"
    scenes = list(dict.fromkeys(s["scene"] for s in read_json(pr.build / f"timeline_{tag}.json")["shots"]))
    lst = vd / "list.txt"
    lst.write_text("".join(f"file '{s}.mp4'\n" for s in scenes), "utf-8")
    out = pr.out / (f"{pr.name}.mp4" if tag == "all" else f"{pr.name}_{tag}.mp4")
    ff("-f", "concat", "-safe", "0", "-i", lst, "-i", pr.build / f"mix_{tag}.wav", "-map", "0:v", "-map", "1:a",
       "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out)
    print("ready:", rel(out))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("depth", "video", "join"):
        sys.exit(__doc__)
    if a[0] == "depth":
        depth(Project(a[1]), set(a[2:]))
    elif a[0] == "video":
        video(Project(a[1]), set(a[2:]))
    else:
        join(Project(a[1]), "_".join(a[2:]) or "all")
