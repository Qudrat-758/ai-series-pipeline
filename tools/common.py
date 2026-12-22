"""Shared helpers: paths, project settings, .env, fonts, images, ffmpeg."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECTS = ROOT / "projects"      # your series
EXAMPLES = ROOT / "examples"      # the demo
OUTPUT = ROOT / "output"
KAGGLE_DIR = ROOT / "kaggle"
DATA = KAGGLE_DIR / "data"        # datasets prepared for upload (git-ignored)
RESULTS = KAGGLE_DIR / "results"  # downloaded job results (git-ignored)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        if default is not None:
            return default
        die(f"file not found: {rel(path)}")
    try:
        return json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError as exc:
        die(f"{rel(path)} is not valid JSON: {exc}")


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)


def rel(path) -> str:
    """Path for messages: relative to the repository when possible."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


class Project:
    """projects/<name> (or examples/<name>): project.json + script/*.txt -> everything generated goes to output/<name>/."""

    def __init__(self, name: str):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,24}", name):
            die("project name: 2-25 characters, lowercase latin letters, digits and '-'")
        self.name = name
        self.dir = next((d / name for d in (PROJECTS, EXAMPLES) if (d / name).exists()), PROJECTS / name)
        self.out = OUTPUT / name
        if not self.dir.exists():
            known = ", ".join(sorted(p.parent.name for d in (PROJECTS, EXAMPLES) for p in d.glob("*/project.json"))) or "-"
            die(f"no project folder projects/{name} (available: {known})")
        self.cfg = read_json(self.dir / "project.json")
        self.lang = self.cfg.get("language") or "en"
        self.chars = self.cfg.get("characters", {})
        self.overrides = read_json(self.dir / "overrides.json", {})
        self.panels = self.out / "img" / "panels"
        self.cards = self.out / "img" / "cards"
        self.voice = self.out / "voice"
        self.build = self.out / "build"

    def path(self, value: str) -> Path:
        """A file named in project.json: relative to the repository root."""
        p = Path(value)
        return p if p.is_absolute() else ROOT / p


def latest_result(project: str, job: str) -> Path:
    """Newest downloaded result folder of a job (kaggle/results/<project>-<job>/v<N>)."""
    base = RESULTS / f"{project}-{job}"
    runs = sorted((p for p in base.glob("v*") if p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    if not runs:
        die(f"no downloaded result in {rel(base)}: run 'python tools/kjob.py run {job} --project {project} ...' first")
    return runs[-1]


def load_env() -> dict:
    """Environment for the Kaggle CLI: the process environment plus .env (values are never printed)."""
    env = dict(os.environ)
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text("utf-8-sig").splitlines():
            m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
            if m and not line.lstrip().startswith("#"):
                value = m.group(2).strip("'\"")
                if value:
                    env[m.group(1)] = value
    return env


# ---------- fonts ----------
_FONTS = {
    "title": ["georgiab.ttf", "Georgia Bold.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf", "NotoSerif-Bold.ttf"],
    "text": ["georgia.ttf", "Georgia.ttf", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf", "NotoSerif-Regular.ttf"],
    "italic": ["georgiai.ttf", "Georgia Italic.ttf", "DejaVuSerif-Italic.ttf", "LiberationSerif-Italic.ttf",
               "NotoSerif-Italic.ttf", "DejaVuSerif.ttf"],
    "bold": ["impact.ttf", "Impact.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf"],
    "mono": ["consolab.ttf", "Courier New Bold.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf"],
}


@lru_cache(None)
def _font_file(kind: str) -> str | None:
    own = load_env().get("FONT_FILE")
    if own and Path(own).exists():
        return own
    dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", Path("/System/Library/Fonts/Supplemental"),
            Path("/Library/Fonts"), Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
    for name in _FONTS[kind]:
        for d in dirs:
            if (d / name).exists():
                return str(d / name)
            if d.is_dir() and d.parts[:2] == ("/", "usr"):  # Linux keeps fonts in sub-folders
                hit = next(d.rglob(name), None)
                if hit:
                    return str(hit)
    return None


def font(kind: str, size: int):
    from PIL import ImageFont
    f = _font_file(kind)
    if f:
        return ImageFont.truetype(f, size)
    print("note: no system font found, using the built-in one (latin only); set FONT_FILE in .env")
    return ImageFont.load_default(size)


# ---------- images (cv2 cannot open non-ascii Windows paths directly) ----------
def imread(path):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        die(f"cannot read image {rel(path)}")
    return img


# ---------- ffmpeg ----------
def need_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        die("ffmpeg not found. Install it and make sure 'ffmpeg -version' works (see README)")


@lru_cache(None)
def has_filter(name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    return re.search(rf"\s{re.escape(name)}\s", out) is not None


def ff(*args) -> None:
    res = subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    if res.returncode != 0:
        die(f"ffmpeg failed:\n{res.stderr.strip()[-1500:]}")
