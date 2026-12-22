"""Look for keys, personal data and media files before you publish your copy of the repository.

  python tools/check_secrets.py                      files that git would publish + the whole git history
  python tools/check_secrets.py --words words.txt    also look for your own words (names, nicknames), one per line

Keep words.txt outside the repository. A word is found at the beginning of other words too ("ann" finds "Anna",
but not "planned"). Exit code 1 if something was found. Found values are shown shortened.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".mp4", ".mov", ".mkv", ".webm", ".wav", ".mp3", ".ogg", ".oga",
         ".m4a", ".flac", ".pdf", ".docx", ".zip", ".7z", ".rar", ".onnx", ".pth", ".safetensors", ".npy", ".db", ".sqlite"}
RULES = {
    "key or token": r"\b(?:gh[pousr]_|github_pat_|hf_|(?i:kgat_)|sk-|xox[abprs]-|AKIA|AIza)[A-Za-z0-9_\-]{12,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "bearer token": r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}",
    "value of a secret": r"(?i)(?:api_?key|token|secret|passw(?:or)?d|_key)[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-./+]{16,}",
    "e-mail": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+\.[A-Za-z]{2,}",
    "phone": r"(?<![\w.])\+\d[\d\-() ]{8,}\d",
    "user folder": r"(?i)(?:[a-z]:[\\/]+users[\\/]+|/home/|/Users/)(?!<|you\b|user\b|name\b)[\w.\-]+",
    "messenger link": r"(?i)\b(?:t\.me|wa\.me|vk\.com)/\w+",
    "long random string": r"(?<![\w/])(?=[A-Za-z0-9+/_\-]*\d)(?=[A-Za-z0-9+/_\-]*[a-z])(?=[A-Za-z0-9+/_\-]*[A-Z])[A-Za-z0-9+/_\-]{32,}",
    "long hex string": r"(?i)\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{32,}\b",
}
# Public values that look like secrets. Add yours only if you are sure.
PUBLIC = {
    "0f8a12e8a651062fdee9c33a894bdccd3a8513f1",  # version (commit) of fish-speech in kaggle/jobs/voice_fish/job.py
    "depth-anything/Depth-Anything-V2-Small-hf",  # model name in tools/motion.py
}


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "-c", "core.quotepath=off", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def scan(text: str, rules: dict):
    for n, line in enumerate(text.splitlines(), 1):
        for name, rule in rules.items():
            for m in re.finditer(rule, line):
                if m.group(0) not in PUBLIC and not m.group(0).lower().startswith("noreply@"):
                    yield n, name, m.group(0)


def main() -> int:
    rules = dict(RULES)
    if "--words" in sys.argv:
        words = Path(sys.argv[sys.argv.index("--words") + 1]).read_text("utf-8-sig").splitlines()
        words = [re.escape(w.strip()) for w in words if w.strip()]
        rules["your word"] = r"(?i)(?<![^\W_])(?:" + "|".join(words) + ")"
    files = [f for f in git("ls-files", "--cached", "--others", "--exclude-standard").splitlines() if f]
    if not files:
        print("no files: is this a git repository?")
        return 2
    found = 0

    def report(where, name, value):
        nonlocal found
        found += 1
        print(f"  {where}: {name}: {value if name == 'your word' or len(value) < 14 else value[:10] + '...'}")

    for f in files:
        p = ROOT / f
        if p.suffix.lower() in MEDIA:
            report(f, "media or binary file", p.name)
            continue
        if p.name == ".env" or p.name.lower() in {"kaggle.json", "access_token"}:
            report(f, "file with a key", p.name)
        for name, rule in rules.items():
            if name == "your word" and re.search(rule, f):
                report(f, name, f)
        for n, name, value in scan(p.read_text("utf-8", "replace"), rules):
            report(f"{f}:{n}", name, value)
    print(f"files checked: {len(files)}")

    commits = git("rev-list", "--all").split()
    if commits:
        old = {x.split(" ", 1)[1] for x in git("rev-list", "--all", "--objects").splitlines() if " " in x}
        for f in sorted(x for x in old if Path(x).suffix.lower() in MEDIA or Path(x).name in {".env", "kaggle.json"}):
            report(f"git history: {f}", "media or key file", Path(f).name)
        added = "\n".join(x[1:] for x in git("log", "--all", "-p", "--no-color", "--format=").splitlines()
                          if x.startswith("+") and not x.startswith("+++"))
        messages = git("log", "--all", "--format=%B")
        in_history = {(name, value) for _, name, value in scan(added + "\n" + messages, rules)}
        for name, value in sorted(in_history):
            report("git history", name, value)
        for who in sorted(set(git("log", "--all", "--format=%an <%ae>%n%cn <%ce>").splitlines())):
            print(f"  commit author visible to everyone: {who}")
    print(f"commits checked: {len(commits)}")
    print("NOTHING FOUND" if not found else f"FOUND: {found}. Look at every line above before publishing.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
