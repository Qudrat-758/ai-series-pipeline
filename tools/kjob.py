"""Run jobs on Kaggle from your computer: send -> wait -> download the result -> log the GPU time.

  python tools/kjob.py quota                                       GPU hours left this week
  python tools/kjob.py dataset <name> -m "what changed"            upload kaggle/data/<name>/ (always private)
  python tools/kjob.py run  <job> --project demo --max-hours 1     send the job and wait for the result
  python tools/kjob.py wait <job> --project demo                   re-attach to a job that is already running
  python tools/kjob.py status | ledger                             what is running now | history
  python tools/kjob.py build <job> --project demo                  only assemble the script (offline check)

A job is kaggle/jobs/<job>/job.json (settings) + job.py (code). "{project}" in job.json is replaced with the project
name. The line "# @include common/xxx.py" in job.py is replaced with that file: Kaggle accepts one code file only.

Queue: do NOT cancel and re-send a job that is waiting - it goes to the end of the queue. After 2 hours in the queue
this program exits with code 3; the job stays on Kaggle, and "wait" picks it up later.

Safety: jobs and datasets are always private; every job has a hard time limit; more than SAFE_HOURS GPU hours at once
needs --allow-long; the script refuses to send code or data that contains a Kaggle key.
Your key is read from .env (see .env.example) and passed only to the official "kaggle" program.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from common import DATA, KAGGLE_DIR, RESULTS, Project, load_env

JOBS = KAGGLE_DIR / "jobs"
BUILD = KAGGLE_DIR / "build"
LEDGER = KAGGLE_DIR / "ledger.jsonl"
STATE = KAGGLE_DIR / "state.json"

SAFE_HOURS = 6.0             # more GPU hours at once - only with --allow-long
SESSION_LIMIT_HOURS = 12.0   # Kaggle limit for one session
GPU_SHAPE = "NvidiaTeslaT4"  # on Kaggle this means two T4 cards at once; one hour costs one hour of quota
DONE = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
DATASET_STATES = ("ready", "pending", "running", "queued", "error", "failed", "deleted")
QUEUED_LIKE = {"QUEUED", "NEW_SCRIPT"}  # not started yet: no quota is spent
QUEUE_LIMIT_HOURS = 30.0
QUEUE_NOTIFY_MIN = 120.0
EXIT_LONG_QUEUE = 3
FORBIDDEN = {"kaggle.json": "Kaggle key", "kaggle_key": "Kaggle key", "kaggle_api_token": "Kaggle key",
             "kgat_": "Kaggle key", "ngrok": "tunnel", "cloudflared": "tunnel", "localtunnel": "tunnel"}


class JobError(RuntimeError):
    """An error with a message for a human."""


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def say(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def kaggle_cmd() -> list[str]:
    exe = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle")
    if not exe:
        raise JobError("the 'kaggle' program is not installed: pip install -r requirements.txt")
    return [exe]


def kaggle(*args: str, check: bool = True, timeout: int = 900) -> str:
    env = {**load_env(), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1"}
    res = subprocess.run([*kaggle_cmd(), *args], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", env=env, timeout=timeout)
    out = (res.stdout or "") + (res.stderr or "")
    if check and res.returncode != 0:
        raise JobError(f"'kaggle {' '.join(args[:2])}' failed:\n{out.strip()[-1500:]}")
    return out


def kaggle_retry(*args: str, tries: int = 5, pause: float = 20.0) -> str:
    """For commands that are safe to repeat (status, download): the network blinks sometimes."""
    for attempt in range(1, tries + 1):
        try:
            return kaggle(*args)
        except (JobError, subprocess.TimeoutExpired) as exc:
            if attempt == tries or "401" in str(exc) or "not installed" in str(exc):
                raise
            say(f"connection problem ({attempt}/{tries}), retry in {pause:.0f} s: {str(exc).splitlines()[-1][:160]}")
            time.sleep(pause)
    raise AssertionError("unreachable")


def username() -> str:
    match = re.search(r"username:\s*(\S+)", kaggle_retry("config", "view", tries=2))
    if not match or match.group(1) in {"None", "null"}:
        raise JobError("Kaggle does not see your account. Put your own key into .env (see .env.example).")
    return match.group(1)


def gpu_quota() -> dict:
    out = kaggle_retry("quota", "--format", "json", tries=2)
    start = out.find("[")
    if start < 0:
        raise JobError(f"cannot read the quota:\n{out[-500:]}")
    rows, _ = json.JSONDecoder().raw_decode(out[start:])
    for row in rows:
        if row.get("resource") == "GPU":
            hours = {k: float(str(row[k]).rstrip("h")) for k in ("used", "remaining", "total")}
            return {**hours, "refresh_at": row.get("refreshAt") or row.get("refresh_at")}
    raise JobError("no GPU quota in the answer: is the phone number of your Kaggle account verified?")


def load_state() -> dict:
    return json.loads(STATE.read_text("utf-8")) if STATE.exists() else {}


def save_state(state: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(STATE)


def append_ledger(record: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def expand_includes(text: str, seen: tuple[Path, ...] = ()) -> str:
    out = []
    for line in text.splitlines():
        match = re.match(r"\s*#\s*@include\s+(\S+)\s*$", line)
        if not match:
            out.append(line)
            continue
        path = (KAGGLE_DIR / match.group(1)).resolve()
        if KAGGLE_DIR.resolve() not in path.parents:
            raise JobError(f"@include outside the kaggle folder: {path}")
        if path in seen:
            raise JobError(f"circular @include: {path}")
        out.append(f"# --- {match.group(1)} ---")
        out.append(expand_includes(path.read_text("utf-8"), (*seen, path)))
    return "\n".join(out) + "\n"


def forbidden(text: str) -> list[str]:
    scan = "\n".join(line.split("#", 1)[0] for line in text.splitlines()).lower()
    return sorted({why for word, why in FORBIDDEN.items() if word in scan})


def job_key(project: str, job: str) -> str:
    return f"{project}-{job}"


def build(project: str, job: str, user: str, max_hours: float = 0.0) -> tuple[Path, dict, str]:
    src = JOBS / job
    if not (src / "job.json").exists() or not (src / "job.py").exists():
        known = ", ".join(sorted(p.name for p in JOBS.iterdir() if p.is_dir()))
        raise JobError(f"no job '{job}' (available: {known})")
    cfg = json.loads((src / "job.json").read_text("utf-8").replace("{project}", project))
    title = cfg["title"]
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not title.isascii() or not 5 <= len(title) <= 50:
        raise JobError("job title: 5-50 characters, latin letters, digits, spaces and '-'")

    code = expand_includes((src / "job.py").read_text("utf-8"))
    if max_hours:  # the script must know its limit to stop in time and save the results
        code = f"JOB_MAX_SECONDS = {int(max_hours * 3600)}\n" + code
    if forbidden(code):
        raise JobError(f"forbidden content in the job code: {', '.join(forbidden(code))}")
    compile(code, f"{job}/job.py", "exec")

    gpu = bool(cfg.get("gpu", False))
    meta = {
        "id": f"{user}/{slug}", "title": title, "code_file": "script.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true" if gpu else "false",
        "enable_tpu": "false", "enable_internet": "true" if cfg.get("internet", True) else "false",
        "machine_shape": GPU_SHAPE if gpu else "",
        "dataset_sources": [d if "/" in d else f"{user}/{d}" for d in cfg.get("datasets", [])],
        "kernel_sources": [], "competition_sources": [], "model_sources": [],
    }
    dst = BUILD / job_key(project, job)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "script.py").write_text(code, "utf-8", newline="\n")
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=True, indent=2), "utf-8")
    return dst, cfg, meta["id"]


def kernel_status(ref: str) -> tuple[str, str]:
    out = kaggle_retry("kernels", "status", ref)
    match = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', out)
    if not match:
        raise JobError(f"unexpected status answer:\n{out[-500:]}")
    message = re.search(r'Failure message: "(.*)"', out, re.S)
    return match.group(1).upper(), message.group(1).strip() if message else ""


def dataset_status(ref: str) -> str:
    out = kaggle("datasets", "status", ref, check=False)
    if re.search(r"\b40[34]\b", out):  # Kaggle answers 403 for a dataset that does not exist
        return "not found"
    for word in DATASET_STATES:
        if re.search(rf"\b{word}\b", out, re.I):
            return word
    return out.strip().splitlines()[-1][:200] if out.strip() else "unknown"


def run(project: str, job: str, max_hours: float, allow_long: bool, wait_slot_hours: float) -> int:
    key = job_key(project, job)
    if key in load_state():
        raise JobError(f"{key} is already running. Use: python tools/kjob.py wait {job} --project {project}")
    if not 0 < max_hours <= SESSION_LIMIT_HOURS:
        raise JobError(f"--max-hours must be between 0 and {SESSION_LIMIT_HOURS:.0f}")
    folder, cfg, ref = build(project, job, username(), max_hours)
    gpu = bool(cfg.get("gpu", False))

    for source in json.loads((folder / "kernel-metadata.json").read_text("utf-8"))["dataset_sources"]:
        status = dataset_status(source)
        if status != "ready":
            raise JobError(f"dataset {source} is not ready ({status}). Nothing was sent, no GPU time was spent.\n"
                           f"Upload it first: python tools/kjob.py dataset {source.split('/')[1]}")

    quota = gpu_quota() if gpu else None
    if gpu:
        hours = max_hours + sum(v["max_hours"] for v in load_state().values() if v.get("gpu"))
        if hours > SAFE_HOURS and not allow_long:
            raise JobError(f"this is up to {hours:.1f} GPU hours at once (with running jobs); add --allow-long if you mean it")
        if hours > quota["remaining"]:
            raise JobError(f"not enough quota: up to {hours:.2f} h needed, {quota['remaining']:.2f} h left")
        say(f"GPU quota: used {quota['used']:.2f} h, left {quota['remaining']:.2f} h")

    args = ["kernels", "push", "-p", str(folder), "-t", str(int(max_hours * 3600))]
    if gpu:
        args += ["--accelerator", GPU_SHAPE]
    deadline = time.time() + wait_slot_hours * 3600
    while True:
        out = kaggle(*args, check=False)
        pushed = re.search(r"Kernel version (\d+) successfully pushed", out)
        if pushed:
            break
        if "batch GPU session count" in out and time.time() < deadline:
            say("both GPU slots of the account are busy (queued jobs count too). Retry in 5 minutes")
            time.sleep(300)
            continue
        raise JobError(f"Kaggle did not accept the job:\n{out.strip()[-1500:]}")
    say(f"sent: {ref}, version {pushed.group(1)}, limit {max_hours:g} h, private")
    if "not valid" in out:
        say("WARNING, Kaggle did not attach some sources:\n" + out.strip())
    state = load_state()
    state[key] = {"ref": ref, "version": int(pushed.group(1)), "gpu": gpu, "max_hours": max_hours,
                  "pushed_at": now(), "pushed_ts": time.time(), "used_before": quota["used"] if quota else None}
    save_state(state)
    return wait(project, job)


def update_state(key: str, **fields) -> None:
    state = load_state()
    if key in state:
        state[key].update(fields)
        save_state(state)


def wait(project: str, job: str) -> int:
    key = job_key(project, job)
    again = f"python tools/kjob.py wait {job} --project {project}"
    last, last_print = "", 0.0
    while True:
        info = load_state().get(key)
        if info is None:
            raise JobError(f"no running job {key}")
        ref, version = info["ref"], info["version"]
        status, message = kernel_status(f"{ref}/{version}")
        minutes = (time.time() - info["pushed_ts"]) / 60
        if status not in QUEUED_LIKE and status not in DONE and not info.get("started_ts"):
            info["started_ts"] = time.time()  # the queue costs nothing: the limit counts from the real start
            update_state(key, started_ts=info["started_ts"])
        if status != last or time.time() - last_print > 600:
            say(f"{key} v{version}: {status}, {minutes:.1f} min since it was sent")
            last, last_print = status, time.time()
        if status in DONE:
            break
        if status in QUEUED_LIKE and not info.get("started_ts"):
            if minutes >= QUEUE_NOTIFY_MIN and not info.get("long_queue_reported"):
                update_state(key, long_queue_reported=now())
                say(f"{key} has been in the Kaggle queue for {minutes:.0f} min. Do not cancel it. Wait again later: {again}")
                return EXIT_LONG_QUEUE
            if minutes > QUEUE_LIMIT_HOURS * 60:
                raise JobError(f"{key}: more than {QUEUE_LIMIT_HOURS:.0f} h in the queue. Not cancelled; re-attach: {again}")
        if info.get("started_ts") and time.time() > info["started_ts"] + info["max_hours"] * 3600 + 1800:
            raise JobError(f"{key}: {status} for longer than expected. Page: https://www.kaggle.com/code/{ref} ; re-attach: {again}")
        time.sleep(20 if minutes < 10 else 45)

    out_dir = RESULTS / key / f"v{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    download_error = ""
    try:  # without -o: a retry after a broken connection downloads only the missing files
        kaggle_retry("kernels", "output", f"{ref}/{version}", "-p", str(out_dir), "-q", "--page-size", "200")
    except (JobError, subprocess.TimeoutExpired) as exc:
        download_error = str(exc)[-400:]
        say(f"could not download the result: {download_error}")
    result = {}
    if (out_dir / "result.json").exists():
        try:
            result = json.loads((out_dir / "result.json").read_text("utf-8"))
        except json.JSONDecodeError as exc:
            download_error = download_error or f"result.json is damaged: {exc}"
    record = {"time": now(), "job": key, "version": version, "gpu": info["gpu"], "kaggle_status": status,
              "job_status": result.get("status"),
              "script_min": round(result["seconds"] / 60, 1) if result.get("seconds") else None,
              "wall_min": round((time.time() - info["pushed_ts"]) / 60, 1),
              "failure": message or None, "download_error": download_error or None}
    append_ledger(record)
    if download_error:
        say(f"The job stays in the list; download again: {again}")
        return 1
    state = load_state()
    state.pop(key, None)
    save_state(state)
    say(f"finished: {status} / {result.get('status')}, result in {out_dir}")
    ok = status == "COMPLETE" and result.get("status") == "ok"
    if not ok:
        say("the job did NOT finish cleanly: look into result.json and logs/ in the result folder")
    return 0 if ok else 1


def dataset(name: str, message: str) -> int:
    """Create or update a PRIVATE dataset from kaggle/data/<name>/ (flat folder)."""
    folder = DATA / name
    files = [p for p in folder.iterdir() if p.name != "dataset-metadata.json"] if folder.exists() else []
    if not files:
        raise JobError(f"kaggle/data/{name} is empty: prepare it first (tools/images.py, tools/voices.py)")
    for path in files:
        if path.is_dir():
            raise JobError(f"sub-folders are not supported: {path}")
        if not path.name.isascii() or " " in path.name:
            raise JobError(f"file names: latin letters only, no spaces: {path.name}")
        if path.name.lower() in {"kaggle.json", "access_token", ".env"}:
            raise JobError("there is a key in the data folder. Upload refused.")
        if path.suffix == ".json" and forbidden(path.read_text("utf-8")):
            raise JobError(f"forbidden content in {path.name}: {', '.join(forbidden(path.read_text('utf-8')))}")
    ref = f"{username()}/{name}"
    meta = {"title": name, "id": ref, "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, ensure_ascii=True, indent=2), "utf-8")
    before = dataset_status(ref)  # not from "datasets list": it shows only the first 20 datasets
    if before != "not found" and before not in DATASET_STATES:
        raise JobError(f"cannot check the dataset {ref}: {before}")
    exists = before != "not found"
    size = sum(p.stat().st_size for p in files) / 1e6
    say(f"{'updating' if exists else 'creating'} private dataset {ref}: {len(files)} files, {size:.1f} MB")
    if exists:
        out = kaggle("datasets", "version", "-p", str(folder), "-m", message)
    else:
        out = kaggle("datasets", "create", "-p", str(folder))  # private unless --public is given
    if re.search(r"error|fail", out, re.I):
        raise JobError(f"Kaggle reported an error:\n{out.strip()[-1000:]}")
    time.sleep(15)  # right after the upload the status may still describe the previous version
    for _ in range(80):
        status = dataset_status(ref)
        if status == "ready":
            say("dataset is ready")
            return 0
        if status in {"error", "failed", "deleted"}:
            raise JobError(f"dataset was not processed: {status}")
        time.sleep(15)
    raise JobError("the dataset takes too long to process")


def show_status() -> int:
    state = load_state()
    if not state:
        print("no jobs on Kaggle")
    for key, info in state.items():
        status, message = kernel_status(f"{info['ref']}/{info['version']}")
        print(f"{key} v{info['version']}  {status}  sent {(time.time() - info['pushed_ts']) / 60:.0f} min ago, "
              f"limit {info['max_hours']:g} h {message[:200]}")
    return 0


def show_ledger() -> int:
    rows = [json.loads(x) for x in LEDGER.read_text("utf-8").splitlines() if x.strip()] if LEDGER.exists() else []
    for r in rows:
        print(f"{r['time'][:16]} | {r['job']} v{r['version']} | {'GPU' if r['gpu'] else 'CPU'} | "
              f"{r['script_min']} min | {r['kaggle_status']}/{r['job_status']}")
    total = sum(r["script_min"] or 0 for r in rows if r["gpu"])
    print(f"GPU time by script: {total / 60:.2f} h (exact number: python tools/kjob.py quota)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("quota", "ledger", "status"):
        sub.add_parser(name)
    for name in ("run", "wait", "build"):
        p = sub.add_parser(name)
        p.add_argument("job")
        p.add_argument("--project", required=True)
        if name == "run":
            p.add_argument("--max-hours", type=float, required=True)
            p.add_argument("--allow-long", action="store_true", help=f"allow more than {SAFE_HOURS:.0f} GPU hours at once")
            p.add_argument("--wait-slot", type=float, default=0.0, metavar="HOURS",
                           help="if both GPU slots are busy, wait for a free one up to N hours")
    p = sub.add_parser("dataset")
    p.add_argument("name")
    p.add_argument("-m", "--message", default="update")
    args = parser.parse_args()
    for folder in (BUILD, RESULTS, DATA):
        folder.mkdir(parents=True, exist_ok=True)
    try:
        if args.cmd == "quota":
            print(json.dumps(gpu_quota(), indent=2))
            return 0
        if args.cmd == "status":
            return show_status()
        if args.cmd == "ledger":
            return show_ledger()
        if args.cmd == "dataset":
            return dataset(args.name, args.message)
        Project(args.project)  # checks the name and the folder
        if args.cmd == "build":
            folder, _, ref = build(args.project, args.job, "your-kaggle-name", 1.0)
            print(f"ok: {folder}")
            return 0
        if args.cmd == "run":
            return run(args.project, args.job, args.max_hours, args.allow_long, args.wait_slot)
        return wait(args.project, args.job)
    except JobError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
