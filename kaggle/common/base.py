# Shared base of every Kaggle job: step log, result protection, time accounting.
# If a part of the job fails, finished files and result.json are still saved.
import json, os, platform, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path

_RESULT_LOCK = threading.Lock()
T0 = time.time()
WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
SCRATCH = Path("/kaggle/tmp") if os.access("/kaggle", os.W_OK) else Path("/tmp/scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(SCRATCH / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Less memory fragmentation: big models barely fit a T4 (14.5 GB). Must be set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RESULT = {"status": "running", "steps": [], "data": {}}


def save_result():
    with _RESULT_LOCK:  # steps may run in parallel threads
        RESULT["seconds"] = round(time.time() - T0, 1)
        tmp = WORK / "result.json.tmp"
        tmp.write_text(json.dumps(RESULT, ensure_ascii=False, indent=1, default=str), "utf-8")
        tmp.replace(WORK / "result.json")


def log(*parts):
    print(f"[{time.time() - T0:7.1f}s]", *parts, flush=True)


def sh(cmd, timeout=1800, check=False, env=None):
    """Shell command: returns (exit code, output)."""
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=timeout, env=env)
    out = (res.stdout or "") + (res.stderr or "")
    if check and res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {cmd}\n{out[-3000:]}")
    return res.returncode, out


def run_logged(cmd, log_path, timeout, env=None, cwd=None):
    """Long command: output goes straight to a file (survives a crash). On timeout the whole process group is
    stopped, so nothing is left holding the GPU. Returns the exit code, or None on timeout."""
    import signal as _signal
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=fh, stderr=subprocess.STDOUT,
                                env=env, cwd=cwd, start_new_session=True)
        try:
            return proc.wait(timeout=max(1.0, timeout))
        except subprocess.TimeoutExpired:
            log(f"time is up ({timeout:.0f} s), stopping: {str(cmd)[:200]}")
            return None
        finally:
            if proc.poll() is None:
                for sig in (_signal.SIGTERM, _signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
                        proc.wait(timeout=20)
                        break
                    except ProcessLookupError:
                        break
                    except subprocess.TimeoutExpired:
                        continue


def write_json(path, obj):
    """JSON through a temporary file: no half-written file if the job is stopped."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), "utf-8")
    os.replace(tmp, path)


class step:
    """with step("name"): ... - time and error of the step go to result.json.
    required=False: the error is recorded, but the job continues."""

    def __init__(self, name, required=True):
        self.name, self.required = name, required

    def __enter__(self):
        self.t = time.time()
        self.info = {"name": self.name, "status": "running"}
        RESULT["steps"].append(self.info)
        save_result()
        log(">>", self.name)
        return self.info

    def __exit__(self, etype, exc, tb):
        self.info["seconds"] = round(time.time() - self.t, 1)
        if etype is None:
            self.info["status"] = "ok"
            log("<<", self.name, f"ok {self.info['seconds']}s")
        else:
            self.info["status"] = "error"
            self.info["error"] = "".join(traceback.format_exception(etype, exc, tb))[-4000:]
            log("!!", self.name, "ERROR:", repr(exc)[:500])
        save_result()
        fatal = etype is not None and (self.required or not issubclass(etype, Exception))
        return not fatal


def find_input(name):
    """Find a file by name under /kaggle/input: the mount path differs between Kaggle versions."""
    hits = sorted(INPUT.rglob(name)) if INPUT.exists() else []
    if not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return hits[0]


def run_job(main):
    """Run the job. Any error is recorded and the script still exits with code 0:
    otherwise Kaggle may not keep the output files."""
    try:
        main()
        bad = [s["name"] for s in RESULT["steps"] if s["status"] != "ok"]
        problems = RESULT["data"].get("problems") or []
        RESULT["status"] = "partial" if bad or problems else "ok"
        RESULT["failed_steps"] = bad
    except BaseException as exc:  # noqa: BLE001 - the result must be saved whatever happens
        RESULT["status"] = "error"
        RESULT["error"] = "".join(traceback.format_exception(exc))[-6000:]
        log("JOB ERROR:", repr(exc)[:500])
    finally:
        save_result()
        log("JOB", RESULT["status"], f"{RESULT['seconds']}s")
