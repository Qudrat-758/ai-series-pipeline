# Voice lines: Fish Audio S2 Pro (fishaudio/s2-pro, Fish Audio Research License: research and NON-COMMERCIAL use) in
# fp16 on two T4 cards, each card has its own model and half of the lines. Then Whisper large-v3-turbo writes down what
# is actually heard: tools/voices.py uses it to choose the best take.
# Own environment: Python 3.12, torch 2.8 (fish-speech does not run on the system Python of Kaggle). Found by trial:
# protobuf >= 6.33 (otherwise the codec does not load), model cache of 4096 positions (32768 does not fit into 15 GB).
# Input: private dataset <project>-voice-in (plan.json + reference voices). Output: out/cand/<line>_t<k>.wav, out/asr_w*.json.
# @include common/base.py

OUT = WORK / "out"
FISH_DIR, FENV = SCRATCH / "fish", SCRATCH / "fenv"
FISH_COMMIT = "0f8a12e8a651062fdee9c33a894bdccd3a8513f1"  # the version this pipeline was used with
DEADLINE = T0 + float(globals().get("JOB_MAX_SECONDS", 3 * 3600)) - 600

FISH_PY = r'''
import json, os, sys, time, inspect
plan = json.load(open(sys.argv[1], encoding="utf-8")); inp = sys.argv[2]; out = sys.argv[3]
wk, nw = int(sys.argv[4]), int(sys.argv[5])
plan["lines"] = sorted(plan["lines"], key=lambda l: -len(l["text"]))[wk::nw]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, "/kaggle/tmp/fish"); os.chdir("/kaggle/tmp/fish")
import torch, soundfile as sf
stats = {"items": [], "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
def save(): open(os.path.join(out, f"fish_stats_w{wk}.json"), "w").write(json.dumps(stats, ensure_ascii=False, indent=1))
def log(*a): print(f"[fish{wk} {time.strftime('%H:%M:%S')}]", *a, flush=True)
if not plan["lines"]:
    log("nothing to do"); save(); sys.exit(0)
from huggingface_hub import snapshot_download
import fish_speech.models.text2semantic.inference as fi
t = time.time()
ck = snapshot_download("fishaudio/s2-pro", local_dir="/kaggle/tmp/s2pro",
                       allow_patterns=["*.json", "*.jinja", "*.safetensors", "codec.pth", "LICENSE.md", "*.model", "*.tiktoken"])
stats["download_s"] = round(time.time() - t, 1); log("downloaded", stats["download_s"])
d = {p.name: p.default for p in fi.main.params}
prec = torch.float16
t = time.time()
rs = d.get("reference_sampling_fallback") if d.get("reference_sampling") else None
kw0 = {"reference_sampling": rs} if "reference_sampling" in inspect.signature(fi.init_model).parameters else {}
model, dec = fi.init_model(ck, "cuda", prec, compile=False, **kw0)
if hasattr(fi, "FishOmniModel") and isinstance(model, fi.FishOmniModel):
    cdev, cprec = str(model.device), model.dtype
else:
    cdev, cprec = "cuda", prec
codec = fi.load_codec_model(fi.resolve_codec_path(ck, None), cdev, cprec)
if not (hasattr(fi, "FishOmniModel") and isinstance(model, fi.FishOmniModel)):
    with torch.device("cuda"):  # a cache of 4096 positions (lines are short); 32768 does not fit into a T4 with the model
        model.config.max_seq_len = min(4096, model.config.max_seq_len)
        model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=next(model.parameters()).dtype)
    # otherwise generate() re-creates the cache for the full config.max_seq_len and runs out of memory
    model._cache_setup_done = True
stats["load_s"] = round(time.time() - t, 1); stats["mem_after_load"] = round(torch.cuda.memory_allocated() / 2**30, 2)
log("loaded", stats["load_s"], stats["mem_after_load"])
gl = set(inspect.signature(fi.generate_long).parameters)
tokens = {}
for name in sorted({l["voice"] for l in plan["lines"]}):
    tokens[name] = fi.encode_audio(os.path.join(inp, plan["voices"][name]["ref"]), codec, cdev).cpu()
save()
for it in plan["lines"]:
    v = plan["voices"][it["voice"]]
    t1 = time.time(); torch.manual_seed(it.get("seed", 1)); torch.cuda.manual_seed(it.get("seed", 1))
    kw = {k: d[k] for k in ("max_new_tokens", "top_p", "top_k", "iterative_prompt", "chunk_length", "single_chunk", "epsilon_cutoff") if k in d and k in gl}
    kw.update(model=model, device="cuda", decode_one_token=dec, text=it["text"], num_samples=it.get("n", 2),
              temperature=it.get("temperature", d.get("temperature", 0.8)), compile=False,
              prompt_text=[v["ref_text"]], prompt_tokens=[tokens[it["voice"]]])
    kw = {k: x for k, x in kw.items() if k in gl}
    codes, k, sec, err = [], 0, 0.0, None
    try:
        for r in fi.generate_long(**kw):
            if r.action == "sample":
                codes.append(r.codes)
            elif r.action == "next":
                if codes:
                    audio = fi.decode_to_audio(torch.cat(codes, dim=1).to(cdev), codec)
                    a = audio.cpu().float().numpy(); k += 1; sec += len(a) / codec.sample_rate
                    sf.write(os.path.join(out, f"{it['name']}_t{k + it.get('take0', 0)}.wav"), a, codec.sample_rate)
                codes = []
    except Exception:
        import traceback; err = traceback.format_exc()[-1500:]
    rec = {"name": it["name"], "takes": k, "gen_s": round(time.time() - t1, 1), "audio_s": round(sec, 2)}
    if err: rec["error"] = err
    stats["items"].append(rec); save(); log(rec if not err else err[-400:])
'''

ASR_PY = r"""
import json, sys, glob, os, whisper
out, wk, nw, lang = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
files = sorted(glob.glob(os.path.join(out, "cand", "*_t*.wav")))[wk::nw]
m = whisper.load_model("large-v3-turbo", device="cuda", download_root=f"/kaggle/tmp/wh{wk}")
asr = {}
for i, f in enumerate(files, 1):
    r = m.transcribe(f, language=lang, fp16=True, temperature=0.0, word_timestamps=True, condition_on_previous_text=False)
    asr[os.path.basename(f)[:-4]] = {"text": r["text"].strip(), "words": [[w["word"].strip(), round(w["start"], 3), round(w["end"], 3)]
                                     for seg in r["segments"] for w in seg.get("words", [])]}
    if i % 50 == 0: print(i, len(files), flush=True)
json.dump(asr, open(os.path.join(out, f"asr_w{wk}.json"), "w", encoding="utf-8"), ensure_ascii=False)
"""


def fish_env():
    cmds = [
        "pip install -q uv 2>&1 | tail -2",
        f"git init -q {FISH_DIR} && cd {FISH_DIR} && git remote add origin https://github.com/fishaudio/fish-speech "
        f"&& git fetch -q --depth 1 origin {FISH_COMMIT} && git checkout -q FETCH_HEAD",
        f"uv venv -q --python 3.12 {FENV}",
        f"printf 'protobuf>=6.33,<7\\ntorch==2.8.0\\ntorchaudio==2.8.0\\n' > {SCRATCH}/ovr.txt",
        f"uv pip install -q --python {FENV}/bin/python torch==2.8.0 torchaudio==2.8.0 2>&1 | tail -3",
        f"uv pip install -q --python {FENV}/bin/python --no-deps -e {FISH_DIR} 2>&1 | tail -3",
        f"uv pip install -q --python {FENV}/bin/python --override {SCRATCH}/ovr.txt numpy 'transformers==5.19.0' "
        "'hydra-core>=1.3.2' natsort einops librosa loguru pyrootutils resampy 'einx[torch]==0.2.2' pydub ormsgpack "
        "tiktoken 'pydantic==2.9.2' cachetools descript-audio-codec safetensors 'tokenizers==0.23.2' soundfile "
        "'huggingface_hub[hf_xet]' silero-vad 'modelscope==1.17.1' 'opencc-python-reimplemented==0.1.7' kui uvicorn click "
        "2>&1 | tail -5",
        f"{FENV}/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'",
        f"cd {FISH_DIR} && HYDRA_FULL_ERROR=1 {FENV}/bin/python -c 'import fish_speech.models.dac.modded_dac as m; print(\"dac ok\")'",
    ]
    outs = []
    for c in cmds:
        code, o = sh(c, timeout=1500)
        outs.append({"cmd": c[:120], "code": code, "out": o[-1200:]})
        log("fish_env", code, c[:80], o[-300:])
        RESULT["data"]["fish_env"] = outs
        if code != 0:
            raise RuntimeError(f"environment step failed: {c[:120]}\n{o[-1500:]}")


def two_cards(make_cmd, log_name, env, pause):
    """The same script on both cards; the second starts later, two models at once do not fit into the RAM."""
    res = {}

    def worker(k):
        res[k] = run_logged(make_cmd(k), WORK / f"logs/{log_name}_w{k}.log",
                            timeout=max(300, DEADLINE - time.time()), env={**env, "CUDA_VISIBLE_DEVICES": str(k)})

    threads = [threading.Thread(target=worker, args=(k,)) for k in (0, 1)]
    for k, t in enumerate(threads):
        t.start()
        if k == 0:
            time.sleep(pause)
    for t in threads:
        t.join()
    return {str(k): v for k, v in res.items()}


def main():
    OUT.mkdir(exist_ok=True)
    plan_f = find_input("plan.json")
    inp = plan_f.parent
    plan = json.loads(plan_f.read_text("utf-8"))
    (SCRATCH / "fish_run.py").write_text(FISH_PY, "utf-8")
    (SCRATCH / "asr_run.py").write_text(ASR_PY, "utf-8")
    with step("fish_env"):
        fish_env()
    with step("fish"):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        RESULT["data"]["exit"] = two_cards(
            lambda k: f"{FENV}/bin/python {SCRATCH}/fish_run.py {plan_f} {inp} {OUT}/cand {k} 2", "fish", env, 150)
        made = {p.stem.rsplit("_t", 1)[0] for p in (OUT / "cand").glob("*.wav")}
        RESULT["data"]["wavs"] = len(list((OUT / "cand").glob("*.wav")))
        RESULT["data"]["problems"] = [ln["name"] for ln in plan["lines"] if ln["name"] not in made]
    with step("asr", required=False):  # an error here does not spoil the voices
        log(sh(f"{sys.executable} -m pip install -q openai-whisper 2>&1 | tail -2", timeout=900))
        RESULT["data"]["asr_exit"] = two_cards(
            lambda k: f"{sys.executable} {SCRATCH}/asr_run.py {OUT} {k} 2 {plan.get('language', 'en')}", "asr",
            dict(os.environ), 5)


run_job(main)
