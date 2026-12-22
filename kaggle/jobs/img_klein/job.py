# Pictures: FLUX.2 klein 4B (Apache 2.0) on two T4 cards, fp16 (a T4 has no bf16; the VAE stays in fp32, otherwise
# there is a dtype error). Text prompts are encoded first, then the text encoder is unloaded: together they do not fit.
# Input: private dataset <project>-img-in (plan.json + reference pictures). Output: out/img/<name>.png, out/stats_w*.jsonl.
# @include common/base.py

OUT = WORK / "out"
DEADLINE = T0 + float(globals().get("JOB_MAX_SECONDS", 3 * 3600)) - 600

KLEIN_RUN = r'''
import json, os, sys, time, gc
import numpy as np, torch
from pathlib import Path
from PIL import Image
tasks = json.load(open(sys.argv[1], encoding="utf-8")); inp = Path(sys.argv[2]); out = Path(sys.argv[3]); wk = sys.argv[4]
deadline = float(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
stats_f = open(out.parent / f"stats_w{wk}.jsonl", "a")
def log(*a): print(f"[klein{wk} {time.strftime('%H:%M:%S')}]", *a, flush=True)
if not tasks:
    log("nothing to do"); sys.exit(0)
from huggingface_hub import snapshot_download
repo = snapshot_download("black-forest-labs/FLUX.2-klein-4B", local_dir="/kaggle/tmp/klein", max_workers=8)
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2
t = time.time()
pipe = Flux2KleinPipeline.from_pretrained(repo, transformer=None, vae=None, torch_dtype=torch.bfloat16)
pipe.text_encoder.to("cuda")
emb = {}
for x in tasks:
    if x["prompt"] in emb:
        continue
    with torch.no_grad():
        pe, _ = pipe.encode_prompt(x["prompt"], device="cuda")
    emb[x["prompt"]] = pe.to(torch.float16).cpu()
log("prompts", len(emb), round(time.time() - t, 1))
del pipe; gc.collect(); torch.cuda.empty_cache()
tr = Flux2Transformer2DModel.from_pretrained(repo, subfolder="transformer", torch_dtype=torch.float16)
vae = AutoencoderKLFlux2.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
pipe = Flux2KleinPipeline.from_pretrained(repo, transformer=tr, vae=vae, text_encoder=None, torch_dtype=torch.float16).to("cuda")
_dec = pipe.vae.decode
pipe.vae.decode = lambda z, *a, **k: _dec(z.to(torch.float32), *a, **k)
pipe.set_progress_bar_config(disable=True)
def refs(x):
    ims = []
    for f in x.get("images", []):
        im = Image.open(inp / f).convert("RGB")
        k = (x.get("ref_area", 768 * 768) / (im.size[0] * im.size[1])) ** 0.5
        if k < 1:
            im = im.resize((max(16, int(im.size[0] * k) // 16 * 16), max(16, int(im.size[1] * k) // 16 * 16)), Image.LANCZOS)
        ims.append(im)
    return ims or None
done = 0
for x in tasks:
    if time.time() > deadline:
        log("time is up, left", len(tasks) - done); break
    t = time.time(); rec = {"out": x["name"]}
    try:
        g = torch.Generator("cpu").manual_seed(int(x.get("seed", 1)))
        im = pipe(image=refs(x), prompt_embeds=emb[x["prompt"]].to("cuda", torch.float16), height=x["h"], width=x["w"],
                  num_inference_steps=x.get("steps", 4), guidance_scale=1.0, generator=g).images[0]
        a = np.asarray(im.convert("L"), dtype=np.float32)
        rec.update(s=round(time.time() - t, 1), hf=round(float(np.abs(np.diff(a, axis=1)).mean()), 2), std=round(float(a.std()), 1))
        rec["noise"] = rec["hf"] > 30 or rec["std"] < 3
        im.save(out / f"{x['name']}.png")
    except Exception:
        import traceback; rec["error"] = traceback.format_exc()[-1500:]; log(rec["error"][-300:])
    stats_f.write(json.dumps(rec, ensure_ascii=False) + "\n"); stats_f.flush()
    done += 1
    if done % 20 == 0:
        log(done, "/", len(tasks))
log("finished", done)
'''


def main():
    OUT.mkdir(exist_ok=True)
    plan_f = find_input("plan.json")
    inp = plan_f.parent
    tasks = json.loads(plan_f.read_text("utf-8"))["items"]
    (SCRATCH / "klein_run.py").write_text(KLEIN_RUN, "utf-8")
    with step("install"):
        code, out = sh("pip install -q 'diffusers==0.43.0' 2>&1 | tail -3", timeout=900)
        RESULT["data"]["pip"] = out[-500:]
    # one process downloads the model first, then two processes (one per card) share the work
    with step("download"):
        sh(f"{sys.executable} -c \"from huggingface_hub import snapshot_download as d; "
           "d('black-forest-labs/FLUX.2-klein-4B', local_dir='/kaggle/tmp/klein', max_workers=8)\"", timeout=1800, check=True)
    with step("frames"):
        tasks = sorted(tasks, key=lambda t: -len(t.get("images", [])))
        threads = []
        for k, part in enumerate((tasks[0::2], tasks[1::2])):
            f = SCRATCH / f"tasks_{k}.json"
            f.write_text(json.dumps(part, ensure_ascii=False), "utf-8")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k))
            cmd = f"{sys.executable} {SCRATCH}/klein_run.py {f} {inp} {OUT / 'img'} {k} {DEADLINE}"
            t = threading.Thread(target=run_logged, args=(cmd, WORK / f"logs/klein_w{k}.log"),
                                 kwargs={"timeout": max(600, int(DEADLINE - time.time()) + 300), "env": env})
            t.start()
            threads.append(t)
            if k == 0 and len(tasks) > 1:
                time.sleep(90)  # models are loaded one after another: two at once fill the RAM
        for t in threads:
            t.join()
    done = {p.stem for p in (OUT / "img").glob("*.png")} if (OUT / "img").exists() else set()
    RESULT["data"]["frames"] = {"planned": len(tasks), "done": len(done)}
    bad = [t["name"] for t in tasks if t["name"] not in done]
    for f in OUT.glob("stats_w*.jsonl"):
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            if r.get("noise"):
                bad.append(r["out"])
    RESULT["data"]["problems"] = bad[:100]


run_job(main)
