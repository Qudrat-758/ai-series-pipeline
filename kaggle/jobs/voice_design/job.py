# Invented voices from a text description: Qwen3-TTS 1.7B VoiceDesign (Apache 2.0). One T4, fp32 (fp16 on a T4 may
# produce nan while sampling). The best sample becomes the reference voice of the character for the voice_fish job.
# Input: private dataset <project>-design-in (plan.json). Output: out/design/<character>_s<k>.wav.
# @include common/base.py

OUT = WORK / "out"
QENV = SCRATCH / "qenv"
RUN = r'''
import json, sys, time, numpy as np, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
items = json.load(open(sys.argv[1], encoding="utf-8"))["items"]; out = sys.argv[2]
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0", dtype=torch.float32, attn_implementation="sdpa")
for it in items:
    t = time.time(); torch.manual_seed(it["seed"])
    w, sr = m.generate_voice_design(text=it["text"], language=it["language"], instruct=it["instruct"])
    sf.write(f"{out}/{it['name']}.wav", np.asarray(w[0], dtype=np.float32), sr)
    print(it["name"], round(len(w[0]) / sr, 1), "s audio", round(time.time() - t, 1), "s", flush=True)
'''


def main():
    (OUT / "design").mkdir(parents=True, exist_ok=True)
    plan_f = find_input("plan.json")
    items = json.loads(plan_f.read_text("utf-8"))["items"]
    (SCRATCH / "q.py").write_text(RUN, "utf-8")
    with step("env"):
        for c in ("pip install -q uv 2>&1 | tail -2", f"uv venv -q --python 3.12 {QENV}",
                  f"uv pip install -q --python {QENV}/bin/python torch==2.8.0 torchaudio==2.8.0 qwen-tts soundfile numpy 2>&1 | tail -5"):
            code, o = sh(c, timeout=1500)
            log(code, c[:80], o[-400:])
    with step("design"):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
        limit = float(globals().get("JOB_MAX_SECONDS", 3600)) - (time.time() - T0) - 300
        RESULT["data"]["exit"] = run_logged(f"{QENV}/bin/python {SCRATCH}/q.py {plan_f} {OUT}/design",
                                            WORK / "logs/design.log", timeout=limit, env=env)
    made = {p.stem for p in (OUT / "design").glob("*.wav")}
    RESULT["data"]["wavs"] = len(made)
    RESULT["data"]["problems"] = [it["name"] for it in items if it["name"] not in made]
    RESULT["data"]["tail"] = (WORK / "logs/design.log").read_text("utf-8", "replace")[-1500:]


run_job(main)
