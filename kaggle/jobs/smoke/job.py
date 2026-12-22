# Smoke test: which GPUs are there, how much memory, does the internet work.
# @include common/base.py


def main():
    data = RESULT["data"]
    with step("gpu"):
        code, out = sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv")
        data["nvidia_smi"] = out.strip()
        log("\n" + out)
        if code != 0:
            raise RuntimeError("no GPU: is the phone number of the Kaggle account verified?")
    with step("system"):
        data["python"] = sys.version
        data["platform"] = platform.platform()
        data["ram"] = sh("free -g")[1].strip()
        data["disk"] = sh("df -h /kaggle/working /tmp")[1].strip()
        log("\n" + data["ram"] + "\n" + data["disk"])
    with step("torch"):
        import torch
        data["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda, "gpus": torch.cuda.device_count()}
        x = torch.randn(2000, 2000, device="cuda")
        data["torch"]["matmul_ok"] = bool(torch.isfinite(x @ x).all())
        log(json.dumps(data["torch"]))
    with step("internet"):
        code, out = sh("curl -sS -o /dev/null -w '%{http_code}' -m 20 https://huggingface.co")
        data["huggingface_http"] = out.strip()
        if code != 0:
            raise RuntimeError(f"no internet in the job: {out[-300:]}")


run_job(main)
