"""Report what this machine can train. Exit code 1 if there is no usable CUDA GPU or packages are missing."""
import importlib.util
import json
import shutil
import sys

missing = [m for m in ("torch", "transformers", "peft", "sentencepiece", "sacrebleu", "pydantic", "yaml", "psutil")
           if importlib.util.find_spec(m) is None]
report = {"python": sys.version.split()[0], "missing_packages": missing,
          "bitsandbytes (QLoRA)": importlib.util.find_spec("bitsandbytes") is not None,
          "disk_free_gb": round(shutil.disk_usage(".").free / 2**30, 1), "cuda": False}
if "torch" not in missing:
    import torch

    report["torch"] = torch.__version__
    report["cuda"] = torch.cuda.is_available()
    if report["cuda"]:
        properties = torch.cuda.get_device_properties(0)
        report["gpu"] = properties.name
        report["vram_gb"] = round(properties.total_memory / 2**30, 1)
        report["compute_capability"] = f"{properties.major}.{properties.minor}"
        # is_bf16_supported() also counts emulation; native bf16 starts at 8.0.
        report["native_bf16"] = properties.major >= 8
print(json.dumps(report, indent=2))
sys.exit(0 if report["cuda"] and not missing else 1)
