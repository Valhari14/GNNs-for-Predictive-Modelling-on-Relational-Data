"""Write results/environment.json with exact versions."""
import platform
import subprocess
from importlib import metadata

import torch

from common import ROOT, dump_json


def ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except Exception:  # noqa: BLE001
    gpu = None

dump_json({
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_torch_build": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu": gpu,
    **{k: ver(k) for k in ["torch_geometric", "pyg-lib", "pytorch-frame", "relbench",
                           "sentence-transformers", "numpy", "pandas", "huggingface_hub"]},
}, ROOT / "results" / "environment.json")
print((ROOT / "results" / "environment.json").read_text())
