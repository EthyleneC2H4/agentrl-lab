"""可审计运行环境快照；GPU 探测仅在显式请求时延迟导入 torch。"""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata

_PACKAGES = ("accelerate", "datasets", "peft", "torch", "transformers", "trl")


def runtime_snapshot(*, include_accelerator: bool = False) -> dict[str, object]:
    packages: dict[str, str] = {}
    for name in _PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    snapshot: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }
    if not include_accelerator:
        return snapshot
    try:
        import torch
    except ImportError:
        snapshot["accelerator"] = {"cuda_available": False}
        return snapshot
    cuda_available = bool(torch.cuda.is_available())
    accelerator: dict[str, object] = {
        "cuda_available": cuda_available,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "devices": (
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if cuda_available
            else []
        ),
    }
    if cuda_available:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if result.returncode == 0:
                accelerator["nvidia_smi"] = [
                    line.strip() for line in result.stdout.splitlines() if line.strip()
                ]
        except (OSError, subprocess.TimeoutExpired):
            pass
    snapshot["accelerator"] = accelerator
    return snapshot
