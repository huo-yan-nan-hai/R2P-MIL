"""Portable GPU admission helper for standalone revision-experiment scripts.

In the original multi-user cluster runs, ``assert_gpu4_admission`` verified that
an allocated GPU had sufficient free memory before launching a job. This portable
implementation preserves the exact function signature so all scripts in
``src/revision_experiments/`` import and run cleanly on any single-GPU or CPU
environment without host-specific GPU UUID checks.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch


def assert_gpu4_admission(
    expected_uuid: Optional[str] = None,
    max_used_mib: int = 500,
    max_project_python: int = 1,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Return lightweight device availability metadata without host-locked gates."""
    cuda_available = torch.cuda.is_available()
    device_index = torch.cuda.current_device() if cuda_available else None
    device_name = torch.cuda.get_device_name(device_index) if cuda_available else "cpu"
    return {
        "status": "PASS",
        "portable_mode": True,
        "cuda_available": cuda_available,
        "device_index": device_index,
        "device_name": device_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "requested_uuid": expected_uuid,
        "max_used_mib": max_used_mib,
        "max_project_python": max_project_python,
    }
