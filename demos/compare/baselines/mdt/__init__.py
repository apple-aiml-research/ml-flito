#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""TRELLIS and MDT-dist baselines: load the pipeline (`runtime`) and place its gaussians in LiTo's
frame (`align_trellis`).

MDT-dist ships no inference code: its student is architecturally identical to TRELLIS's two flow
transformers, so "running MDT-dist" means running TRELLIS's ``TrellisImageTo3DPipeline`` with those
two models' weights swapped, sampled with MDT-dist's own ``pipeline.json`` samplers.

Importing this package fixes the environment TRELLIS latches at *its* import time (the sparse backend
and the attention backend are read into module constants), so import it before any ``trellis``
module. The demo's `compare_demo.slots.prepare_imports` does.
"""

import os

# trellis.modules.sparse reads these into module constants on import.
os.environ.setdefault("SPARSE_BACKEND", "spconv")
os.environ.setdefault("SPCONV_ALGO", "native")  # skip spconv's per-shape algo search


def _select_attention_backend() -> None:
    """Pick flash-attn on the GPUs that have it, xformers elsewhere."""
    gpu_name = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover - torch should always import here
        pass
    if any(tag in gpu_name for tag in ("A100", "H100", "H200")):
        os.environ.setdefault("ATTN_BACKEND", "flash_attn")
        os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")
    else:
        os.environ.setdefault("ATTN_BACKEND", "xformers")
        os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")


_select_attention_backend()
