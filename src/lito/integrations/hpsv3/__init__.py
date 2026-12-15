#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Vendored + adapted subset of the `hpsv3` package (v1.0.0, MIT; https://github.com/MizzenAI/HPSv3) for
# use as a differentiable reward under transformers 5.9. See reward_model.py for the port notes, and
# LICENSE / NOTICE in this directory for the upstream licenses.

from .differentiable_image_processor import Qwen2VLImageProcessor
from .reward_model import (
    HPSV3_SPECIAL_TOKENS,
    INSTRUCTION,
    Qwen2VLRewardModelBT,
    build_hpsv3_reward_model,
    load_hpsv3_checkpoint,
    prompt_with_special_token,
    prompt_without_special_token,
    register_base_conversion_mapping,
    remap_hpsv3_state_dict,
)

__all__ = [
    "Qwen2VLImageProcessor",
    "Qwen2VLRewardModelBT",
    "build_hpsv3_reward_model",
    "load_hpsv3_checkpoint",
    "remap_hpsv3_state_dict",
    "register_base_conversion_mapping",
    "INSTRUCTION",
    "prompt_with_special_token",
    "prompt_without_special_token",
    "HPSV3_SPECIAL_TOKENS",
]
