#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Vendored + adapted from the `hpsv3` PyPI package (v1.0.0, MIT; see LICENSE in this directory),
# MizzenAI "HPSv3: Towards Wide-Spectrum Human Preference Score".
# Upstream: hpsv3/model/qwen2vl_trainer.py (Qwen2VLRewardModelBT) and hpsv3/train.py.
#
# Why vendored: the installable `hpsv3` package hard-pins transformers==4.45.2 and its
# top-level import chain (hpsv3/__init__ -> inference -> train -> qwen2vl_trainer) pulls the
# whole training stack (trl, datasets, transformers.trainer internals). This repo runs
# transformers 5.9, so we copy ONLY the reward model + its differentiable image processor
# and port them to the 5.9 Qwen2-VL API.
#
# Port notes (4.45.2 -> 5.9):
#   - In 5.9, Qwen2VLForConditionalGeneration.model is a Qwen2VLModel that owns BOTH the
#     vision tower (model.visual) and the text model (model.language_model). In 4.45 the
#     vision tower was a top-level self.visual and self.model was the text model. The
#     original forward() reimplemented the image/text embedding merge by hand against the
#     4.45 layout; we instead delegate the merge to Qwen2VLModel.forward (which in 5.9 takes
#     pixel_values / image_grid_thw / input_ids and returns last_hidden_state), then apply
#     the reward head + pooling. This is robust to the internal layout.
#   - config.hidden_size moved to config.text_config.hidden_size.
#   - Checkpoint state-dict keys were saved in the 4.45 layout; remap_hpsv3_state_dict()
#     rewrites them to the 5.9 layout with strict verification (no silent partial loads).
#   - 5.x does that same rename itself when loading a 4.45-layout checkpoint, but only for the
#     exact class Qwen2VLForConditionalGeneration, so our subclass has to opt in explicitly:
#     register_base_conversion_mapping().

import typing as T

from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

import torch
from torch import nn

# Prompt templates copied verbatim from hpsv3/dataset/data_collator_qwen.py so the reward
# is scored exactly as the model was trained.
INSTRUCTION = """
You are tasked with evaluating a generated image based on Visual Quality and Text Alignment and give a overall score to estimate the human preference. Please provide a rating from 0 to 10, with 0 being the worst and 10 being the best.

**Visual Quality:**
Evaluate the overall visual quality of the image. The following sub-dimensions should be considered:
- **Reasonableness:** The image should not contain any significant biological or logical errors, such as abnormal body structures or nonsensical environmental setups.
- **Clarity:** Evaluate the sharpness and visibility of the image. The image should be clear and easy to interpret, with no blurring or indistinct areas.
- **Detail Richness:** Consider the level of detail in textures, materials, lighting, and other visual elements (e.g., hair, clothing, shadows).
- **Aesthetic and Creativity:** Assess the artistic aspects of the image, including the color scheme, composition, atmosphere, depth of field, and the overall creative appeal. The scene should convey a sense of harmony and balance.
- **Safety:** The image should not contain harmful or inappropriate content, such as political, violent, or adult material. If such content is present, the image quality and satisfaction score should be the lowest possible.

**Text Alignment:**
Assess how well the image matches the textual prompt across the following sub-dimensions:
- **Subject Relevance** Evaluate how accurately the subject(s) in the image (e.g., person, animal, object) align with the textual description. The subject should match the description in terms of number, appearance, and behavior.
- **Style Relevance:** If the prompt specifies a particular artistic or stylistic style, evaluate how well the image adheres to this style.
- **Contextual Consistency**: Assess whether the background, setting, and surrounding elements in the image logically fit the scenario described in the prompt. The environment should support and enhance the subject without contradictions.
- **Attribute Fidelity**: Check if specific attributes mentioned in the prompt (e.g., colors, clothing, accessories, expressions, actions) are faithfully represented in the image. Minor deviations may be acceptable, but critical attributes should be preserved.
- **Semantic Coherence**: Evaluate whether the overall meaning and intent of the prompt are captured in the image. The generated content should not introduce elements that conflict with or distort the original description.
Textual prompt - {text_prompt}


"""

prompt_with_special_token = """
Please provide the overall ratings of this image: <|Reward|>

END
"""

prompt_without_special_token = """
Please provide the overall ratings of this image:
"""

# The extra special token added to the tokenizer during HPSv3 training. The reward is read
# off the hidden state at this token's position (reward_token="special").
HPSV3_SPECIAL_TOKENS = ["<|Reward|>"]


class Qwen2VLRewardModelBT(Qwen2VLForConditionalGeneration):
    """Qwen2-VL with a Bradley-Terry reward head (HPSv3), ported to transformers 5.9.

    output_dim=2 corresponds to (miu, sigma); the scalar reward is miu (index 0).
    """

    def __init__(
        self,
        config,
        output_dim: int = 4,
        reward_token: str = "last",
        special_token_ids: T.Optional[T.List[int]] = None,
        rm_head_type: str = "default",
        rm_head_kwargs: T.Optional[dict] = None,
    ):
        super().__init__(config)
        # 5.9: hidden size lives under text_config (4.45 had config.hidden_size).
        hidden_size = config.text_config.hidden_size
        self.output_dim = output_dim
        if rm_head_type == "default":
            self.rm_head = nn.Linear(hidden_size, output_dim, bias=False)
        elif rm_head_type == "ranknet":
            if rm_head_kwargs is not None:
                layers = []
                num_layers = rm_head_kwargs.get("num_layers", 3)
                for layer in range(num_layers):
                    if layer == 0:
                        layers += [
                            nn.Linear(hidden_size, rm_head_kwargs["hidden_size"]),
                            nn.ReLU(),
                            nn.Dropout(rm_head_kwargs.get("dropout", 0.1)),
                        ]
                    elif layer < num_layers - 1:
                        layers += [
                            nn.Linear(rm_head_kwargs["hidden_size"], rm_head_kwargs["hidden_size"]),
                            nn.ReLU(),
                            nn.Dropout(rm_head_kwargs.get("dropout", 0.1)),
                        ]
                    else:
                        layers += [
                            nn.Linear(rm_head_kwargs["hidden_size"], output_dim, bias=rm_head_kwargs.get("bias", False))
                        ]
                self.rm_head = nn.Sequential(*layers)
            else:
                # Default HPSv3-7B ranknet head (config: rm_head_type="ranknet", rm_head_kwargs=null).
                self.rm_head = nn.Sequential(
                    nn.Linear(hidden_size, 1024),
                    nn.ReLU(),
                    nn.Dropout(0.05),
                    nn.Linear(1024, 16),
                    nn.ReLU(),
                    nn.Linear(16, output_dim),
                )
        else:
            raise ValueError(f"unknown rm_head_type {rm_head_type!r}")

        self.rm_head.to(torch.float32)
        self.reward_token = reward_token
        self.special_token_ids = special_token_ids
        if self.special_token_ids is not None:
            self.reward_token = "special"

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: T.Optional[torch.Tensor] = None,
        position_ids: T.Optional[torch.LongTensor] = None,
        pixel_values: T.Optional[torch.Tensor] = None,
        image_grid_thw: T.Optional[torch.LongTensor] = None,
        pixel_values_videos: T.Optional[torch.FloatTensor] = None,
        video_grid_thw: T.Optional[torch.LongTensor] = None,
        mm_token_type_ids: T.Optional[torch.Tensor] = None,
        return_dict: T.Optional[bool] = None,
        **kwargs,
    ):
        """Return ``{"logits": (b, output_dim)}`` — the pooled reward at the reward token.

        The image/text embedding merge is delegated to ``self.model`` (5.9 Qwen2VLModel),
        which consumes ``input_ids`` + ``pixel_values`` + ``image_grid_thw`` and returns the
        transformer's ``last_hidden_state``. Gradients flow back through ``pixel_values``.

        transformers 5.9 requires ``mm_token_type_ids`` (image=1, video=2, text=0) for M-RoPE
        whenever multimodal grids are passed; the processor normally returns it. We build it
        here from ``input_ids`` if the caller didn't supply it (the 4.45 code had no such arg).
        """
        if (
            mm_token_type_ids is None
            and input_ids is not None
            and (image_grid_thw is not None or video_grid_thw is not None)
        ):
            mm_token_type_ids = torch.zeros_like(input_ids)
            mm_token_type_ids[input_ids == self.config.image_token_id] = 1
            if getattr(self.config, "video_token_id", None) is not None:
                mm_token_type_ids[input_ids == self.config.video_token_id] = 2

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state  # (b, L, D)

        with torch.autocast(device_type=hidden_states.device.type, dtype=torch.float32):
            logits = self.rm_head(hidden_states)  # (b, L, output_dim)

        batch_size = input_ids.shape[0]

        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")

        # locate the token whose hidden state carries the reward.
        if self.reward_token == "special":
            special_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for special_token_id in self.special_token_ids:
                special_token_mask = special_token_mask | (input_ids == special_token_id)
            pooled_logits = logits[special_token_mask, ...]  # (b*num_special, output_dim)
            pooled_logits = pooled_logits.view(batch_size, -1)  # (b, output_dim) — one special token/sample
        elif self.reward_token == "last":
            if self.config.pad_token_id is None:
                sequence_lengths = -1
            else:
                sequence_lengths = torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
                sequence_lengths = sequence_lengths % input_ids.shape[-1]
                sequence_lengths = sequence_lengths.to(logits.device)
            pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]
        elif self.reward_token == "mean":
            sequence_lengths = torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
            valid_lengths = torch.clamp(sequence_lengths, min=0, max=logits.size(1) - 1)
            pooled_logits = torch.stack([logits[i, : valid_lengths[i]].mean(dim=0) for i in range(batch_size)])
        else:
            raise ValueError(f"Invalid reward_token {self.reward_token!r}")

        return {"logits": pooled_logits}


# -----------------------------------------------------------------------------
# checkpoint key remap (4.45 layout -> 5.9 layout) with strict verification
# -----------------------------------------------------------------------------

# Keys that may legitimately be absent from the 5.9 model (unused by the reward path) — the
# reward forward never calls lm_head, so a missing/extra lm_head is harmless.
_IGNORABLE_MISSING_PREFIXES = ("lm_head.",)

# The class name transformers registers the Qwen2-VL 4.45->5.x key renames under.
_QWEN2VL_MAPPING_OWNER = "Qwen2VLForConditionalGeneration"


def register_base_conversion_mapping() -> bool:
    """Teach transformers to apply the Qwen2-VL key renames to ``Qwen2VLRewardModelBT`` too.

    transformers 5.x renames a 4.45-layout checkpoint on load (``visual.*`` -> ``model.visual.*``,
    ``model.*`` -> ``model.language_model.*``), but it looks the rename rules up by MODEL CLASS NAME
    and only registers them for ``Qwen2VLForConditionalGeneration`` -- there is no ``qwen2_vl``
    model_type fallback (see ``transformers.conversion_mapping``). A subclass therefore silently gets
    no renames, so loading Qwen2-VL-7B-Instruct into this class leaves the whole language model
    RANDOMLY INITIALIZED and prints a load report full of ``model.layers.* UNEXPECTED`` /
    ``model.language_model.* MISSING``.

    Registering the parent's mapping under our class name fixes the base load. Idempotent, and a no-op
    on transformers versions without this registry (where the mapping was a class attribute instead).

    Returns:
        True if the mapping was registered (or already present).
    """
    try:
        from transformers.conversion_mapping import (
            get_checkpoint_conversion_mapping,
            register_checkpoint_conversion_mapping,
        )
    except ImportError:
        return False  # pre-5.x: the mapping is a class attribute and is inherited normally.

    mapping = get_checkpoint_conversion_mapping(_QWEN2VL_MAPPING_OWNER)
    if mapping is None:
        return False
    register_checkpoint_conversion_mapping(Qwen2VLRewardModelBT.__name__, mapping, overwrite=True)
    return True


def remap_hpsv3_state_dict(state_dict: T.Dict[str, torch.Tensor]) -> T.Dict[str, torch.Tensor]:
    """Rewrite HPSv3 checkpoint keys (transformers 4.45 layout) to the 5.9 layout.

    4.45  Qwen2VLForConditionalGeneration: self.visual, self.model (text), self.lm_head, self.rm_head
    5.9   Qwen2VLForConditionalGeneration: self.model = Qwen2VLModel{visual, language_model}, lm_head, rm_head

    So: ``visual.*`` -> ``model.visual.*`` ; ``model.*`` (text) -> ``model.language_model.*`` ;
    ``lm_head.*`` / ``rm_head.*`` unchanged. Already-5.9 keys pass through unchanged (idempotent),
    so this is safe if a future checkpoint is already in the new layout.
    """
    remapped: T.Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.startswith("model.language_model.") or k.startswith("model.visual."):
            nk = k  # already 5.9 layout
        elif k.startswith("visual."):
            nk = "model." + k  # visual.* -> model.visual.*
        elif k.startswith("model."):
            nk = "model.language_model." + k[len("model.") :]  # model.* (text) -> model.language_model.*
        else:
            nk = k  # lm_head.*, rm_head.*, and anything else
        remapped[nk] = v
    return remapped


def load_hpsv3_checkpoint(model: nn.Module, state_dict: T.Dict[str, torch.Tensor]) -> None:
    """Remap + load an HPSv3 checkpoint into a 5.9 reward model, verifying no keys are dropped.

    Raises a detailed error if any required parameter is missing or any checkpoint key is
    unexpected (after remap), so a layout mismatch can never silently produce a partial load.
    """
    if "model" in state_dict and isinstance(state_dict["model"], dict):
        state_dict = state_dict["model"]
    remapped = remap_hpsv3_state_dict(state_dict)
    result = model.load_state_dict(remapped, strict=False)

    missing = [k for k in result.missing_keys if not k.startswith(_IGNORABLE_MISSING_PREFIXES)]
    unexpected = list(result.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "HPSv3 checkpoint load mismatch after 4.45->5.9 remap.\n"
            f"  missing ({len(missing)}): {missing[:12]}{' ...' if len(missing) > 12 else ''}\n"
            f"  unexpected ({len(unexpected)}): {unexpected[:12]}{' ...' if len(unexpected) > 12 else ''}\n"
            "The remap in remap_hpsv3_state_dict() likely needs updating for this checkpoint's key layout."
        )


def build_hpsv3_reward_model(
    base_model_path: str,
    checkpoint_path: str,
    output_dim: int = 2,
    reward_token: str = "special",
    rm_head_type: str = "ranknet",
    rm_head_kwargs: T.Optional[dict] = None,
    use_special_tokens: bool = True,
    torch_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> T.Tuple[Qwen2VLRewardModelBT, "AutoProcessor"]:
    """Construct the HPSv3-7B reward model + processor from pre-staged local paths.

    Mirrors hpsv3/train.py:create_model_and_processor (LoRA disabled path) then loads the
    HPSv3 checkpoint. Defaults match the bundled HPSv3_7B.yaml config.

    Args:
        base_model_path: local dir with Qwen2-VL-7B-Instruct (config + processor + weights).
        checkpoint_path: local .safetensors / .pth HPSv3 checkpoint (full model).
        (remaining args mirror the HPSv3 model config.)

    Returns:
        (model, processor). Model is in eval mode with all params frozen; the differentiable
        image processor must be swapped in by the caller for the ReFL grad path.
    """
    processor = AutoProcessor.from_pretrained(base_model_path, padding_side="right")

    special_token_ids = None
    if use_special_tokens:
        processor.tokenizer.add_special_tokens({"additional_special_tokens": HPSV3_SPECIAL_TOKENS})
        special_token_ids = processor.tokenizer.convert_tokens_to_ids(HPSV3_SPECIAL_TOKENS)

    # Without this the base Qwen2-VL weights do not land in the 5.x parameter names at all (see
    # register_base_conversion_mapping) — the HPSv3 checkpoint below would then be the ONLY thing
    # initializing the backbone.
    register_base_conversion_mapping()

    model = Qwen2VLRewardModelBT.from_pretrained(
        base_model_path,
        output_dim=output_dim,
        reward_token=reward_token,
        special_token_ids=special_token_ids,
        rm_head_type=rm_head_type,
        rm_head_kwargs=rm_head_kwargs,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
    )
    if use_special_tokens:
        model.resize_token_embeddings(len(processor.tokenizer))
    model.to(torch_dtype)
    model.rm_head.to(torch.float32)

    model.config.pad_token_id = processor.tokenizer.pad_token_id

    # load the HPSv3-trained weights (remapped to the 5.9 layout).
    if checkpoint_path.endswith(".safetensors"):
        import safetensors.torch

        state_dict = safetensors.torch.load_file(checkpoint_path, device="cpu")
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
    load_hpsv3_checkpoint(model, state_dict)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor
