#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Negative HPSv3 human-preference score of rendered views against a text prompt, as a single
# frozen-judge nn.Module.
#
# WHY THIS LOSS EXISTS, given `clip_similarity` already scores novel views: they fail on different
# things. A cosine similarity in a contrastive embedding says "still the same object" and is nearly
# blind to *quality* -- a blurred render of the right object keeps most of its similarity. HPSv3's
# Visual Quality axis is precisely clarity / detail richness / reasonableness, i.e. the mushy-back
# failure mode of single-image -> 3D. This is the SHARPNESS term, not a second identity term.
#
# WHAT HPSv3 IS. A Qwen2-VL-7B with a Bradley-Terry reward head, trained on human preference pairs
# over a rubric of Visual Quality and Text Alignment. It scores an (image, prompt) PAIR; there is no
# reference image, which is the whole structural difference from CLIPSimilarityLoss and the reason
# the two signatures are deliberately not unified (documentation/reward-loss-design.md §5).
#
# This is layer 1 of the framework's three-layer loss shape (documentation/reward-loss-design.md §1): it sees
# TENSORS AND STRINGS ONLY -- no ctx, no trainer, no gs_dicts, no batch. Everything that knows about
# rollouts, cameras and where prompts come from is the adapter in multi/loss_types.py. Sibling of
# clip_similarity_loss.py.
#
# The design works around five traps. The ones that shaped this file:
#   §2.1  target_size is 448 EXACTLY, and the image-token count is fixed at 256.
#   §2.2  `preprocess_tensor` must be given ONE image; B == 2 is silently wrong.
#   §2.3  transformers gates per-layer checkpointing on `layer.training`, so it is a SILENT no-op
#         in eval() -- which a frozen judge must be in. Hence `_arm_per_layer_checkpointing`.
#   §2.6  the `<|Reward|>` pooling assumes exactly one such token per row.
#   §2.7  the ~650-token instruction is constant, so the tokenization is memoized.

import typing as T

import torch
from torch import nn

from lito.models.weight_sources import resolve_weight_source
from lito.script_utils import cache_dirs

#: What HPSv3-7B was TRAINED at: 448x448 -> a [1, 32, 32] grid -> 256 image tokens. Hard-coded
#: rather than a constructor arg (the generative branch exposes min_pixels/max_pixels) because
#: changing it changes the token count and silently scores off-distribution, with no error.
_HPSV3_PIXELS = 256 * 28 * 28

#: Supported background compositing modes. Deliberately HPSv3's OWN tuple rather than imported from
#: `clip_similarity_loss`: the two judges are unrelated, and this one is scored by a model trained on
#: natural images, so its right answer is probably not the other's (measured for CLIP, NOT for this).
BG_MODES: T.Tuple[str, ...] = ("black", "white", "gray", "random_gray", "random_rgb")

#: How the per-view scores collapse to one number per sample. NAMED BY MEANING, not by arithmetic
#: (``min`` / ``max``), and unlike ``BG_MODES`` this vocabulary MUST be identical across every judge:
#: ``HPSv3Loss`` and ``CLIPSimilarityLoss`` reduce a per-view SCORE while ``PairedHPSv3Loss`` reduces a
#: per-view LOSS, so ``min`` would select the worst view in one and the BEST view in another under the
#: same config key, in the same phase. Mirrored in ``clip_similarity_loss.py`` and, as a literal, in
#: ``trainers/multi/spec.py``'s validator (which must stay torch-free).
VIEW_REDUCTIONS: T.Tuple[str, ...] = ("mean", "worst_view", "best_view")

#: Pre-rename spellings, still accepted so an existing config or script keeps working. Silent rather
#: than deprecated: on a judge that reduces a SCORE, ``min`` is unambiguous (a lower ``miu`` IS the
#: worse view), so this is a spelling difference and not a semantic one.
#:
#: ``PairedHPSv3Loss`` overrides ``forward`` and never consults this map, deliberately: it reduces a
#: per-view LOSS, so ``min`` there would select the BEST view -- the exact trap the rename closes --
#: and being new it has no existing config to stay compatible with. Mirrored in
#: ``clip_similarity_loss.py``; ``trainers/multi/spec.py`` keys the same split on the loss type.
VIEW_REDUCTION_ALIASES: T.Mapping[str, str] = {"min": "worst_view"}

#: Caption used by `_sanity_check`. Its content does not matter -- the check is about whether the
#: model discriminates and is deterministic, not about text alignment.
_SANITY_PROMPT = "a 3D render of an object"

#: Once-per-process warning keys, so a per-step warning cannot spam a training log.
_WARNED: T.Set[str] = set()


def _build_model(
    base_model_path: str,
    checkpoint_path: str,
    cache_dir: str,
    torch_dtype: str,
    attn_implementation: str,
) -> T.Dict[str, T.Any]:
    """
    Build everything ``HPSv3Loss`` needs from the vendored package, behind one seam.

    THE SEAM IS THE POINT. EVERY heavy or optional import lives here -- ``lito.integrations.hpsv3``
    and ``transformers`` (which is in pyproject's ``train`` extra, not the core deps) -- so
    importing this module costs nothing, and a unit test monkeypatches this one function to run the
    whole judge against a stub model with no weights and no downloads. Nothing outside this function
    may import either package, or that guarantee quietly stops holding.

    Args:
        base_model_path:
            Local dir, HF repo id (``Qwen/Qwen2-VL-7B-Instruct``) or http(s) ``.zip`` of the base VLM.
        checkpoint_path:
            Local path, ``hf://MizzenAI/HPSv3/HPSv3.safetensors``, or http(s) URL of the HPSv3 weights.
        cache_dir:
            Where remote weights are downloaded and cached.
        torch_dtype:
            Name of a ``torch`` dtype for the backbone, e.g. ``"bfloat16"``. The vendored builder
            keeps ``rm_head`` in fp32 regardless.
        attn_implementation:
            Passed through to ``build_hpsv3_reward_model``.

    Returns:
        dict with:
            model: the frozen, eval-mode ``Qwen2VLRewardModelBT``.
            processor: its ``AutoProcessor`` (chat template + tokenizer).
            image_processor: a ``Qwen2VLImageProcessor`` pinned to ``_HPSV3_PIXELS``.
            instruction: (str) the rubric, with one ``{text_prompt}`` slot.
            suffix: (str) the text that carries the ``<|Reward|>`` token.
            target_size: (int) the single side length every input is resized to. DERIVED from
                ``_HPSV3_PIXELS`` rather than hard-coded, so an edit there cannot silently desync
                from the value the adapter asserts ``width_px >= target_size`` against.
            checkpoint_layer_cls: transformers' ``GradientCheckpointingLayer``, the class whose
                ``training`` flag gates per-layer recompute (see ``_arm_per_layer_checkpointing``).

    Raises:
        ImportError: ``transformers`` is not installed.
        AssertionError: ``smart_resize`` does not return a square for ``_HPSV3_PIXELS``.
    """
    try:
        from lito.integrations.hpsv3 import (  # noqa: PLC0415
            INSTRUCTION,
            Qwen2VLImageProcessor,
            build_hpsv3_reward_model,
            prompt_with_special_token,
        )
        from lito.integrations.hpsv3.differentiable_image_processor import smart_resize  # noqa: PLC0415
    except ImportError as e:
        raise ImportError(
            "HPSv3Loss requires `transformers` (the training extra); lito.integrations.hpsv3 imports it."
        ) from e
    from transformers.modeling_layers import GradientCheckpointingLayer  # noqa: PLC0415

    # EXPECT A SCARY-LOOKING LOAD REPORT HERE, and do not act on it:
    #
    #   [transformers] Qwen2VLRewardModelBT LOAD REPORT from: .../Qwen2-VL-7B-Instruct
    #   rm_head.{0, 3, 5}.weight | MISSING |
    #   rm_head.{0, 3, 5}.bias   | MISSING |
    #
    # `build_hpsv3_reward_model` does TWO loads, and that report is the first one: the base
    # Qwen2-VL-7B-Instruct, which predates HPSv3 and therefore cannot contain the reward head HPSv3
    # ADDS. Note the report names its own source -- the base model directory, not the HPSv3
    # checkpoint. The second load (`load_hpsv3_checkpoint`, from HPSv3.safetensors) is what fills
    # `rm_head` in, and it CANNOT silently skip it: it raises on any missing key except the single
    # exemption `_IGNORABLE_MISSING_PREFIXES = ("lm_head.",)`. So if this call returns at all, the
    # reward head came from the HPSv3 checkpoint.
    #
    # Measured on real weights (2026-08-23), confirming the head is trained and not the freshly
    # initialized one the report mentions: uniform noise scores miu = -7.64, a real photograph with
    # a matching caption scores miu = +4.68. `_sanity_check` below is the automated version of that
    # check, because a RANDOM head would also produce a finite score and working gradients -- which
    # is exactly why "it ran and gave a number" is not evidence of a correct load.
    model, processor = build_hpsv3_reward_model(
        base_model_path=resolve_weight_source(base_model_path, cache_dir=cache_dir),
        checkpoint_path=resolve_weight_source(checkpoint_path, cache_dir=cache_dir),
        torch_dtype=getattr(torch, torch_dtype),
        attn_implementation=attn_implementation,
    )
    image_processor = Qwen2VLImageProcessor(min_pixels=_HPSV3_PIXELS, max_pixels=_HPSV3_PIXELS)

    # `min_pixels == max_pixels` collapses Qwen2-VL's dynamic-resolution machinery to ONE square
    # size, which is what makes a single `target_size` meaningful at all. Probed with an arbitrary
    # input rather than assumed, and asserted square because the adapter compares a single int.
    h, w = smart_resize(
        512,
        512,
        factor=image_processor.patch_size * image_processor.merge_size,
        min_pixels=_HPSV3_PIXELS,
        max_pixels=_HPSV3_PIXELS,
    )
    assert h == w, (
        f"expected a square target size, got {h}x{w}. `target_size` is a single int by contract "
        f"(the adapter asserts `width_px >= target_size`), so a non-square `_HPSV3_PIXELS` needs "
        f"that contract widened first."
    )

    return dict(
        model=model,
        processor=processor,
        image_processor=image_processor,
        instruction=INSTRUCTION,
        suffix=prompt_with_special_token,
        target_size=int(h),
        checkpoint_layer_cls=GradientCheckpointingLayer,
    )


def _drop_unused_lm_head(model: nn.Module) -> int:
    """Delete the inherited-but-never-called ``lm_head``; return the bytes released.

    WHY THIS IS DEAD WEIGHT. ``Qwen2VLRewardModelBT`` subclasses
    ``Qwen2VLForConditionalGeneration`` for its trunk and then scores with its own head: the
    forward runs ``self.model(...) -> last_hidden_state -> self.rm_head(...)`` and never touches
    ``lm_head``. The vendored loader says the same from the other side -- its
    ``_IGNORABLE_MISSING_PREFIXES = ("lm_head.",)`` exists because the HPSv3 checkpoint does not
    carry that tensor at all, so what is resident is BASE Qwen2-VL-Instruct's language-modelling
    head, which was never part of the reward model.

    WHY IT IS WORTH 1.02 GiB. It is ``hidden_size x vocab_size`` = 3584 x 152064 = 545.0M
    parameters, and Qwen2-VL-7B-Instruct sets ``tie_word_embeddings: false`` -- so it is a SEPARATE
    tensor from ``embed_tokens`` rather than a view of it. That is exactly why the sharing is
    CHECKED rather than assumed: the 2B checkpoint ties them, and there this frees nothing.

    Call before ``.to(device)`` so the tensor is released on CPU and never reaches the GPU.

    ``delattr`` rather than a placeholder module because transformers supports precisely this:
    ``PreTrainedModel.get_output_embeddings`` opens with ``if not hasattr(self, "lm_head"): return
    None``. The ``_tied_weights_keys`` prune keeps a later ``tie_weights(recompute_mapping=True)``
    from naming a parameter that no longer exists -- inert today, since
    ``get_expanded_tied_weights_keys`` returns ``{}`` while the config says untied, and cheaper
    than the debugging session if a future checkpoint flips it.

    Args:
        model: The reward model, on CPU. MUTATED IN PLACE.

    Returns:
        Bytes released. 0 when there is no ``lm_head`` (a stub, or a transformers version that does
        not add one), and 0 when its weight shares storage with the input embeddings -- the module
        is dropped either way, but a tied weight is still held by ``embed_tokens``.
    """
    head = getattr(model, "lm_head", None)
    if head is None:
        return 0

    weight = getattr(head, "weight", None)
    shared = False
    if weight is not None:
        try:
            input_embeddings = model.get_input_embeddings()
        except (NotImplementedError, AttributeError):
            input_embeddings = None
        input_weight = getattr(input_embeddings, "weight", None)
        # `data_ptr`, not `is`: a tied head may hold a distinct Parameter object over the same
        # storage, and it is the STORAGE that determines whether dropping this frees anything.
        shared = input_weight is not None and int(input_weight.data_ptr()) == int(weight.data_ptr())
    freed = 0 if (weight is None or shared) else weight.numel() * weight.element_size()

    delattr(model, "lm_head")

    # An INSTANCE-level copy: `_tied_weights_keys` is a class attribute, so pruning it in place
    # would edit every other Qwen2-VL in the process.
    tied = getattr(model, "_tied_weights_keys", None)
    if isinstance(tied, dict) and any(k.startswith("lm_head.") for k in tied):
        model._tied_weights_keys = {k: v for k, v in tied.items() if not k.startswith("lm_head.")}

    return freed


def _drop_embed_tokens(model: nn.Module) -> int:
    """Delete the token-embedding table; return the bytes released.

    ONLY LEGAL ONCE EVERY SEQUENCE THIS JUDGE WILL EVER EMBED IS ALREADY EMBEDDED -- see
    ``HPSv3Loss._precompute_prompt_embeds``, which is the only caller. The table is the same
    3584 x 152064 = 545.0M parameters as ``lm_head``, so another **1.02 GiB** of resident bf16.

    WHY A FIXED PROMPT MAKES THIS POSSIBLE. The scored sequence is ``[chat template, image
    placeholders, rubric, <|Reward|>]``, and only the rubric's ``{text_prompt}`` slot varies. With
    ``prompt_source: "fixed"`` it does not vary either, so the ENTIRE ~900-token id list is one
    constant for the whole run -- which ``_build_input_ids`` already exploits by memoizing on
    ``(prompt, n_image_tokens)``. Embedding that constant once and keeping the (1, L, d) result
    makes the table dead weight, exactly as ``lm_head`` already is.

    WHY THE IMAGE HALF STILL WORKS. The image tokens are placeholders whose embeddings are
    OVERWRITTEN by the vision tower's output: ``Qwen2VLModel.forward`` does
    ``inputs_embeds.masked_scatter(image_mask, image_embeds)``. So their pre-scatter value is
    irrelevant, and the gradient path (pixel_values -> visual -> masked_scatter -> trunk) is
    untouched by this.

    WHY ``input_ids`` MUST STILL BE PASSED. Three consumers read it and none of them embed:
    ``get_placeholder_mask`` locates the image positions from ``input_ids ==
    config.image_token_id``, ``compute_3d_position_ids`` builds M-RoPE from it, and
    ``Qwen2VLRewardModelBT.forward`` pools the reward at ``input_ids == <|Reward|>``. Passing
    ``inputs_embeds`` ALONE would send the first down its ``input_ids is None`` branch, which
    re-embeds the image token to find it by value -- needing the very table this deletes.

    Verified against transformers 5.9: the only reads of the table are
    ``Qwen2VLModel.forward`` (guarded by ``inputs_embeds is None``), ``Qwen2VLTextModel.forward``
    (same guard, and its caller passes ``input_ids=None``), and ``get_placeholder_mask``'s
    ``input_ids is None`` branch. Supplying both arguments closes all three.

    Args:
        model: The reward model, on CPU. MUTATED IN PLACE.

    Returns:
        Bytes released, or 0 if there is no table to drop.

    Raises:
        AssertionError: The table cannot be located, so silently freeing nothing is not an option.
    """
    try:
        table = model.get_input_embeddings()
    except (NotImplementedError, AttributeError):
        table = None
    assert table is not None, (
        "could not locate the token-embedding table via `get_input_embeddings()`, so it cannot be "
        "dropped. This is reachable only from `fixed_prompts`, whose whole purpose is that saving "
        "-- failing here beats silently keeping 1.02 GiB while reporting a saving."
    )

    weight = getattr(table, "weight", None)
    freed = 0 if weight is None else weight.numel() * weight.element_size()
    # Through `set_input_embeddings` rather than `delattr`: the table is nested
    # (`model.language_model.embed_tokens`), and this is the accessor transformers gives for
    # reaching it without hard-coding that path -- which differs across model classes and versions.
    model.set_input_embeddings(None)
    return freed


class HPSv3Loss(nn.Module):
    """Negative HPSv3 human-preference score of rendered views against a text prompt.

    See documentation/reward-loss-design.md §2 for the judge conventions this follows, and why there is
    deliberately NO judge base class. Frozen and eval-pinned at the end of ``__init__``; the trainer
    additionally registers ``judges.<name>`` in ``_frozen_module_paths`` and asserts that at startup,
    which is an EXACT check (it observes ``requires_grad``) rather than a declared one.

    COST, per rank: ~15 GB of resident bf16 weights before any activation. ONE instance per RECIPE,
    which is what the ``judges:`` config block exists to guarantee -- constructing it per generator
    would build three in a DMD recipe.

    WHAT ``__init__`` TAKES vs WHAT ``forward`` TAKES, since the split is deliberate: ``__init__``
    holds what defines the MODEL and its input distribution (paths, ``bg_mode``, dtype); ``forward``
    holds what defines the SCALAR (``reduction``, ``view_reduction``, ``margin``) and what is a
    per-call memory/quality trade (the two checkpointing knobs, ``resample_mode``, ``antialias``).
    The consequence is the point: two losses in one recipe share ONE 7B instance while scoring with
    different reductions.

    Args:
        base_model_path:
            Local dir, HF repo id (``Qwen/Qwen2-VL-7B-Instruct``) or http(s) ``.zip``. NO DEFAULT: a missing path
            should be a ``TypeError`` at construction, not an assert on a ``None`` sentinel.
        checkpoint_path:
            Local path, ``hf://MizzenAI/HPSv3/HPSv3.safetensors``, or http(s) URL of the HPSv3
            ``.safetensors`` / ``.pth``. No default.
        cache_dir:
            Where remote weights are downloaded and cached. ``cache_dirs.AUTO`` (default) resolves to
            ``$LITO_CACHE_DIR/hpsv3``, falling back to ``artifacts/hpsv3``; a path is used as given.
            ``None`` -- "do not cache" -- is REJECTED here, unlike the encoders and the VAE: this
            model's ``from_pretrained`` keeps reading the directory after the fetch returns, so it
            cannot be a temp dir. A persistent SHARED cache is safe under DDP anyway --
            ``safe_fetch`` serializes writers, so exactly one of N ranks downloads the ~15 GB, and
            every restart reuses it.
        bg_mode:
            How the premultiplied inputs are composited before scoring; one of ``BG_MODES``.
            MATTERS MORE HERE THAN FOR CLIP, and is currently UNMEASURED: HPSv3 was trained on
            natural images, its rubric explicitly scores "Contextual Consistency" of the background,
            and a cutout on a black void is far off-distribution. ``"white"`` is a studio/product
            look, plausibly in-distribution for object-centric prompts -- but it is a guess, and
            measurement 1 of the plan's §12 is what should settle it.
        torch_dtype:
            The WEIGHT dtype, not an autocast setting: the vendored builder does
            ``from_pretrained(torch_dtype=...)`` then ``model.to(dtype)`` then
            ``rm_head.to(float32)``, so the backbone is bf16 and the reward head fp32. A ``str``
            because YAML cannot express ``torch.bfloat16``.
        attn_implementation:
            ``"sdpa"``, and NOT because flash-attn is unavailable -- it IS installed (2.8.3,
            ``is_flash_attn_2_available()`` is True). MEASURED on an 80 GB H100: switching to
            ``"flash_attention_2"`` saves **0.00 GB** at either checkpointing setting, because
            torch's sdpa already dispatches a flash kernel and the peak here is MLP-bound (the
            18944-wide intermediates are ~72% of the activations), not attention-bound. It does
            perturb the score (miu on a fixed input: -3.4861 sdpa vs -3.5159 flash), so flipping it
            would invalidate a measured ``margin`` for no memory gain. Exposed anyway, since that
            balance could change with a longer sequence.
        sanity_check:
            Run ``_sanity_check`` on the FIRST ``forward``, not in ``__init__`` -- unlike
            ``CLIPSimilarityLoss``, whose encoder is small enough to probe on CPU. A 7B CPU forward
            is minutes, and ``__init__`` runs before Lightning moves the module to its device.
        fixed_prompts:
            Declaring the COMPLETE set of prompts this judge will ever score buys **1.02 GiB** of
            resident weights per rank: each one's ~900-token sequence is embedded once at
            construction and the 545.0M-parameter embedding table is then deleted
            (``_precompute_prompt_embeds`` -> ``_drop_embed_tokens``). ``None`` (the default) keeps
            the table and scores any caption.

            SET THIS ONLY UNDER ``prompt_source: "fixed"``, and set it to that config's
            ``fixed_prompt``. Under ``prompt_source: "sample"`` the captions come from a dataset and
            cannot be enumerated, so this must stay ``None``.

            The failure mode is loud by construction: an undeclared prompt cannot be embedded at all
            and ``_score`` raises naming it, rather than scoring something subtly wrong.
    """

    def __init__(
        self,
        base_model_path: str,
        checkpoint_path: str,
        cache_dir: cache_dirs.CacheDirArg = cache_dirs.AUTO,
        bg_mode: str = "white",
        torch_dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        sanity_check: bool = True,
        fixed_prompts: T.Optional[T.Sequence[str]] = None,
    ):
        super().__init__()
        assert bg_mode in BG_MODES, f"unknown bg_mode {bg_mode!r}; valid: {list(BG_MODES)}"
        self.bg_mode = bg_mode
        self.torch_dtype = torch_dtype

        # `resolve_persistent_cache_dir`, not `resolve_cache_dir`: there is NO ephemeral option here,
        # so `cache_dir=None` ("do not cache") is rejected rather than silently cached anyway --
        # `from_pretrained` keeps reading this directory after the fetch returns, so it cannot be a
        # temp dir that gets deleted. `AUTO` (the default) asks the policy; a path wins over it.
        resolved_cache_dir = str(cache_dirs.resolve_persistent_cache_dir(cache_dir, kind="hpsv3"))
        built = _build_model(
            base_model_path=base_model_path,
            checkpoint_path=checkpoint_path,
            cache_dir=resolved_cache_dir,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
        )
        self.model = built["model"]
        #: Bytes released by ``_drop_unused_lm_head``, so the saving is readable rather than
        #: asserted. 0 on a tied checkpoint, or on a stub with no head.
        #:
        #: ABOVE THE `_build_model` SEAM, for the same reason `self.model.name` below is: that
        #: function is what every unit test monkeypatches, so a drop performed inside it would be
        #: untestable -- and the regression it guards against (a gigabyte silently coming back) is
        #: invisible until a run OOMs.
        self.dropped_lm_head_bytes = _drop_unused_lm_head(self.model)
        if self.dropped_lm_head_bytes > 0 and "dropped_lm_head" not in _WARNED:
            _WARNED.add("dropped_lm_head")
            print(
                f"[hpsv3] dropped the unused `lm_head` "
                f"({self.dropped_lm_head_bytes / 2**30:.2f} GiB of resident weights per rank). "
                f"`Qwen2VLRewardModelBT.forward` scores through `rm_head` and never calls it.",
                flush=True,
            )

        # Not nn.Modules, so plain attributes -- they must NOT enter the module graph, or
        # `state_dict` / `.to()` would try to walk a tokenizer.
        self._processor = built["processor"]
        self._image_processor = built["image_processor"]
        self._instruction = built["instruction"]
        self._suffix = built["suffix"]
        self._checkpoint_layer_cls = built["checkpoint_layer_cls"]
        self.target_size = int(built["target_size"])

        # The identity `LiToDiTMultiTrainer._share_judge_encoders` keys on, so an `hpsv3` judge and a
        # `paired_hps` judge in one recipe hold ONE ~16.6 GB backbone instead of two. That method's
        # key is `(type(module), module.name)`; `FeatureEncoder` already carries a `.name` and a bare
        # `nn.Module` does not, so the backbone is given one here.
        #
        # HERE rather than inside `_build_model`, deliberately: that function is the monkeypatch seam
        # every unit test replaces, so a key set inside it would be untestable -- and a regression
        # that dropped it would surface as gigabytes of silently duplicated weights, not an error.
        # Above the seam, the stub gets it too and `test_hpsv3_loss.py` pins the format.
        #
        # It names EVERY input that determines the weights, and no more: `cache_dir` is excluded
        # because the same weights are the same weights wherever they were downloaded to. That
        # completeness matters because sharing DISCARDS the recipient's own copy -- `_same_state_diff`
        # verifies the weights independently, but a key that under-specified them would make that
        # assert FIRE rather than let the two dedup.
        #
        # `name` is not a `Qwen2VL*` attribute, and `nn.Module.__setattr__` stores a plain string
        # normally (no `_parameters` / `_modules` bookkeeping), so this cannot collide with
        # transformers.
        self.model.name = f"hpsv3:{base_model_path}:{checkpoint_path}:{torch_dtype}:{attn_implementation}"

        self._image_token_id = int(self.model.config.image_token_id)
        self._pad_id = int(self._processor.tokenizer.pad_token_id)
        self._merge = int(self._image_processor.merge_size)
        #: `(prompt, n_image_tokens)` -> token id list. See `_build_input_ids`.
        self._ids_cache: T.Dict[T.Tuple[str, int], T.List[int]] = {}
        #: `(prompt, n_image_tokens)` -> index of the `_prompt_embed_<i>` buffer holding its already
        #: embedded token sequence. EMPTY unless `fixed_prompts` was declared, and non-empty is
        #: exactly the condition "the embedding table is gone" -- see `_precompute_prompt_embeds`.
        self._prompt_embed_index: T.Dict[T.Tuple[str, int], int] = {}

        # `reward_token="special"` pools the hidden state at this token, so there must be exactly
        # one of it per row -- enforced per prompt in `_build_input_ids`. See §2.6.
        special_ids = list(self.model.special_token_ids or [])
        assert len(special_ids) == 1, (
            f"expected exactly one HPSv3 reward token, got {special_ids!r}. The pooling in "
            f"Qwen2VLRewardModelBT.forward does `logits[mask].view(batch_size, -1)`, which silently "
            f"misaligns miu and sigma across samples if the count per row is not 1."
        )
        self._reward_token_id = int(special_ids[0])

        self._assert_no_attention_dropout()

        #: Bytes released by ``_drop_embed_tokens``, or 0 when ``fixed_prompts`` was not declared.
        self.dropped_embed_tokens_bytes = 0
        if fixed_prompts is not None:
            self.dropped_embed_tokens_bytes = self._precompute_prompt_embeds(fixed_prompts)
            # PART OF THE SHARING KEY, and load-bearing. `_share_judge_encoders` rebinds one judge's
            # `.model` onto another's whenever the two names match, and dropping the embedding table
            # CHANGES those weights -- so without this, a `fixed_prompts` judge and a plain one that
            # agree on every weight-determining argument would share, and whichever kept the plain
            # `_score` path would inherit a model that can no longer embed. Two judges declaring the
            # SAME prompts still share, which is the case worth having: they hold one trunk and their
            # own ~6 MB of pre-embedded rows.
            declared = ",".join(sorted({p for p, _ in self._prompt_embed_index}))
            self.model.name = f"{self.model.name}:noembed[{declared}]"
            if "dropped_embed_tokens" not in _WARNED:
                _WARNED.add("dropped_embed_tokens")
                print(
                    f"[hpsv3] pre-embedded {len(self._prompt_embed_index)} fixed prompt(s) and "
                    f"dropped the token-embedding table "
                    f"({self.dropped_embed_tokens_bytes / 2**30:.2f} GiB of resident weights per "
                    f"rank). Any prompt not in `fixed_prompts` will now fail at `_score`.",
                    flush=True,
                )

        # Installs `_gradient_checkpointing_func` and sets `layer.gradient_checkpointing = True` on
        # every layer. Unconditional, because the per-call knob is a `forward` argument and this only
        # puts the machinery in place -- the GATE is `layer.training`, which is what we flip. §2.3.
        self.model.gradient_checkpointing_enable()

        # Frozen + eval here, explicitly. `build_hpsv3_reward_model` already does both; repeating it
        # costs nothing and means this holds if the vendored builder ever changes.
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        self._sanity_check_pending = bool(sanity_check)

    # ------------------------------------------------------------------
    # Construction-time checks
    # ------------------------------------------------------------------
    def _assert_no_attention_dropout(self):
        """Assert no config-level attention dropout, which would break gradient checkpointing.

        LOAD-BEARING, not defensive. It is the single guarantee behind THREE separate mechanisms,
        each of which runs the plain layer forward under a ``training`` flag that may differ from the
        one its checkpointed forward saw:

          1. ``_arm_per_layer_checkpointing`` deliberately never restores the flag, so a later call
             can change it before an earlier call's recompute runs.
          2. ``PairedHPSv3Loss.forward`` flips it mid-forward -- off for the gradient-free reference
             side, on for the scored side.
          3. Two judges SHARING one backbone (``_SHAREABLE_JUDGE_MODULES``) may disagree about
             ``use_per_layer_grad_checkpoint`` entirely.

        All three are safe only because the layer forward is bit-identical in both modes, which is
        what this asserts. Do not soften it to a warning.

        Per-layer checkpointing recomputes the plain layer forward during BACKWARD, and that recompute
        reads ``self.training`` again -- so a nonzero attention dropout combined with a ``training``
        flag that differs between the two passes silently produces wrong gradients.

        Raises:
            AssertionError: Any config exposes a nonzero ``attention_dropout``.
        """
        config = self.model.config
        candidates = [("config", config)]
        for name in ("text_config", "vision_config"):
            sub = getattr(config, name, None)
            if sub is not None:
                candidates.append((f"config.{name}", sub))
        offenders = [
            f"{name}.attention_dropout={float(getattr(cfg, 'attention_dropout', 0.0))}"
            for name, cfg in candidates
            if float(getattr(cfg, "attention_dropout", 0.0)) != 0.0
        ]
        assert not offenders, (
            f"HPSv3Loss requires a deterministic score, but {offenders} is nonzero. With per-layer "
            f"gradient checkpointing the layer forward runs twice (once in forward, once during the "
            f"backward recompute), so a stochastic attention would make the two disagree."
        )

    # ------------------------------------------------------------------
    # Gradient checkpointing (see §2.3 -- the silent-eval trap)
    # ------------------------------------------------------------------
    def _arm_per_layer_checkpointing(self, enabled: bool):
        """Gate transformers' per-layer activation recompute for THIS call.

        transformers gates on ``layer.gradient_checkpointing and layer.training``
        (``GradientCheckpointingLayer.__call__``). ``__init__`` set the first half; this sets the
        second. So a judge pinned to ``eval()`` -- which this one must be, its ranknet head has
        ``Dropout(0.05)`` -- otherwise gets NO checkpointing at all, silently, and a 7B backward over
        ~900 tokens per view does not fit.

        Sets the LAYER's OWN ``training`` attribute, never ``.train()``: that would recurse into
        children and re-enable their Dropout. ``Qwen2VLDecoderLayer`` holds no Dropout of its own,
        and its attention reads the ATTENTION module's flag (a child, left False), so the score stays
        deterministic -- which ``_assert_deterministic`` verifies rather than trusting.

        DELIBERATELY NOT UNDONE afterwards. With ``use_reentrant=False`` the recompute happens during
        BACKWARD, after ``forward`` has returned, and it re-runs the plain layer forward -- which
        reads ``self.training`` again. Restoring the flag in a ``finally`` would run the recompute
        under a DIFFERENT mode than the forward. The trainer's per-step ``.eval()`` re-pin
        (``_frozen_module_paths``) clears it between steps and the next ``forward`` re-arms, which is
        also why no ``train()`` override is needed.

        Both branches are set, not just the enabling one, so the state is idempotent: a previous call
        with the flag on cannot leak into a later call that asked for it off.

        SHARED MODEL. Under ``_SHAREABLE_JUDGE_MODULES`` two judges may hold the SAME ``self.model``,
        so this mutates layers the other judge also uses. That needs no coordination and the two are
        free to disagree about ``use_per_layer_grad_checkpoint``, because the gate is evaluated at
        FORWARD time: ``GradientCheckpointingLayer.__call__`` either enters
        ``_gradient_checkpointing_func`` and plants a recompute node in the graph, or it does not, and
        nothing re-reads the flag to decide. So each judge's forward gets exactly the checkpointing it
        asked for, and a later judge flipping the flag cannot retroactively un-checkpoint an earlier
        one's graph.

        What the later flip DOES reach is the earlier graph's recompute, which re-runs the plain layer
        forward at backward time and reads whatever ``training`` is by then. That is a no-op for the
        reason ``_assert_no_attention_dropout`` exists -- see it, and note this is the same residual
        that ``PairedHPSv3Loss.forward`` already relies on when it flips the flag mid-forward, sharing
        or not.

        Args:
            enabled: Whether per-layer recompute should be active for this call.
        """
        for m in self.model.modules():
            if isinstance(m, self._checkpoint_layer_cls):
                m.training = bool(enabled)

    # ------------------------------------------------------------------
    # Background compositing
    # ------------------------------------------------------------------
    def _draw_background(
        self,
        num_samples: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Draw the background to composite over, one value per sample.

        PER SAMPLE, not per view and not per batch. Per view would make the judge see a different
        background for each view of one object, adding a nuisance the generator cannot control. Per
        batch would correlate every sample in a step and buy a weaker signal for the same compute.

        Deliberately NOT rank-synced: a per-sample nuisance that does not change the graph, so ranks
        may draw independently (same reasoning as ``DMDLoss._sample_t``).

        Duplicated from ``CLIPSimilarityLoss`` rather than shared. It is fifteen lines of switch, and
        a shared helper would couple two unrelated judges whose right answer for ``bg_mode`` is
        probably different -- CLIP's ``random_gray`` is measured, this one's ``white`` is a guess.

        Args:
            num_samples: Batch size ``b``.
            device: Device to draw on.
            dtype: dtype of the images this will be composited against.

        Returns:
            (b, 1, 1, 1, c) with ``c`` either 1 (a gray level) or 3 (an RGB colour), broadcastable
            against (b, q, h, w, 3) for any ``q`` / ``h`` / ``w``.
        """
        shape = (num_samples, 1, 1, 1, 1)
        # Drawn in fp32 then cast: `torch.rand` in a reduced dtype quantizes the draw for no reason,
        # and the cast is 1-3 floats per sample.
        if self.bg_mode == "black":
            bg = torch.zeros(shape, device=device)
        elif self.bg_mode == "white":
            bg = torch.ones(shape, device=device)
        elif self.bg_mode == "gray":
            bg = torch.full(shape, 0.5, device=device)
        elif self.bg_mode == "random_gray":
            bg = torch.rand(shape, device=device)
        elif self.bg_mode == "random_rgb":
            bg = torch.rand((num_samples, 1, 1, 1, 3), device=device)
        else:
            raise NotImplementedError(f"unknown bg_mode {self.bg_mode!r}")
        return bg.to(dtype)  # (b, 1, 1, 1, 1) or (b, 1, 1, 1, 3)

    @staticmethod
    def _composite(
        premultiplied_rgb: torch.Tensor,
        alpha: torch.Tensor,
        bg: torch.Tensor,
    ) -> torch.Tensor:
        """Composite a premultiplied render over a background.

        The over-operator with a PREMULTIPLIED source is ``out = src + (1 - a) * bg``. No division,
        so it is numerically stable exactly at the object edge where ``alpha -> 0`` -- which is why
        this judge takes premultiplied rgb + alpha rather than straight rgb. ``render_gaussians``
        produces no straight render anyway, and recovering one means dividing by alpha.

        A method rather than two inline expressions because ``PairedHPSv3Loss`` composites TWO sides
        against one draw, and the two must agree exactly or the background difference itself enters
        the comparison. Mirrors ``CLIPSimilarityLoss._composite``.

        Args:
            premultiplied_rgb: (b, q, h, w, 3) in [0, 1], premultiplied on black.
            alpha: (b, q, h, w, 1) in [0, 1].
            bg: (b, 1, 1, 1, 1) or (b, 1, 1, 1, 3), from ``_draw_background``.

        Returns:
            (b, q, h, w, 3) composited, in [0, 1].
        """
        return premultiplied_rgb + (1.0 - alpha) * bg  # (b, q, h, w, 3)

    # ------------------------------------------------------------------
    # Prompt tokenization
    # ------------------------------------------------------------------
    def _build_input_ids(self, prompt: str, n_image_tokens: int) -> T.List[int]:
        """Chat-template the prompt and expand the image placeholder to ``n_image_tokens`` copies.

        MEMOIZED on ``(prompt, n_image_tokens)``. The rubric is ~650 tokens and constant, the grid is
        fixed at 256 tokens (§2.1), and a fixed prompt makes this identical for the whole run -- so
        without a memo this pays a chat-template render plus a tokenize plus a 900-element Python
        loop per image per step, for a result that never changes.

        Args:
            prompt:
                The caption to score against, substituted into the rubric's ``{text_prompt}``.
            n_image_tokens:
                How many image tokens this image occupies (``grid.prod() / merge**2``).

        Returns:
            The token ids, as a plain list so the cache is device- and dtype-free.

        Raises:
            AssertionError: The template did not produce exactly one reward token, or the image
                placeholder did not expand to exactly ``n_image_tokens``.
        """
        key = (prompt, n_image_tokens)
        cached = self._ids_cache.get(key, None)
        if cached is not None:
            return cached

        message = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "placeholder"},
                    {"type": "text", "text": self._instruction.format(text_prompt=prompt) + self._suffix},
                ],
            }
        ]
        text = self._processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
        if isinstance(text, list):
            text = text[0]
        ids = self._processor.tokenizer(text, return_tensors=None)["input_ids"]

        expanded: T.List[int] = []
        for tid in ids:
            if tid == self._image_token_id:
                expanded.extend([self._image_token_id] * n_image_tokens)
            else:
                expanded.append(tid)

        # §2.6. `Qwen2VLRewardModelBT.forward` pools with `logits[mask].view(batch_size, -1)`, which
        # loses which sample each masked row came from. Two reward tokens in one row (a caption
        # containing the literal `<|Reward|>` -- it is an ADDED SPECIAL TOKEN, so the tokenizer
        # matches it in text) silently misaligns miu and sigma ACROSS samples; zero gives an opaque
        # view error. Unreachable under a fixed prompt, live the moment captions from a DB land.
        n_reward = expanded.count(self._reward_token_id)
        assert n_reward == 1, (
            f"prompt produced {n_reward} `<|Reward|>` tokens, expected exactly 1. A caption "
            f"containing that literal string would do this, and the model's pooling would then mix "
            f"miu and sigma across samples with no error. Prompt: {prompt!r}"
        )
        n_img = expanded.count(self._image_token_id)
        assert n_img == n_image_tokens, (
            f"image placeholder expanded to {n_img} tokens, expected {n_image_tokens}. The chat "
            f"template emitted {n_img // max(n_image_tokens, 1)} image placeholders rather than 1, "
            f"so the text stream and the vision tower's output would desync."
        )

        self._ids_cache[key] = expanded
        return expanded

    # ------------------------------------------------------------------
    # Fixed-prompt pre-embedding (so the 1.02 GiB table can go)
    # ------------------------------------------------------------------
    def _probe_image_token_count(self) -> int:
        """How many image tokens one image occupies -- PROBED, not derived.

        ``_score`` computes this per image from the grid the processor returns, and a precomputed
        prompt embedding is keyed on it, so the two must agree EXACTLY. Redoing the patch/merge
        arithmetic here would be a second implementation of it, free to drift; running the real
        preprocessor on a dummy frame is the same call the real path makes. Constant across images
        because ``min_pixels == max_pixels`` pins one square size -- see ``_build_model``.

        Returns:
            The per-image token count (256 at 448 px, patch 14, merge 2).
        """
        probe = torch.zeros((1, 3, self.target_size, self.target_size))  # (1, 3, h, w)
        out = self._image_processor.preprocess_tensor(probe, do_rescale=False)
        grid = out["image_grid_thw"].view(3)  # (3,)
        return int(grid.prod().item()) // (self._merge**2)

    @torch.no_grad()
    def _precompute_prompt_embeds(self, prompts: T.Sequence[str]) -> int:
        """Embed each declared prompt's token sequence once, then delete the embedding table.

        THE TRADE: one (L, d) tensor per prompt -- ~6 MB at L 900, d 3584, bf16 -- in exchange for
        the 545.0M-parameter table, i.e. **1.02 GiB**. See ``_drop_embed_tokens`` for why the image
        half of the sequence is unaffected and why ``input_ids`` must still be passed.

        WHAT MAKES THIS SAFE IS THE FAILURE MODE, not the arithmetic: after this runs, a prompt that
        was not declared cannot be embedded at all, and ``_score`` raises naming it. The alternative
        -- embedding lazily on first use and dropping the table afterwards -- would hold the table
        through step 0, which is the step that OOMs.

        Args:
            prompts:
                Every prompt this judge will ever be asked to score. Duplicates are collapsed.
                ``_SANITY_PROMPT`` is added unconditionally: ``_sanity_check`` runs on the FIRST
                forward, i.e. after the table is gone, and scores with its own prompt -- so omitting
                it would silently turn ``fixed_prompts`` into "and also break the sanity check".

        Returns:
            Bytes released by dropping the table.
        """
        n_image_tokens = self._probe_image_token_count()
        table = self.model.get_input_embeddings()
        device = table.weight.device

        rows: T.List[torch.Tensor] = []
        for prompt in dict.fromkeys([*prompts, _SANITY_PROMPT]):  # ordered dedup
            ids = self._build_input_ids(prompt=prompt, n_image_tokens=n_image_tokens)
            row = table(torch.tensor(ids, dtype=torch.long, device=device))  # (L, d)
            self._prompt_embed_index[(prompt, n_image_tokens)] = len(rows)
            rows.append(row.detach().clone())

        # `persistent=False`: rebuildable from the config, so it has no business in a checkpoint --
        # and `_share_judge_encoders` compares two judges' state_dicts, which must not diverge on a
        # cache. Buffers (not plain attributes) so `.to(device)` carries them with the model.
        for i, row in enumerate(rows):
            self.register_buffer(f"_prompt_embed_{i}", row, persistent=False)
        # The PAD embedding too. `_score` right-pads to the longest row, so with prompts of unequal
        # length the pad positions need a value; zeros would make the padded rows a DIFFERENT input
        # from the un-dropped path. They are masked out by `attention_mask` and cannot reach the
        # reward token, so this is belt and braces -- kept because "masked, so it does not matter"
        # stops being true the moment the pad side or the pooling changes.
        pad = table(torch.tensor([self._pad_id], dtype=torch.long, device=device))  # (1, d)
        self.register_buffer("_pad_embed", pad.detach().clone(), persistent=False)

        return _drop_embed_tokens(self.model)

    def _prompt_inputs_embeds(
        self,
        prompts: T.Sequence[str],
        n_image_tokens: T.Sequence[int],
        lengths: T.Sequence[int],
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Assemble the padded ``inputs_embeds`` for one scored batch from the precomputed rows.

        Args:
            prompts: Length ``n``, one per image.
            n_image_tokens: Length ``n``, each image's token count -- part of the cache key.
            lengths: Length ``n``, the unpadded id-list length of each row.
            max_len: Width to pad to; matches the ``input_ids`` built alongside.
            device: Device of the scored batch.
            dtype: The model's dtype.

        Returns:
            (n, max_len, d), the embedded token sequences, pad positions filled with the pad
            embedding. The image placeholders' values are irrelevant -- ``Qwen2VLModel.forward``
            overwrites them via ``masked_scatter`` with the vision tower's output.

        Raises:
            AssertionError: A prompt (or an image token count) was not declared in ``fixed_prompts``.
        """
        pad = self._pad_embed.to(device=device, dtype=dtype).view(1, 1, -1)  # (1, 1, d)
        embeds = pad.expand(len(prompts), max_len, -1).clone()  # (n, max_len, d)
        for i, (prompt, n_tok, length) in enumerate(zip(prompts, n_image_tokens, lengths, strict=True)):
            idx = self._prompt_embed_index.get((prompt, n_tok))
            assert idx is not None, (
                f"prompt {prompt!r} at {n_tok} image tokens was not declared in `fixed_prompts`, and "
                f"the token-embedding table has been dropped to save "
                f"{self.dropped_embed_tokens_bytes / 2**30:.2f} GiB -- so it cannot be embedded now. "
                f"Declared: {sorted({p for p, _ in self._prompt_embed_index})}. Either add it, or "
                f"unset `fixed_prompts` to restore the table and the ability to score any caption. "
                f"(A mismatch in the TOKEN COUNT rather than the text means the render reached the "
                f"judge at a different resolution than construction probed: declared counts "
                f"{sorted({t for _, t in self._prompt_embed_index})}.)"
            )
            embeds[i, :length] = getattr(self, f"_prompt_embed_{idx}").to(device=device, dtype=dtype)
        return embeds  # (n, max_len, d)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _score(
        self,
        images_bchw: torch.Tensor,
        prompts: T.Sequence[str],
        resample_mode: str = "bicubic",
        antialias: bool = True,
    ) -> torch.Tensor:
        """Score premultiplied-and-composited images against their prompts.

        Args:
            images_bchw:
                (n, 3, h, w) in [0, 1], channels-FIRST, already composited over a background.
            prompts:
                Length ``n``, one per image (already expanded over views by the caller).
            resample_mode:
                ``"bilinear"`` | ``"bicubic"``, forwarded to the vendored preprocessor.
            antialias:
                Forwarded to the vendored preprocessor. See ``forward``.

        Returns:
            (n, 2) fp32, ``[miu, sigma]`` per image.

        Raises:
            AssertionError: The model's pooled output is not (n, 2).
        """
        device = images_bchw.device
        model_dtype = next(self.model.parameters()).dtype

        pixel_values_list, grid_list, ids_list, n_token_list = [], [], [], []
        for img, prompt in zip(images_bchw, prompts, strict=True):
            # ONE IMAGE PER CALL, and this is not a missed batching opportunity. The vendored
            # `_preprocess_differentiable` only duplicates the single frame into the temporal patch
            # pair when B == 1; at B == 2 it packs the two images as the two TEMPORAL FRAMES of one
            # video and returns shapes IDENTICAL to B == 1, so the mistake is undetectable
            # downstream (B >= 3 at least raises). See §2.2 and
            # tests/lito/models/test_hpsv3_image_processor.py, which pins that behaviour.
            #
            # `do_rescale=False` because the input is already [0, 1], not [0, 255].
            out = self._image_processor.preprocess_tensor(
                img.unsqueeze(0),  # (1, 3, h, w)
                do_rescale=False,
                resample_mode=resample_mode,
                antialias=antialias,
            )
            pv = out["pixel_values"].to(model_dtype)  # (n_patch, patch_dim), carries grad
            grid = out["image_grid_thw"].view(3).to(device)  # (3,)
            n_image_tokens = int(grid.prod().item()) // (self._merge**2)
            pixel_values_list.append(pv)
            grid_list.append(grid)
            n_token_list.append(n_image_tokens)
            ids_list.append(self._build_input_ids(prompt=prompt, n_image_tokens=n_image_tokens))

        # Right-pad. The pad side is irrelevant because pooling is by TOKEN ID
        # (`reward_token="special"`), not by position -- unlike a `reward_token="last"` model, where
        # right padding would read the reward off a pad token.
        n = len(ids_list)
        max_len = max(len(x) for x in ids_list)
        input_ids = torch.full((n, max_len), self._pad_id, dtype=torch.long, device=device)  # (n, L)
        attention_mask = torch.zeros((n, max_len), dtype=torch.long, device=device)  # (n, L)
        for i, ids in enumerate(ids_list):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[i, : len(ids)] = 1

        # The standard Qwen2-VL multi-image convention: all patches concatenated, one grid row per
        # image. The vision tower splits by `image_grid_thw` and the merged embeds are scattered into
        # the `<|image_pad|>` positions IN ORDER -- which is only safe because every image has
        # exactly the same token count (guaranteed by `min_pixels == max_pixels`, §2.1).
        pixel_values = torch.cat(pixel_values_list, dim=0)  # (sum_i n_patch, patch_dim)
        image_grid_thw = torch.stack(grid_list, dim=0)  # (n, 3)

        # BOTH `input_ids` and `inputs_embeds` when the prompts were pre-embedded, never embeds
        # alone: the ids still locate the image placeholders and the reward token, and the paths that
        # would recover those from the embeddings need the table this mode deleted. See
        # `_drop_embed_tokens`. `None` here is the untouched original path -- the model embeds the
        # ids itself.
        inputs_embeds = None
        if self._prompt_embed_index:
            inputs_embeds = self._prompt_inputs_embeds(
                prompts=prompts,
                n_image_tokens=n_token_list,
                lengths=[len(ids) for ids in ids_list],
                max_len=max_len,
                device=device,
                dtype=model_dtype,
            )  # (n, L, d)

        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            inputs_embeds=inputs_embeds,
        )["logits"]  # (n, output_dim)

        # Catches the §2.6 pooling misalignment from the OTHER side: two reward tokens per row would
        # make this (n, 4). `_build_input_ids` asserts the input; this asserts the output.
        assert logits.shape == (n, 2), (
            f"expected pooled logits of shape {(n, 2)} = (n, [miu, sigma]), got "
            f"{tuple(logits.shape)}. A width that is a MULTIPLE of 2 means more than one "
            f"`<|Reward|>` token per row reached the pooling; see `_build_input_ids`."
        )
        # fp32 for the objective. `rm_head` is already fp32 (the vendored builder forces it), so this
        # is normally a no-op -- kept so the loss dtype does not depend on that staying true.
        return logits.float()  # (n, 2)

    # ------------------------------------------------------------------
    # First-forward sanity check
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sanity_check(
        self,
        device: torch.device,
        dtype: torch.dtype,
        resample_mode: str,
        antialias: bool,
    ):
        """Assert the judge is finite, discriminating and deterministic, and PRINT its scale.

        Runs on the FIRST ``forward`` rather than in ``__init__``, because ``__init__`` runs on CPU
        before Lightning moves the module and a 7B CPU forward is minutes. Costs two 7B forwards of
        two sequences each, once per process.

        WHAT IT CATCHES, and why it is not an ordering assert. ``CLIPSimilarityLoss._sanity_check``
        can assert "an image scored against itself gives ~1.0" because a cosine similarity has a
        known fixed point. HPSv3's ``miu`` has no a-priori value for any input, so any ordering claim
        here would be a guess dressed as an assert. What it must catch is the failure this repo has
        actually seen: a silently CONSTANT score -- a bad checkpoint remap, a missing ``<|Reward|>``,
        the wrong pooling -- which does not crash, does not move the loss curve, and trains on
        nothing. So: finite, and the two scores differ. The expected ordering (noise should score
        lower) is a warning, not an assert.

        THE PRINT is why this runs at all in the happy path: ``miu``'s scale and the resolved sequence
        length are the two numbers needed to set ``margin`` and read the cost, and neither is knowable
        in advance. Printed on every rank, once per process -- the judge has no rank to gate on, and
        one line is cheaper than not having the number.

        Args:
            device: Device the real inputs live on.
            dtype: dtype of the real inputs.
            resample_mode: Forwarded to ``_score``, so the check exercises the configured path.
            antialias: Forwarded to ``_score``.

        Raises:
            AssertionError: A score is non-finite, the two scores are indistinguishable, or the
                model is not deterministic.
        """
        size = self.target_size
        # A FLAT field and uniform noise, chosen because they differ in every marginal statistic as
        # well as spatially. An earlier version used a linear ramp instead of the flat field, which
        # was a poor probe: `linspace(0, 1)` and `rand()` have the SAME marginal distribution, so
        # they are separable only by spatial structure -- a needlessly strong requirement for a check
        # whose job is merely to catch a CONSTANT model.
        flat = torch.full((3, size, size), 0.5, device=device, dtype=dtype)  # (3, h, w) no detail
        noise = torch.rand((3, size, size), device=device, dtype=dtype)  # (3, h, w) all detail
        imgs = torch.stack([flat, noise], dim=0)  # (2, 3, h, w)
        prompts = [_SANITY_PROMPT, _SANITY_PROMPT]

        first = self._score(imgs, prompts, resample_mode=resample_mode, antialias=antialias)  # (2, 2)
        second = self._score(imgs, prompts, resample_mode=resample_mode, antialias=antialias)  # (2, 2)

        assert torch.isfinite(first).all(), f"HPSv3 returned a non-finite score: {first.tolist()}"

        miu_flat, miu_noise = float(first[0, 0]), float(first[1, 0])
        assert abs(miu_flat - miu_noise) > 1e-3, (
            f"HPSv3 scored a flat gray field ({miu_flat:.6f}) and uniform noise "
            f"({miu_noise:.6f}) identically, so it is returning a near-CONSTANT reward. This loss "
            f"would be silently flat and train on nothing. Check that the HPSv3 checkpoint actually "
            f"loaded (build_hpsv3_reward_model verifies keys strictly) and that the tokenizer has "
            f"the `<|Reward|>` special token."
        )

        if not torch.equal(first, second):
            # Only on failure: name the offenders, so the message is actionable rather than just
            # "non-deterministic". See `_arm_per_layer_checkpointing` for why any module left in
            # training mode is a live hazard rather than a cosmetic one.
            suspects = [
                f"{name}: {type(m).__name__}(p={getattr(m, 'p', getattr(m, 'drop_prob', '?'))})"
                for name, m in self.named_modules()
                if m.training and (getattr(m, "p", 0) or getattr(m, "drop_prob", 0))
            ]
            raise AssertionError(
                f"HPSv3 is NOT deterministic: scoring the same input twice gave "
                f"{first.tolist()} then {second.tolist()} (max diff "
                f"{float((first - second).abs().max()):.3e}). Per-layer gradient checkpointing "
                f"recomputes the layer forward during the backward, so a stochastic module makes the "
                f"two passes disagree and the gradient is wrong. Modules left in training mode with "
                f"a nonzero dropout: {suspects or 'none found -- suspect a non-deterministic kernel'}"
            )

        if miu_noise > miu_flat:
            print(
                f"[hpsv3] WARNING: uniform noise scored HIGHER ({miu_noise:.4f}) than a flat gray "
                f"field ({miu_flat:.4f}). Not necessarily a bug -- neither is a natural image, and "
                f"HPSv3 has no reason to prefer either -- but worth a look if the reward never moves.",
                flush=True,
            )
        # One prompt was scored, so the cache holds exactly one entry.
        seq_len = max(len(v) for v in self._ids_cache.values())
        print(
            f"[hpsv3] sanity check OK. miu(flat)={miu_flat:.4f} miu(noise)={miu_noise:.4f} "
            f"sigma={float(first[0, 1]):.4f} | target_size={size} seq_len={seq_len} tokens "
            f"| set `margin` from the miu scale and `weight` from grad_x1_norm (plan §12).",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        premultiplied_rgb: torch.Tensor,
        alpha: torch.Tensor,
        prompts: T.Sequence[str],
        reduction: str = "mean",
        view_reduction: str = "mean",
        margin: T.Optional[float] = None,
        resample_mode: str = "bicubic",
        antialias: bool = True,
        use_per_layer_grad_checkpoint: bool = False,
        use_forward_grad_checkpoint: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """Negative HPSv3 preference score of every view, as a loss.

        Args:
            premultiplied_rgb:
                (b, q, h, w, 3) in [0, 1], premultiplied on black, channels-LAST, WITH gradient --
                the views being scored. Channels-last because it is exactly what ``ctx.render``
                returns, so the adapter passes it through unreshaped; the (b, q) -> (b*q) flatten
                belongs to whoever owns the reduction over views, i.e. this class.
            alpha:
                (b, q, h, w, 1) in [0, 1].
            prompts:
                Length ``b`` -- ONE caption per SAMPLE, shared by that sample's ``q`` views. Length
                ``b`` and not ``b*q`` on purpose: a caption describes an object, not a viewpoint.
            reduction:
                ``"mean"`` -> (,); ``"per_sample"`` -> (b,). ``per_sample`` is what a future
                best-of-k selection or a GRPO advantage needs, so the vocabulary is fixed now rather
                than retrofitted. NOTE the framework's adapters hard-code ``"mean"``:
                ``_compute_phase_loss`` logs every key a loss returns, and a (b,) loss would break
                ``self.log``.
            view_reduction:
                How the per-view scores collapse. NAMED BY MEANING rather than by arithmetic --
                see ``VIEW_REDUCTIONS`` for why ``min`` / ``max`` would be a trap.
                  ``"mean"`` -- average over scored views, the plain quality objective.
                  ``"worst_view"`` -- the LOWEST ``miu`` per sample, i.e. "the worst view a human
                    would see". Needs a LOWER ``margin`` than ``"mean"`` does; a margin set for
                    one and used with the other either never binds or never releases.
                  ``"best_view"`` -- the HIGHEST ``miu`` per sample. DISCOURAGED: it scores the
                    view that already needs the least work. Present so the vocabulary is
                    identical across all three judges rather than nearly so.
                ``"min"`` is still accepted as the pre-rename spelling of ``"worst_view"``; see
                ``VIEW_REDUCTION_ALIASES``.
            margin:
                ``None`` -> the loss is ``-miu``, which always pulls harder. A float ->
                ``relu(margin - miu)``, which stops pushing once the views are as good as the data
                is. ``miu`` is an UNBOUNDED Bradley-Terry logit whose scale is unknown until the
                first run, so this cannot be set in advance -- read ``hps_score`` at step 0.
                ``PairedHPSv3Loss`` exists partly to remove that problem: there the reference score
                IS the margin. It matters MORE here than for CLIP: over-optimizing a preference
                model is the canonical ReFL failure (saturated, oversharpened output). Applied
                AFTER the view reduction -- reducing first means "penalize if the worst view is
                below margin", while hinging first and then taking the smallest per-view PENALTY
                would select the least-penalized view and invert the intent.
            resample_mode:
                ``"bicubic"`` (default) | ``"bilinear"``, how the vendored preprocessor resizes to
                ``target_size``. Bicubic matches HPSv3's own non-differentiable PIL eval path.
            antialias:
                Antialias that resize. Default True. Both knobs are NO-OPS when the render already
                arrives at ``target_size``, which is what the shipped config does; they exist because
                the splat itself aliases, so rendering high and downsampling properly may beat
                rendering at 448 -- an open measurement (plan §12 item 4).
            use_per_layer_grad_checkpoint:
                Recompute each transformer layer during the backward instead of holding its
                activations: peak goes from ``N*A`` to ``N*B + A_layer``. **Turn this ON.** MEASURED
                on an 80 GB H100 at b=1, q=3, 448², seq_len 792: activations go from **15.11 GB to
                1.53 GB** (9.9x), and it is gradient-transparent -- on identical input the loss is
                bitwise unchanged and ``cos(grad_off, grad_on) = 0.99981`` against a
                same-config-twice noise floor of ``0.99986``, i.e. the residual is bf16 reduction
                nondeterminism in the backward, not the recompute. (No contradiction with
                ``_sanity_check``'s ``torch.equal``: the FORWARD is exactly reproducible.) The
                default is False only because that is the framework's "do nothing extra"; every real
                config should set it. See ``_arm_per_layer_checkpointing`` for why this cannot simply
                be ``gradient_checkpointing_enable()``.
            use_forward_grad_checkpoint:
                Recompute this whole ``_score`` during the backward. Saves nothing WITHIN one call
                (a single segment re-materializes the full activation set during its recompute); what
                it buys is ACROSS calls -- with ``N`` judge calls per step, peak goes from ``N*A`` to
                ``N*I + A``. So it helps when several losses share this judge, or as the fallback if
                per-layer checkpointing is ever unavailable. Default False, and at the one-call-per-
                step this framework does, leaving it False is correct. Composes with the knob above.

        Returns:
            dict with:
                loss:
                    (,) or (b,). A quantity to MINIMIZE -- every loss in this framework is, and
                    returning a score instead inverts the objective, which produces a
                    plausible-looking curve with a diverging model.
                hps_score:
                    (,) detached mean ``miu``. THE number to read: it is interpretable on its own,
                    unlike the negated-or-hinged loss.
                hps_score_worst_view:
                    (,) detached mean over samples of the per-sample MINIMUM over views. Reported
                    even under ``view_reduction="mean"``, because "the average view is fine and one
                    view is broken" is a failure the mean hides.
                hps_sigma:
                    (,) detached mean of the Bradley-Terry uncertainty head. Free, and a rising
                    sigma is the early signature of the judge being pushed off-distribution, i.e.
                    reward hacking.
                avg_bg_value:
                    (,) detached MEAN of the background level drawn this call, so a stuck or
                    degenerate ``bg_mode`` is visible in the logs.
                bg_color:
                    (b, 1, 1, 1, c) detached, the ACTUAL draw. Non-scalar, so ``_keep_scalars`` drops
                    it before the metrics reach ``self.log`` -- it is here for tests and for
                    reproducing a render, which is exactly what that filter exists to allow.

        Raises:
            NotImplementedError: On an unknown ``reduction``.
            AssertionError: On mismatched shapes, an unknown ``view_reduction``, or
                ``len(prompts) != b``.
        """
        # The trainer's `train()` override re-pins every declared-frozen path, so in a real run this
        # is already False and the guard makes the call free. Must precede the arming below: `eval()`
        # recurses and would clear the flags we are about to set.
        if self.training:
            self.eval()
        self._arm_per_layer_checkpointing(use_per_layer_grad_checkpoint)

        assert premultiplied_rgb.ndim == 5, (
            f"expected (b, q, h, w, 3) channels-last input, got {tuple(premultiplied_rgb.shape)}"
        )
        assert premultiplied_rgb.shape[:4] == alpha.shape[:4], (
            f"alpha {tuple(alpha.shape)} does not match premultiplied_rgb "
            f"{tuple(premultiplied_rgb.shape)} over (b, q, h, w)"
        )
        b, q = premultiplied_rgb.shape[:2]
        assert len(prompts) == b, (
            f"got {len(prompts)} prompts for {b} samples. ONE prompt per SAMPLE, not per view. "
            f"Under a grouped rollout the render's leading dim is b*group_size, so the adapter must "
            f"repeat_interleave the captions the same way `ctx.gt_views` repeats the GT views -- "
            f"otherwise object A's render is scored against object B's caption, which does not crash "
            f"and does not show up in the loss curve."
        )
        # UP FRONT, not in the reduction branch below: this is a typo check, and finding it after a
        # 7B forward has already run wastes the whole call. Matches `CLIPSimilarityLoss`, which has
        # always asserted here; the unreachable `else` below stays as belt and braces.
        #
        # `"min"` is accepted as the pre-rename spelling of `"worst_view"` -- see
        # `VIEW_REDUCTION_ALIASES` for why that is safe here and NOT on `PairedHPSv3Loss`.
        view_reduction = VIEW_REDUCTION_ALIASES.get(view_reduction, view_reduction)
        assert view_reduction in VIEW_REDUCTIONS, (
            f"view_reduction must be one of {list(VIEW_REDUCTIONS)} (or the legacy alias "
            f"{sorted(VIEW_REDUCTION_ALIASES)}), got {view_reduction!r}"
        )

        if use_forward_grad_checkpoint and use_per_layer_grad_checkpoint:
            key = "both_grad_checkpoints"
            if key not in _WARNED:
                _WARNED.add(key)
                print(
                    "[hpsv3] NOTE: use_forward_grad_checkpoint on top of "
                    "use_per_layer_grad_checkpoint only saves memory when this judge is called MORE "
                    "THAN ONCE per step (several losses sharing it). With a single call it costs a "
                    "full recompute and saves nothing.",
                    flush=True,
                )

        # One draw per sample, composited BEFORE any checkpoint boundary. That placement is the
        # point: the background draw is the only RNG in this forward, and recomputing it during the
        # backward would composite over a DIFFERENT background than the forward did. Keeping it
        # outside removes the hazard structurally instead of managing it with `preserve_rng_state`.
        bg = self._draw_background(
            num_samples=b,
            device=premultiplied_rgb.device,
            dtype=premultiplied_rgb.dtype,
        )  # (b, 1, 1, 1, c)
        # The over-operator on a PREMULTIPLIED source; see `_composite` for why there is no division.
        composited = self._composite(
            premultiplied_rgb=premultiplied_rgb,
            alpha=alpha,
            bg=bg,
        )  # (b, q, h, w, 3)

        # (b, q, h, w, 3) -> (b*q, 3, h, w); prompts expanded to match THAT flatten order exactly.
        imgs = composited.flatten(0, 1).permute(0, 3, 1, 2)  # (b*q, 3, h, w)
        flat_prompts = [p for p in prompts for _ in range(q)]  # (b*q,)

        if self._sanity_check_pending:
            self._sanity_check_pending = False
            self._sanity_check(
                device=premultiplied_rgb.device,
                dtype=premultiplied_rgb.dtype,
                resample_mode=resample_mode,
                antialias=antialias,
            )
            # `_sanity_check` runs under no_grad but still touched the checkpointing layers' flags
            # via `_score`; nothing changed them, so no re-arm is needed. Re-armed anyway, because
            # relying on that is exactly the kind of coupling that breaks silently later.
            self._arm_per_layer_checkpointing(use_per_layer_grad_checkpoint)

        def _scored(x: torch.Tensor) -> torch.Tensor:
            """(n, 3, h, w) -> (n, 2). Closes over the prompts, which are not tensors."""
            return self._score(x, flat_prompts, resample_mode=resample_mode, antialias=antialias)

        if not imgs.requires_grad:
            # ~7B parameters' worth of activations saved when nothing downstream needs a gradient
            # (a validation pass, or a probe-only configuration).
            with torch.no_grad():
                logits = _scored(imgs)  # (b*q, 2)
        elif use_forward_grad_checkpoint:
            logits = torch.utils.checkpoint.checkpoint(_scored, imgs, use_reentrant=False)  # (b*q, 2)
        else:
            logits = _scored(imgs)  # (b*q, 2)

        miu = logits[:, 0].reshape(b, q)  # (b, q) the reward, to MAXIMIZE
        sigma = logits[:, 1].reshape(b, q)  # (b, q) Bradley-Terry uncertainty

        worst_per_sample = miu.amin(dim=-1)  # (b,)
        if view_reduction == "mean":
            per_sample = miu.mean(dim=-1)  # (b,)
        elif view_reduction == "worst_view":
            per_sample = worst_per_sample  # (b,) the LOWEST miu -- amin, because this is a SCORE
        elif view_reduction == "best_view":
            per_sample = miu.amax(dim=-1)  # (b,) the HIGHEST miu
        else:
            raise NotImplementedError(f"view_reduction must be one of {list(VIEW_REDUCTIONS)}, got {view_reduction!r}")

        # Hinge AFTER the view reduction -- see the `margin` docstring for why the other order
        # inverts the intent under `view_reduction="worst_view"`.
        objective = -per_sample if margin is None else torch.relu(margin - per_sample)  # (b,)

        if reduction == "mean":
            loss = objective.mean()  # (,)
        elif reduction == "per_sample":
            loss = objective  # (b,)
        else:
            raise NotImplementedError(f"reduction must be 'mean' or 'per_sample', got {reduction!r}")

        return dict(
            loss=loss,
            hps_score=miu.detach().mean(),  # (,)
            hps_score_worst_view=worst_per_sample.detach().mean(),  # (,)
            hps_sigma=sigma.detach().mean(),  # (,)
            # Both, because they answer different questions. The scalar is what can be LOGGED
            # (`_compute_phase_loss` forwards every returned key to `self.log`); the tensor is what
            # was actually drawn. Returning only the tensor would make the log batch-size-dependent:
            # `_keep_scalars` keeps anything with numel 1, so a (1, 1, 1, 1, 1) draw at batch_size 1
            # would be logged and b > 1 silently dropped.
            avg_bg_value=bg.detach().float().mean(),  # (,)
            bg_color=bg.detach(),  # (b, 1, 1, 1, c)
        )


class PairedHPSv3Loss(HPSv3Loss):
    """Bradley-Terry preference of our render against a REFERENCE image, under the same prompt.

    THE OBJECTIVE, and why the shape is exactly this::

        d    = miu(render) - miu(reference).detach()      per view, a SURPLUS to maximize
        loss = softplus(margin - d)                        per view, then reduced

    ``softplus(mu_ref - mu_input)`` is the negative log-likelihood of "a human prefers our render
    over the reference" under Bradley-Terry, because ``P(a > b) = sigmoid(miu_a - miu_b)``. That is
    not a re-derivation for its own sake: HPSv3's head was fitted on human preference PAIRS, so the
    quantity it is calibrated for is the DIFFERENCE of two ``miu``s, never one ``miu``. Four
    consequences, each fixing something ``HPSv3Loss`` has to paper over:

    1. **``margin`` stops being unmeasurable.** ``HPSv3Loss.margin`` cannot be set in advance -- its
       own docstring says so, because ``miu`` is an unbounded logit with no known scale. Here the
       REFERENCE SCORE IS THE MARGIN, per sample, per prompt, per pose, re-measured every step, so
       ``margin=0`` means "be as good as the reference" and is a meaningful default.
    2. **The gradient saturates on its own, at a data-derived threshold.**
       ``d loss / d miu_input = -sigmoid(margin - d)``, bounded in ``(-1, 0)``: about ``-1`` while the
       render is far worse than the reference, decaying toward 0 as it pulls ahead. A smooth hinge
       whose knee sits at whatever the data achieves. Over-optimizing a preference model is the
       canonical ReFL failure (saturated, oversharpened output) and this is the structural guard.
       NOTE the gradient at parity is ``-0.5``, not 0, and the loss floors at ``log 2 ~ 0.6931``
       rather than 0 -- so ``{phase}/phase_loss`` carries an irreducible offset, and a NEGATIVE
       ``margin`` is the release valve if parity turns out unreachable (see below).
    3. **The prompt offset cancels exactly.** Both sides go through the same model with the same
       prompt, so anything that shifts ``miu`` for reasons the generator cannot control drops out of
       the difference. ``HPSv3Loss`` under a fixed prompt admits it is reading "roughly a constant
       offset in the score, so read the DELTA, never the level" -- this loss IS the delta. It is also
       what makes per-object captions safe here later: an absolute ``-miu`` would be dominated by
       which caption a sample happened to draw.
    4. **The background offset partly cancels**, since one draw is shared by both sides -- which
       de-risks ``bg_mode``, the one unmeasured value in the HPSv3 recipe. Only PARTLY: one side is a
       Blender render and one a splat, so the interaction is not symmetric.

    WHAT IT CANNOT FIX, and the main risk. With the reference being the ground-truth render of the
    same object at the same camera, the two images differ by our reconstruction quality (wanted) AND
    by splat-vs-path-traced domain gap (not fixable by any generator). That second term is a constant
    negative offset in ``paired_hps_gap``: the loss plateaus above ``log 2`` and KEEPS pushing at
    gradient magnitude ``sigmoid(offset)``. Read ``paired_hps_gap`` at step 0 before tuning anything;
    if it is large, set ``margin`` negative. ``CLIPSimilarityLoss`` escapes the same problem with
    ``reference: "render"`` (both sides in the splat domain) and THAT ESCAPE DOES NOT EXIST HERE: a BT
    comparison against our own detached render collapses to absolute ``-miu`` with a self-generated
    moving baseline, losing the self-calibrating margin entirely. Hence: reference from ground truth
    only, and no ``reference: "render"`` mode.

    A SUBCLASS, not a mode flag: a string that switches a ``forward`` signature is the indirection
    ``LOSS_META`` was built to delete. Only ``forward`` is overridden -- the 7B load
    (``_build_model``, the import seam), ``_score``, ``_build_input_ids`` and its ``<|Reward|>``
    count assert, ``_draw_background``, ``_composite``, ``_arm_per_layer_checkpointing``,
    ``_assert_no_attention_dropout``, ``_sanity_check``, ``target_size`` and the frozen/eval pinning
    are all inherited unchanged. Subclassing also means ``_SHAREABLE_JUDGE_MODULES`` matches this by
    ``isinstance``, so an ``hpsv3`` judge and a ``paired_hps`` judge share ONE backbone.

    ``forward`` is deliberately NOT a superset of the parent's, which is safe because each loss
    adapter is bound to its own loss type: a mis-bound judge raises ``forward() got an unexpected
    keyword argument 'premultiplied_rgb_ref'`` at the first step, which is loud.

    See documentation/reward-loss-design.md for the judge conventions. Args are the parent's.
    """

    def forward(
        self,
        premultiplied_rgb_ref: torch.Tensor,
        alpha_ref: torch.Tensor,
        prompts_ref: T.Sequence[str],
        premultiplied_rgb: torch.Tensor,
        alpha: torch.Tensor,
        prompts: T.Sequence[str],
        reduction: str = "mean",
        view_reduction: str = "mean",
        margin: float = 0.0,
        beta: float = 1.0,
        resample_mode: str = "bicubic",
        antialias: bool = True,
        use_per_layer_grad_checkpoint: bool = False,
        use_forward_grad_checkpoint: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """Negative log-probability that a human prefers our render over the reference.

        Args:
            premultiplied_rgb_ref:
                (b, qa, h, w, 3) in [0, 1], premultiplied on black, channels-LAST. The reference --
                the ground-truth render at the SAME camera as the scored views. Its score is
                detached, and it is additionally scored under ``no_grad``, so it costs one forward
                and NO activations.
            alpha_ref:
                (b, qa, h, w, 1) in [0, 1]. ``qa`` must be 1 or ``qb``: with ``qa == qb`` reference
                view ``j`` is the counterpart of scored view ``j``, which is correct precisely
                BECAUSE the cameras match -- something this class cannot verify, so it is a contract
                on the caller. ``qa == 1`` broadcasts one reference across every scored view, which
                is what a synthesized-pose or unrelated-reference variant would need.
            prompts_ref:
                Length ``b``. Kept as its own argument rather than folded into ``prompts`` so a
                future unrelated reference can be scored under its own caption -- but note that
                doing so LEAVES the training regime: Bradley-Terry compares two images under ONE
                prompt, and calibration across prompts is unconstrained, so a differing caption puts
                an arbitrary per-prompt offset into the difference and destroys property 3 above.
                Asserted equal to ``prompts`` for now; relaxing that is one line at the moment
                something needs it.
            premultiplied_rgb:
                (b, qb, h, w, 3) in [0, 1], WITH gradient -- the views being scored.
            alpha:
                (b, qb, h, w, 1) in [0, 1].
            prompts:
                Length ``b`` -- ONE caption per SAMPLE, shared by that sample's ``qb`` views.
            reduction:
                ``"mean"`` -> (,); ``"per_sample"`` -> (b,). The framework's adapters hard-code
                ``"mean"``: ``_compute_phase_loss`` logs every key a loss returns, so a (b,) loss
                would break ``self.log``.
            view_reduction:
                Over the per-view LOSSES, so the arithmetic is the MIRROR of the parent's -- see
                ``VIEW_REDUCTIONS``. ``"mean"`` averages them; ``"worst_view"`` is ``amax`` (the
                largest loss == the smallest surplus); ``"best_view"`` is ``amin``. There is
                deliberately no ``"min"`` alias: on this judge it would select the BEST view, the
                opposite of what it means on ``HPSv3Loss``, and being new there is no config to stay
                compatible with.

                ``"mean"`` is the default and does most of what ``"worst_view"`` would, for free:
                the gradient on view ``j`` is ``-sigmoid(margin - d_j)/q``, automatically largest on
                the views furthest behind, where reducing BEFORE the softplus would weight every
                view equally.
            margin:
                The required SURPLUS over the reference, in ``miu`` logits -- NOT an absolute level,
                which is the whole point (see the class docstring). ``0.0`` = reach parity with the
                reference. NEGATIVE (e.g. ``-1.0``) = "get within that much and ease off", the
                release valve when the domain gap makes parity unreachable. POSITIVE = beat the
                reference, which is asking for reward hacking.

                A plain ``float``, not ``Optional[float]``: on ``HPSv3Loss`` ``None`` selects a
                different functional FORM (``-miu`` instead of a hinge), and there is no second form
                here, so accepting ``None`` would give one argument name two meanings across parent
                and child.
            beta:
                Temperature of the softplus: ``(1/beta) * log(1 + exp(beta * x))``. ``1.0`` is the
                exact Bradley-Terry likelihood, i.e. the scale HPSv3 was TRAINED on, so any other
                value deliberately un-calibrates it. ``beta -> inf`` recovers ``HPSv3Loss``'s hard
                ``relu`` hinge and ``beta -> 0`` the linear ``-miu``; the whole family is one kwarg.
            resample_mode:
                ``"bicubic"`` (default) | ``"bilinear"``. LOAD-BEARING here, unlike on the parent
                where it is a documented no-op: this loss renders at the batch's native resolution
                so that BOTH sides reach ``target_size`` through this same resize, which is what
                keeps them comparable. See the adapter for why rendering at 448 would bias the
                reference.
            antialias:
                Antialias that resize. Default True, and likewise load-bearing here.
            use_per_layer_grad_checkpoint:
                Recompute each transformer layer during the backward. **Turn this ON** -- measured on
                the parent: activations 15.11 GB -> 1.53 GB, gradient-transparent. Applies to the
                scored side only; the reference side holds no activations either way.
            use_forward_grad_checkpoint:
                Recompute the whole scored ``_score`` during the backward. Saves nothing within one
                call and only helps across several calls per step. Scored side only.

        Returns:
            dict with:
                loss:
                    (,) or (b,). A quantity to MINIMIZE. Floors at ``log(2)/beta`` at parity, NOT at
                    0 -- do not read the level as progress.
                paired_hps_win_rate:
                    (,) detached mean ``sigmoid(d)`` over views and samples: P(a human prefers our
                    render over the reference). THE number to read -- interpretable on its own, and
                    the only one of these that is a probability.
                paired_hps_gap:
                    (,) detached mean ``d`` -- the same thing in logits. Rises toward 0.
                paired_hps_gap_worst_view:
                    (,) detached mean over samples of the per-sample MINIMUM ``d``. Reported under
                    EVERY ``view_reduction``, because "the average view is fine and one is broken" is
                    what a mean hides.
                paired_hps_score / paired_hps_score_ref:
                    (,) detached mean ``miu`` of each side. WATCH ``_ref``: it should be stationary
                    (in the epoch mean -- the dataloader permutes views per sample, so it is noisy
                    step to step). A trend means the view/pose mix is drifting and the gap is
                    measuring the wrong thing.
                paired_hps_sigma / paired_hps_sigma_ref:
                    (,) detached mean of the Bradley-Terry uncertainty head on each side. Free, and a
                    rising ``sigma`` while the gap improves is the signature of pushing the judge
                    off-distribution, i.e. reward hacking. NOT used in the objective, deliberately:
                    ``sigma`` is differentiable w.r.t. our render, so dividing by it -- which the
                    uncertainty-aware BT likelihood would -- lets the loss fall by inflating
                    predicted uncertainty rather than by improving quality.
                avg_bg_value / bg_color:
                    As on the parent, and NOT prefixed: they are compositing diagnostics with
                    identical meaning across every judge, so a prefix would break the comparison
                    that is the only reason to log them.

        Raises:
            NotImplementedError: On an unknown ``reduction``.
            AssertionError: On mismatched shapes, a bad ``qa``, an unknown ``view_reduction``, or
                prompt lists that are the wrong length or disagree.
        """
        # The trainer's `train()` override re-pins every declared-frozen path, so in a real run this
        # is already False and the guard makes the call free. Must precede any arming below: `eval()`
        # recurses and would clear the flags.
        if self.training:
            self.eval()

        # NO alias lookup, unlike the parent -- see `view_reduction` above and VIEW_REDUCTION_ALIASES.
        assert view_reduction in VIEW_REDUCTIONS, (
            f"view_reduction must be one of {list(VIEW_REDUCTIONS)}, got {view_reduction!r}. NOTE "
            f"'min' / 'max' are NOT accepted here, though they are on HPSv3Loss: this loss reduces a "
            f"per-view LOSS rather than a score, so 'min' would select the BEST view."
        )
        assert premultiplied_rgb_ref.ndim == 5 and premultiplied_rgb.ndim == 5, (
            f"expected (b, q, h, w, 3) channels-last inputs, got ref="
            f"{tuple(premultiplied_rgb_ref.shape)} scored={tuple(premultiplied_rgb.shape)}"
        )
        assert premultiplied_rgb_ref.shape[:4] == alpha_ref.shape[:4], (
            f"alpha_ref {tuple(alpha_ref.shape)} does not match premultiplied_rgb_ref "
            f"{tuple(premultiplied_rgb_ref.shape)} over (b, q, h, w)"
        )
        assert premultiplied_rgb.shape[:4] == alpha.shape[:4], (
            f"alpha {tuple(alpha.shape)} does not match premultiplied_rgb "
            f"{tuple(premultiplied_rgb.shape)} over (b, q, h, w)"
        )
        b, q = premultiplied_rgb.shape[:2]
        qa = premultiplied_rgb_ref.shape[1]
        assert premultiplied_rgb_ref.shape[0] == b, (
            f"reference and scored sides disagree on batch size: {premultiplied_rgb_ref.shape[0]} vs "
            f"{b}. Their resolutions may differ (the judge resizes each); the batch cannot."
        )
        # 1 or q, and nothing else: the pairing is BY INDEX, so a q'=2 against q=3 has no meaning that
        # would not be an invented broadcast rule.
        assert qa in (1, q), (
            f"reference has {qa} view(s) against {q} scored view(s). Must be {q} (paired by index, "
            f"which is only correct because the cameras match) or 1 (one reference broadcast over "
            f"every scored view)."
        )
        assert len(prompts) == b and len(prompts_ref) == b, (
            f"got {len(prompts)} prompts and {len(prompts_ref)} reference prompts for {b} samples. "
            f"ONE prompt per SAMPLE, not per view. Under a grouped rollout the render's leading dim "
            f"is b*group_size, so the adapter must repeat_interleave the captions the same way "
            f"`ctx.gt_views` repeats the GT views -- otherwise object A's render is scored against "
            f"object B's caption, which does not crash and does not show up in the loss curve."
        )
        # EQUAL, for now. Both sides must share one prompt for the difference to be a calibrated
        # Bradley-Terry comparison at all (HPSv3 was trained on pairs under one prompt), and the
        # adapter passes one list twice so nothing in config can violate this. Asserted rather than
        # warned because a warning here would be dead code: there is no caller that can trip it.
        assert list(prompts_ref) == list(prompts), (
            f"prompts_ref differs from prompts. Bradley-Terry compares two images under ONE prompt "
            f"and its calibration ACROSS prompts is unconstrained, so a differing caption puts an "
            f"arbitrary per-prompt offset into the difference -- which does not crash and does not "
            f"show up in the loss curve. Relax this only alongside a reference whose caption "
            f"genuinely differs (an unrelated-image pool), and expect to lose the per-sample "
            f"cancellation that makes this loss low-variance. Got {list(prompts_ref)[:2]} vs "
            f"{list(prompts)[:2]}."
        )

        # ONE draw per sample, shared by BOTH sides, and composited before any checkpoint boundary.
        # Shared because a per-side draw would put the background difference itself into the
        # comparison -- the one thing this must not do. Outside the boundary because it is the only
        # RNG in this forward, so a recompute would composite over a DIFFERENT background.
        bg = self._draw_background(
            num_samples=b,
            device=premultiplied_rgb.device,
            dtype=premultiplied_rgb.dtype,
        )  # (b, 1, 1, 1, c)
        composited_ref = self._composite(
            premultiplied_rgb=premultiplied_rgb_ref,
            alpha=alpha_ref,
            bg=bg.to(premultiplied_rgb_ref.dtype),
        )  # (b, qa, h, w, 3)
        composited = self._composite(
            premultiplied_rgb=premultiplied_rgb,
            alpha=alpha,
            bg=bg,
        )  # (b, q, h, w, 3)

        if self._sanity_check_pending:
            # Before any arming: `_sanity_check` runs its own `_score` calls, and doing it here means
            # they cannot see a half-armed state.
            self._sanity_check_pending = False
            self._sanity_check(
                device=premultiplied_rgb.device,
                dtype=premultiplied_rgb.dtype,
                resample_mode=resample_mode,
                antialias=antialias,
            )

        # ---- reference side: DISARMED, and under no_grad ---------------------------------------
        # Disarmed first, and that is not cosmetic. If the flag were already on, this gradient-free
        # forward would enter `torch.utils.checkpoint.checkpoint` with no input requiring grad, which
        # warns ("None of the inputs have requires_grad=True") and pays a pointless bookkeeping path
        # for no saving. Arming happens just before the SCORED forward instead, which also keeps the
        # flag at backward time equal to the flag the grad-carrying forward saw -- the invariant
        # `_arm_per_layer_checkpointing` documents.
        #
        # `no_grad` is redundant (the judge's parameters are frozen, so no graph forms) and stated
        # anyway: it costs nothing, declares the intent, and is a hard guarantee if a future caller
        # hands this a grad-carrying reference.
        self._arm_per_layer_checkpointing(False)
        ref_imgs = composited_ref.flatten(0, 1).permute(0, 3, 1, 2)  # (b*qa, 3, h, w)
        ref_prompts = [p for p in prompts_ref for _ in range(qa)]  # (b*qa,)
        with torch.no_grad():
            logits_ref = self._score(ref_imgs, ref_prompts, resample_mode=resample_mode, antialias=antialias)
        miu_ref = logits_ref[:, 0].reshape(b, qa).detach()  # (b, qa)
        sigma_ref = logits_ref[:, 1].reshape(b, qa).detach()  # (b, qa)

        # ---- scored side: armed for real -------------------------------------------------------
        self._arm_per_layer_checkpointing(use_per_layer_grad_checkpoint)
        imgs = composited.flatten(0, 1).permute(0, 3, 1, 2)  # (b*q, 3, h, w)
        flat_prompts = [p for p in prompts for _ in range(q)]  # (b*q,)

        def _scored(x: torch.Tensor) -> torch.Tensor:
            """(n, 3, h, w) -> (n, 2). Closes over the prompts, which are not tensors."""
            return self._score(x, flat_prompts, resample_mode=resample_mode, antialias=antialias)

        if not imgs.requires_grad:
            with torch.no_grad():
                logits = _scored(imgs)  # (b*q, 2)
        elif use_forward_grad_checkpoint:
            logits = torch.utils.checkpoint.checkpoint(_scored, imgs, use_reentrant=False)  # (b*q, 2)
        else:
            logits = _scored(imgs)  # (b*q, 2)

        miu = logits[:, 0].reshape(b, q)  # (b, q) grad-carrying
        sigma = logits[:, 1].reshape(b, q)  # (b, q)

        # Paired BY INDEX when qa == q, broadcast when qa == 1 (asserted above). `miu_ref` is already
        # detached; the subtraction therefore contributes no gradient path of its own, which is what
        # makes the reference a fixed target rather than something the loss can move.
        d = miu - miu_ref  # (b, q) surplus over the reference, to MAXIMIZE

        # SOFTPLUS PER VIEW, then reduce -- the opposite order from the parent, and better here for a
        # reason the parent cannot use: softplus has no dead zone, so every view keeps a nonzero
        # monotone weight and reducing afterwards cannot strand a zero-gradient view. `relu` does have
        # one, which is why `HPSv3Loss` must reduce first.
        per_view = torch.nn.functional.softplus(margin - d, beta=beta)  # (b, q) per-view LOSS
        if view_reduction == "mean":
            objective = per_view.mean(dim=-1)  # (b,)
        elif view_reduction == "worst_view":
            objective = per_view.amax(dim=-1)  # (b,) LARGEST loss == smallest surplus -- amax, a LOSS
        elif view_reduction == "best_view":
            objective = per_view.amin(dim=-1)  # (b,) smallest loss == largest surplus
        else:
            raise NotImplementedError(f"view_reduction must be one of {list(VIEW_REDUCTIONS)}, got {view_reduction!r}")

        if reduction == "mean":
            loss = objective.mean()  # (,)
        elif reduction == "per_sample":
            loss = objective  # (b,)
        else:
            raise NotImplementedError(f"reduction must be 'mean' or 'per_sample', got {reduction!r}")

        d_det = d.detach()  # (b, q)
        return dict(
            loss=loss,
            # The probability, not the logit: this is the one metric that is interpretable without
            # knowing miu's scale, which is exactly what this loss exists to stop needing.
            paired_hps_win_rate=torch.sigmoid(d_det).mean(),  # (,)
            paired_hps_gap=d_det.mean(),  # (,)
            paired_hps_gap_worst_view=d_det.amin(dim=-1).mean(),  # (,)
            paired_hps_score=miu.detach().mean(),  # (,)
            paired_hps_score_ref=miu_ref.mean(),  # (,) already detached
            paired_hps_sigma=sigma.detach().mean(),  # (,)
            paired_hps_sigma_ref=sigma_ref.mean(),  # (,) already detached
            # Unprefixed, unlike everything above: identical meaning across every judge, so a prefix
            # would break the cross-judge comparison that is the only reason to log them.
            avg_bg_value=bg.detach().float().mean(),  # (,)
            bg_color=bg.detach(),  # (b, 1, 1, 1, c)
        )
