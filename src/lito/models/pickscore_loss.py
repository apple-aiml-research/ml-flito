#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Negative PickScore human-preference score of rendered views against a text prompt, as a single
# frozen-judge nn.Module.
#
# WHY THIS LOSS EXISTS given `hpsv3` already scores human preference: PickScore is the SAME QUESTION
# at ~1/9 the resident memory (measured) and a small fraction of the compute. It is a CLIP-ViT-H-14 fine-tuned
# on the Pick-a-Pic preference dataset -- two towers and a cosine -- where HPSv3 is a Qwen2-VL-7B
# with a Bradley-Terry head. So:
#
#   * 1.84 GiB of bf16 weights per rank (MEASURED) against HPSv3's ~16.6 GB, and no 900-token sequence per
#     image. That is the difference between a judge that fits alongside three DiT trunks and one
#     that has to be traded against them.
#   * It is a cheap A/B partner rather than a replacement. The two disagree about what "preferred"
#     means (PickScore was trained on Pick-a-Pic's user choices, HPSv3 on a rubric of Visual
#     Quality and Text Alignment), so a result that survives both is worth more than either alone.
#
# AND WHY IT IS NOT `clip_similarity` WITH A TEXT TOWER. Mechanically it nearly is -- image tower,
# text tower, cosine -- but the weights were tuned to rank images by HUMAN PREFERENCE for a prompt
# rather than by raw semantic agreement, so it also rewards aesthetics and detail. That is the
# sharpness axis `clip_similarity` is measurably blind to: a blurred render of the right object
# keeps most of its cosine similarity to the input photograph.
#
# WHAT THE NUMBER IS, and the trap in it. PickScore was trained PURELY PAIRWISE, so its absolute
# value is uncalibrated -- only comparisons between images sharing a prompt are meaningful. Under
# `prompt_source: "fixed"` every sample in the run shares one prompt, so the level is a constant
# offset and the DELTA over training is the readable quantity. `margin` therefore cannot be set in
# advance; read `pickscore` at step 0. Same discipline as `HPSv3Loss.margin`.
#
# THE UNIT IS `logit_scale.exp() * cos` BY DEFAULT (~17, measured scale 98.86), which is what
# PickScore was trained and published in -- and what the paired loss and the eval metrics both use,
# so one number means one thing everywhere. `pickscore_cosine` is logged alongside regardless, for a
# scale-free read. See `use_logit_scale`.
#
# NOTHING IS VENDORED. `third_party/PickScore` (if it is ever checked out) is the hydra/deepspeed
# TRAINING code; the released checkpoint is a plain HF `CLIPModel`, which is all this loads.
#
# This is layer 1 of the framework's three-layer loss shape (documentation/reward-loss-design.md §1): it sees
# TENSORS AND STRINGS ONLY -- no ctx, no trainer, no gs_dicts, no batch. Everything that knows about
# rollouts, cameras and where prompts come from is the adapter in multi/loss_types.py. Sibling of
# hpsv3_loss.py and clip_similarity_loss.py, and its `forward` signature is deliberately IDENTICAL
# to `HPSv3Loss`'s minus the two HPSv3-specific resize knobs, so the two are a one-line config swap.
#
# TWO CLASSES HERE, and the second is the one that matches how PickScore was TRAINED:
#   PickScoreLoss        absolute  -- `-score` (or a hinge). Needs a hand-set `margin` on an
#                        uncalibrated scale, which is the compromise the pairwise training forces.
#   PairedPickScoreLoss  pairwise  -- PickScore's own softmax-over-a-pair + KL-to-the-target-preference
#                        objective, against the ground-truth render at the same camera. No margin to
#                        calibrate, and its gradient is TWO-SIDED, so it pulls an overshooting render
#                        back rather than pushing forever. Read its docstring before choosing.

import math
import typing as T

import torch
from torch import nn
import torch.nn.functional as F

from lito.models.weight_sources import resolve_weight_source
from lito.script_utils import cache_dirs

#: Supported background compositing modes. Deliberately PickScore's OWN tuple rather than imported
#: from a sibling judge: the right value differs per judge (this one is scored by a model trained on
#: full-frame generated imagery, `clip_similarity`'s by a contrastive encoder), and the measurement
#: that settled `random_gray` there says nothing about here.
BG_MODES: T.Tuple[str, ...] = ("black", "white", "gray", "random_gray", "random_rgb")

#: How the per-view scores collapse to one number per sample. NAMED BY MEANING, not by arithmetic
#: (``min`` / ``max``), and unlike ``BG_MODES`` this vocabulary MUST be identical across every judge:
#: this judge, ``HPSv3Loss`` and ``CLIPSimilarityLoss`` reduce a per-view SCORE while
#: ``PairedHPSv3Loss`` reduces a per-view LOSS, so ``min`` would select the worst view in one and the
#: BEST view in another under the same config key, in the same phase. Mirrored in
#: ``clip_similarity_loss.py`` / ``hpsv3_loss.py`` and, as a literal, in ``trainers/multi/spec.py``'s
#: validator (which must stay torch-free); ``test_spec.py`` pins the copies to each other.
VIEW_REDUCTIONS: T.Tuple[str, ...] = ("mean", "worst_view", "best_view")

#: Pre-rename spellings, still accepted. Silent rather than deprecated: on a judge that reduces a
#: SCORE, ``min`` is unambiguous (a lower cosine IS the worse view), so this is a spelling difference
#: and not a semantic one. Present on a NEW judge -- unlike ``PairedHPSv3Loss``, which deliberately
#: has none -- because the trap the rename closes is the SCORE-vs-LOSS inversion, and this judge is
#: on the score side with its two siblings. Mirrored in ``trainers/multi/spec.py``.
VIEW_REDUCTION_ALIASES: T.Mapping[str, str] = {"min": "worst_view"}

#: laion CLIP-H-14 (PickScore's base) normalizes with the OpenAI CLIP statistics. Used only if the
#: HF image processor cannot be loaded -- e.g. an offline mirror holding weights + tokenizer and no
#: `preprocessor_config.json`. Safe as a fallback because every OpenAI/laion CLIP shares them.
_CLIP_MEAN: T.Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD: T.Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

#: Captions used by `_sanity_check`. Their content does not matter and their DIFFERENCE does: the
#: check is that the text tower discriminates at all, not that either is apt.
_SANITY_PROMPTS: T.Tuple[str, str] = ("a sharp photograph of a red sports car", "a bowl of soup")

#: CLIP's context length. Fixed by the position embedding, so a longer caption must be truncated
#: rather than passed through -- a silently truncated caption is far better than a shape error, and
#: PickScore's own preprocessing does exactly this.
_MAX_TEXT_TOKENS = 77


def _build_model(
    model_path: str,
    processor_path: str,
    cache_dir: str,
    torch_dtype: T.Optional[str],
) -> T.Dict[str, T.Any]:
    """
    Build everything ``PickScoreLoss`` needs from ``transformers``, behind one seam.

    THE SEAM IS THE POINT, exactly as in ``hpsv3_loss._build_model``. EVERY heavy or optional import
    lives here -- ``transformers`` is in pyproject's ``eval`` extra, not the core deps -- so
    importing this module costs nothing, and a unit test monkeypatches this one function to run the
    whole judge against a stub with no weights and no downloads. Nothing outside this function may
    import ``transformers``, or that guarantee quietly stops holding.

    Args:
        model_path:
            Local dir, http(s) ``.zip``, or HF repo id for the PickScore weights.
        processor_path:
            Where the tokenizer and the image mean/std/size come from IF ``model_path`` does not
            carry them. Same three forms.
        cache_dir:
            Where remote weights are downloaded and cached.
        torch_dtype:
            Name of a ``torch`` dtype for the weights (e.g. ``"bfloat16"``), or None for the
            checkpoint's own dtype (fp32).

    Returns:
        dict with:
            model: the ``CLIPModel``, as loaded (NOT yet frozen -- the caller does that).
            tokenizer: its CLIP BPE tokenizer.
            image_mean: (3,) tuple, the per-channel mean the image tower expects.
            image_std: (3,) tuple.
            target_size: (int) the square side length every image is resized to before encoding.
            feat_dim: (int) the joint-space embedding width, for the resolved-spec report.

    Raises:
        ImportError: ``transformers`` is not installed.
    """
    try:
        from transformers import CLIPModel  # noqa: PLC0415
    except ImportError as e:
        raise ImportError(
            "PickScoreLoss requires `transformers` (pyproject's `train` extra). Install it, or drop "
            "the `pickscore` judge from the recipe."
        ) from e

    # Local paths pass through untouched; an http(s) `*.zip` is fetched + unpacked once per node; an
    # HF repo id is neither, and reaches `from_pretrained` as-is (which downloads it from the Hub).
    model_path = resolve_weight_source(model_path, cache_dir=cache_dir)
    processor_path = resolve_weight_source(processor_path, cache_dir=cache_dir)

    load_kwargs = {} if torch_dtype is None else {"dtype": getattr(torch, torch_dtype)}
    model = CLIPModel.from_pretrained(model_path, **load_kwargs)

    return dict(
        model=model,
        tokenizer=_load_tokenizer(model_path=model_path, processor_path=processor_path),
        **_image_preprocessing(model_path=model_path, processor_path=processor_path, model=model),
        feat_dim=int(model.config.projection_dim),
    )


def _from_model_dir_then_base(load, model_path: str, processor_path: str, what: str):
    """Call ``load(path)`` on the model dir, falling back to the base-CLIP repo.

    THE ORDER IS LOAD-BEARING, and getting it backwards is not a crash but a silent downgrade. A
    reward-model release is not guaranteed to ship tokenizer / preprocessor files (PickScore's
    HuggingFace release does not, which is why upstream's README takes the processor from the base
    laion repo), but a local copy built with ``save_pretrained`` DOES -- it carries all of
    ``preprocessor_config.json`` / ``tokenizer.json`` / ``vocab.json`` / ``merges.txt``. Asking the
    base repo first would therefore reach for HuggingFace on every construction even though the
    answer is already on disk -- which on a machine without HF access means either a slow failure
    or, worse, a hang, and in both cases the local copy's own values are ignored.

    Args:
        load: ``path -> object``, e.g. ``AutoTokenizer.from_pretrained``.
        model_path: Already-resolved local dir or HF repo id for the reward model.
        processor_path: Already-resolved local dir or HF repo id for the base CLIP.
        what: Human name of the thing being loaded, for the error message.

    Returns:
        Whatever ``load`` returned, from whichever path answered first.

    Raises:
        RuntimeError: Neither path could supply it, naming both and the likely cause.
    """
    try:
        return load(model_path)
    except Exception as model_err:  # noqa: BLE001 - any load failure (missing files, offline)
        try:
            return load(processor_path)
        except Exception as base_err:  # noqa: BLE001
            raise RuntimeError(
                f"PickScoreLoss could not load its {what} from the model directory "
                f"({model_path!r}: {model_err}) nor from the base-CLIP fallback ({processor_path!r}: "
                f"{base_err}). If `processor_path` is a HuggingFace repo id and this machine cannot "
                f"reach the Hub, save the {what} into the model directory instead "
                f"(`save_pretrained` writes it alongside `config.json`)."
            ) from base_err


def _load_tokenizer(model_path: str, processor_path: str):
    """CLIP tokenizer from ``model_path``, falling back to ``processor_path``.

    Both are the same 49408-token CLIP BPE, so the fallback cannot silently mis-tokenize. See
    ``_from_model_dir_then_base`` for why the model directory is tried first.

    Args:
        model_path: Already-resolved local dir or HF repo id for the reward model.
        processor_path: Already-resolved local dir or HF repo id for the base CLIP.

    Returns:
        An ``AutoTokenizer``.
    """
    from transformers import AutoTokenizer  # noqa: PLC0415

    return _from_model_dir_then_base(
        AutoTokenizer.from_pretrained,
        model_path=model_path,
        processor_path=processor_path,
        what="tokenizer",
    )


def _image_preprocessing(model_path: str, processor_path: str, model: nn.Module) -> T.Dict[str, T.Any]:
    """``image_mean`` / ``image_std`` / ``target_size`` for the image tower, read from its processor.

    READ, not hard-coded, because ``target_size`` is a contract the adapter asserts against
    (``width_px >= target_size``) and PickScore's base could in principle be re-released at another
    resolution.

    MEASURED against the real mirror (2026-08-31): it reports ``crop_size 224x224``, mean
    ``(0.48145, 0.45783, 0.40821)``, std ``(0.26863, 0.26130, 0.27578)`` -- i.e. the OpenAI CLIP
    statistics, which is exactly what the fallback constants below say. That coincidence is why the
    fallback needed to stop being the DEFAULT path: with the wrong load order this function returned
    the right numbers for the wrong reason, and would have kept doing so for a re-release that
    changed them.

    Args:
        model_path: Already-resolved local dir or HF repo id for the reward model.
        processor_path: Already-resolved local dir or HF repo id for the base CLIP.
        model: The loaded ``CLIPModel``, consulted for the fallback ``image_size``.

    Returns:
        dict with ``image_mean`` (3,), ``image_std`` (3,) and ``target_size`` (int).
    """
    image_size = int(model.config.vision_config.image_size)
    try:
        from transformers import AutoImageProcessor  # noqa: PLC0415

        proc = _from_model_dir_then_base(
            AutoImageProcessor.from_pretrained,
            model_path=model_path,
            processor_path=processor_path,
            what="image processor",
        )
    except Exception:  # noqa: BLE001 - keep the documented defaults rather than fail the run
        # SOFTER than the tokenizer's failure, deliberately: a missing tokenizer means the text tower
        # cannot run at all, while a missing image processor only costs the two normalization
        # constants and a resolution -- for which the OpenAI CLIP statistics and the vision config's
        # own `image_size` are correct for every OpenAI/laion CLIP. `_sanity_check` would catch a
        # genuinely wrong normalization as a degraded (not constant) score, so this is the one place
        # a quiet fallback is better than a hard stop.
        return dict(image_mean=_CLIP_MEAN, image_std=_CLIP_STD, target_size=image_size)

    mean = tuple(getattr(proc, "image_mean", None) or _CLIP_MEAN)
    std = tuple(getattr(proc, "image_std", None) or _CLIP_STD)
    # `crop_size` is what the model actually SEES (CLIP's pipeline is resize-shortest-edge then
    # center-crop); `size` may be the pre-crop edge. Our renders are square and object-centred, so a
    # direct resize to the crop size is equivalent and loses nothing to a crop.
    #
    # DUCK-TYPED over three shapes, and that is not defensive padding -- it is a MEASURED trap.
    # transformers 5.9 returns a `transformers.image_utils.SizeDict`, which is NOT a dict subclass
    # (`isinstance(spec, dict)` is False) though it does expose `.get` and attributes; transformers 4
    # returned a plain dict; and some processors carry a bare int. An `isinstance(spec, dict)` test
    # alone therefore MISSES v5 entirely and silently falls through to `vision_config.image_size`.
    # That went unnoticed against the real mirror precisely because those two agree at 224 -- so the
    # bug would only have surfaced on a re-release that changed the crop, as a judge scored at the
    # wrong resolution with no error.
    for attr in ("crop_size", "size"):
        spec = getattr(proc, attr, None)
        if spec is None:
            continue
        if isinstance(spec, int):
            image_size = int(spec)
            break
        px = None
        for key in ("height", "shortest_edge", "width"):
            px = spec.get(key) if hasattr(spec, "get") else getattr(spec, key, None)
            if px:
                break
        if px:
            image_size = int(px)
            break
    return dict(image_mean=mean, image_std=std, target_size=image_size)


class PickScoreLoss(nn.Module):
    """Negative PickScore human-preference score of rendered views against a text prompt.

    See documentation/reward-loss-design.md §2 for the judge conventions this follows, and why there is
    deliberately NO judge base class. Frozen and eval-pinned at the end of ``__init__``; the trainer
    additionally registers ``judges.<name>`` in ``_frozen_module_paths`` and asserts that at startup,
    which is an EXACT check (it observes ``requires_grad``) rather than a declared one.

    THE OBJECTIVE::

        score = cos(text_emb, image_emb)  [* logit_scale.exp() if use_logit_scale]
        loss  = -score  (or relu(margin - score))

    COST, per rank: 1.84 GiB of resident bf16 weights, MEASURED (986M parameters; 3.67 GB in fp32) before any activation --
    roughly a ninth of ``HPSv3Loss``. ONE instance per RECIPE, which is what the ``judges:`` config
    block exists to guarantee.

    WHAT ``__init__`` TAKES vs WHAT ``forward`` TAKES, since the split is deliberate: ``__init__``
    holds what defines the MODEL and its input distribution (paths, ``bg_mode``, dtype,
    ``use_logit_scale``); ``forward`` holds what defines the SCALAR (``reduction``,
    ``view_reduction``, ``margin``) and the per-call memory trade (``use_grad_checkpointing``). The
    consequence is the point: two losses in one recipe share ONE instance while scoring with
    different reductions.

    Args:
        model_path:
            Local dir OR http(s) ``.zip`` OR HF repo id for the PickScore weights. NO DEFAULT: a
            missing path should be a ``TypeError`` at construction rather than a surprise download
            of whatever the last person hard-coded. The public release is
            ``"yuvalkirstain/PickScore_v1"``.
        processor_path:
            Where the tokenizer and the image mean/std/size come from IF ``model_path`` does not
            carry them. PickScore's own release ships no tokenizer (upstream takes it from the base
            laion repo), so this defaults to that repo -- but it is consulted ONLY on failure, which
            means a local copy holding ``save_pretrained``'d processor files needs no second
            download. Either way it is the standard 49408-token CLIP BPE.
        cache_dir:
            Where remote weights are downloaded and cached. ``cache_dirs.AUTO`` (default) resolves to
            ``$LITO_CACHE_DIR/pickscore``, falling back to ``artifacts/pickscore``; a path is used as
            given. ``None`` -- "do not cache" -- is REJECTED, as for ``HPSv3Loss`` and for the same
            reason: ``from_pretrained`` keeps reading the directory after the fetch returns, so it
            cannot be a temp dir. A shared persistent cache is safe under DDP (``safe_fetch``
            serializes writers, so one of N ranks downloads).
        bg_mode:
            How the premultiplied inputs are composited before scoring; one of ``BG_MODES``.
            UNMEASURED, like ``HPSv3Loss``'s and for the same reason: PickScore was trained on
            full-frame generated imagery, so a cutout on a black void is off-distribution. ``"white"``
            is a studio/product look and is the shared default with ``hpsv3`` so the two judges'
            scores stay comparable in an A/B. Do NOT copy ``clip_similarity``'s measured
            ``random_gray``: that was measured for a contrastive image-image cosine, which is a
            different question.
        torch_dtype:
            The WEIGHT dtype, as a ``str`` because YAML cannot express ``torch.bfloat16``.
            ``"bfloat16"`` (default) halves the resident footprint and costs nothing in compute --
            the trainer runs bf16-mixed autocast anyway, so the tower's matmuls are bf16 either way.
            ``None`` keeps the checkpoint's fp32. The cosine itself is always computed in fp32; see
            ``_embed_images``.
        use_logit_scale:
            Multiply the cosine by CLIP's learned ``logit_scale.exp()`` (MEASURED at 98.86 on the
            released weights). ``True`` (default) is therefore the unit PickScore was TRAINED and
            PUBLISHED in: a score of ~17 rather than a cosine of ~0.17.

            DEFAULT TRUE FOR TWO REASONS, neither of them the magnitude itself:

              1. ONE UNIT ACROSS EVERY SURFACE. ``PairedPickScoreLoss`` applies the scale
                 UNCONDITIONALLY -- there it is the objective's shape, not a rescaling (see its
                 ``forward``) -- and preference evaluation reports in the same unit. A
                 ``False`` default here would leave the absolute training loss the only place
                 measured 99x smaller, which is precisely the kind of cross-surface mismatch that
                 gets read as a bug in the model.
              2. IT MAKES ``margin`` AND ``weight`` REASONABLE TO SET. The raw cosine's whole usable
                 band is hundredths wide (measured 0.163-0.181), so a cosine margin needs three
                 decimal places and reads as noise; scaled, the same band is ~16.1-17.9 and a margin
                 is a legible number on the same order as ``hpsv3``'s ``miu``. It also puts this
                 loss's ``weight`` on roughly the same order as an ``hpsv3`` loss's, instead of 99x
                 apart for a purely notational reason.

            ``False`` returns the raw cosine, which sits at the same order as ``clip_similarity``.
            Either way this is a pure positive rescaling OF THIS LOSS, so it changes the gradient
            magnitude and nothing else -- flipping it means retuning both ``weight`` and ``margin``
            by ~98.86, and ``pickscore_cosine`` is logged unconditionally so the scale-free number is
            always available. It does NOT affect ``PairedPickScoreLoss``, which ignores it.
        max_text_cache:
            How many prompts' text embeddings to memoize. The text tower is frozen and the prompt is
            not differentiated, so its embedding is a pure function of the string -- and under
            ``prompt_source: "fixed"`` there is exactly ONE string for the whole run, making every
            re-encode after the first pure waste. BOUNDED because ``prompt_source: "sample"`` draws
            from a caption database whose key space is the dataset: at ~4 KB per entry an unbounded
            memo is a slow leak. Insertion simply STOPS at the cap (no eviction), which is the right
            policy for the case that matters -- the fixed prompt is inserted first and never
            evicted -- and degrades to "no cache" for the case that does not. 0 disables it.
        sanity_check:
            Run ``_sanity_check`` on the FIRST ``forward``, not in ``__init__``. ``__init__`` runs on
            CPU before Lightning moves the module, and a 986M-parameter CPU forward is tens of
            seconds per rank; on device it is milliseconds. (``CLIPSimilarityLoss`` checks at
            construction because its encoder is small enough to probe on CPU.)

    Note:
        Follows the standard ``nn.Module`` convention -- built on CPU. Call ``.to(device)``, or rely
        on ``parent_module.to(device)`` propagation.
    """

    def __init__(
        self,
        model_path: str,
        processor_path: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        cache_dir: cache_dirs.CacheDirArg = cache_dirs.AUTO,
        bg_mode: str = "white",
        torch_dtype: T.Optional[str] = "bfloat16",
        use_logit_scale: bool = True,
        max_text_cache: int = 1024,
        sanity_check: bool = True,
    ):
        super().__init__()
        assert bg_mode in BG_MODES, f"unknown bg_mode {bg_mode!r}; valid: {list(BG_MODES)}"
        self.bg_mode = bg_mode
        self.use_logit_scale = bool(use_logit_scale)
        self.max_text_cache = int(max_text_cache)

        # `resolve_persistent_cache_dir`, not `resolve_cache_dir`: there is NO ephemeral option here,
        # so `cache_dir=None` is rejected rather than silently honoured -- `from_pretrained` keeps
        # reading this directory after the fetch returns. Same call as `HPSv3Loss`.
        resolved_cache_dir = str(cache_dirs.resolve_persistent_cache_dir(cache_dir, kind="pickscore"))
        built = _build_model(
            model_path=model_path,
            processor_path=processor_path,
            cache_dir=resolved_cache_dir,
            torch_dtype=torch_dtype,
        )
        self.clip = built["model"]
        # Not an nn.Module, so a plain attribute -- it must NOT enter the module graph, or
        # `state_dict` / `.to()` would try to walk a tokenizer.
        self._tokenizer = built["tokenizer"]
        #: Advertised so `_print_resolved_spec` can show what resolution this judge wants and the
        #: adapter can assert `width_px >= target_size` rather than upsampling into it. The judge
        #: resizes internally (bicubic + antialias), so a LARGER input is always fine.
        self.target_size = int(built["target_size"])
        self.feat_dim = int(built["feat_dim"])

        # The identity `LiToDiTMultiTrainer._share_judge_encoders` keys on, so two PickScore judges
        # declared with different `bg_mode`s (a legitimate A/B) hold ONE 1.84 GiB tower. Its key is
        # `(type(module), module.name)`, and a bare `nn.Module` carries no `.name`, so the tower is
        # given one here -- naming EVERY input that determines the weights and no more (`cache_dir`
        # is excluded: the same weights are the same weights wherever they were downloaded to).
        #
        # ABOVE the `_build_model` seam, deliberately: a key set inside it would be untestable, and a
        # regression that dropped it would surface as gigabytes of silently duplicated weights rather
        # than an error. `processor_path` is included because it can supply the tokenizer, which
        # decides what the text tower is FED -- not a weight, but part of what the judge computes.
        self.clip.name = f"pickscore:{model_path}:{processor_path}:{torch_dtype}"

        # Registered buffers, not plain tensors, so `.to(device)` carries them. `persistent=False`:
        # rebuilt from the processor at construction, so they have no business in a checkpoint -- and
        # `_share_judge_encoders` compares state dicts, which must not diverge on a constant.
        self.register_buffer("_clip_mean", torch.tensor(built["image_mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_clip_std", torch.tensor(built["image_std"]).view(1, 3, 1, 1), persistent=False)

        #: prompt -> (d,) unit-norm fp32 text embedding. See `max_text_cache`. On the JUDGE and not
        #: on `.clip`, so two judges sharing one tower keep independent memos -- the same property
        #: that lets `HPSv3Loss` share a backbone while owning its `_ids_cache`.
        self._text_cache: T.Dict[str, torch.Tensor] = {}

        # Frozen + eval here, explicitly, at the point where the model is created -- which is where a
        # reader looks. `from_pretrained` already returns an eval-mode module; repeating it costs
        # nothing and means this holds however the load path changes.
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        self._sanity_check_pending = bool(sanity_check)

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

        Duplicated from the sibling judges rather than shared, for the reason ``hpsv3_loss`` states:
        fifteen lines of switch, and a shared helper would couple judges whose right answer for
        ``bg_mode`` is probably different.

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

        Args:
            premultiplied_rgb: (b, q, h, w, 3) in [0, 1], premultiplied on black.
            alpha: (b, q, h, w, 1) in [0, 1].
            bg: (b, 1, 1, 1, 1) or (b, 1, 1, 1, 3), from ``_draw_background``.

        Returns:
            (b, q, h, w, 3) composited, in [0, 1].
        """
        return premultiplied_rgb + (1.0 - alpha) * bg  # (b, q, h, w, 3)

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    @staticmethod
    def _projected(out) -> torch.Tensor:
        """The projected joint-space embedding from a ``get_*_features`` return.

        transformers >= 5 returns a ``BaseModelOutputWithPooling`` whose ``pooler_output`` has been
        overwritten with the projected embedding (``modeling_clip.get_image_features``); older
        versions return that tensor directly. Both are handled because the judge must not break on a
        transformers bump, and the failure would be an AttributeError deep in a training step.

        Args:
            out: Whatever ``CLIPModel.get_image_features`` / ``get_text_features`` returned.

        Returns:
            (n, d), the projected embedding.
        """
        return out.pooler_output if hasattr(out, "pooler_output") else out

    def _embed_images(
        self,
        composited_rgb: torch.Tensor,
        use_grad_checkpointing: bool = False,
    ) -> torch.Tensor:
        """L2-normalized image embedding of every view.

        BICUBIC + ANTIALIAS, unlike ``CLIPSimilarityLoss``'s deferral to its encoder: this is a large
        downsample (a 448 or 518 render to 224) and PickScore's ABSOLUTE score is the objective, so
        matching the PIL resize its weights were trained under matters more here than it does for a
        cosine between two images that went through the same pipeline.

        Args:
            composited_rgb:
                (b, q, h, w, 3) in [0, 1], channels-LAST, ALREADY composited over the background.
            use_grad_checkpointing:
                Recompute the image tower during the backward instead of holding its activations.
                Only meaningful when the input carries gradient.

        Returns:
            (b, q, d), unit-norm fp32 embeddings.
        """
        b, q = composited_rgb.shape[:2]
        # (b, q, h, w, 3) -> (b*q, 3, h, w). Channels-LAST on the way in because that is exactly what
        # `ctx.render` returns, so the adapter passes it through unreshaped; the (b, q) -> (b*q)
        # flatten belongs to whoever owns the reduction over views, i.e. this class.
        x = composited_rgb.flatten(0, 1).permute(0, 3, 1, 2)  # (b*q, 3, h, w)
        x = F.interpolate(
            x.float(),  # bicubic in bf16 is visibly banded, and this is 3 channels of one image
            size=(self.target_size, self.target_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)  # bicubic OVERSHOOTS [0, 1] at edges; the normalization below assumes it did not
        x = (x - self._clip_mean) / self._clip_std  # (b*q, 3, s, s) CLIP normalization

        # `next(parameters())` rather than `self.clip.dtype`: the latter is a transformers mixin
        # property, and this judge is unit-tested against a plain `nn.Module` stub.
        model_dtype = next(self.clip.parameters()).dtype

        def _encode(t: torch.Tensor) -> torch.Tensor:
            """(n, 3, s, s) -> (n, d). Cast at the boundary so the tower sees its own dtype."""
            return self._projected(self.clip.get_image_features(pixel_values=t.to(model_dtype)))  # (n, d)

        if not composited_rgb.requires_grad:
            # 986M parameters' worth of activations saved when nothing downstream needs a gradient
            # (a validation pass, or the sanity check).
            with torch.no_grad():
                emb = _encode(x)  # (b*q, d)
        elif use_grad_checkpointing:
            # The composite and the resize happen OUTSIDE this boundary, on purpose: the background
            # draw is the only RNG in the whole forward, and recomputing it during the backward would
            # composite over a DIFFERENT background than the forward did. The hazard is removed
            # structurally rather than managed with `preserve_rng_state`. Nothing inside the tower is
            # stochastic (frozen and eval-pinned), so the recompute is exact.
            emb = torch.utils.checkpoint.checkpoint(_encode, x, use_reentrant=False)  # (b*q, d)
        else:
            emb = _encode(x)  # (b*q, d)

        # fp32 for the dot product. The tower may run bf16, but a cosine of 1024-d bf16 vectors loses
        # precision exactly where this loss lives -- the whole usable range is a few hundredths wide.
        # Same discipline as DMDLoss: fp32 arithmetic, reduced-precision network.
        emb = F.normalize(emb.float(), dim=-1)  # (b*q, d) MANDATORY -- see the class docstring
        return emb.view(b, q, -1)  # (b, q, d)

    def _embed_text(self, prompts: T.Sequence[str], device: torch.device) -> torch.Tensor:
        """L2-normalized text embedding of every prompt, memoized.

        NO GRADIENT, unconditionally: the caption is data, not something the generator can move, so
        the text tower contributes no path to the loss and holding its activations would be waste.

        Args:
            prompts: Length ``b``, one caption per SAMPLE.
            device: Device the returned embeddings must live on.

        Returns:
            (b, d), unit-norm fp32 embeddings.
        """
        missing = [p for p in dict.fromkeys(prompts) if p not in self._text_cache]  # ordered dedup
        if missing:
            tok = self._tokenizer(
                missing,
                padding=True,
                truncation=True,
                max_length=_MAX_TEXT_TOKENS,
                return_tensors="pt",
            )
            with torch.no_grad():
                emb = self._projected(
                    self.clip.get_text_features(
                        input_ids=tok.input_ids.to(device),  # (n, l)
                        attention_mask=tok.attention_mask.to(device),  # (n, l)
                    )
                )  # (n, d)
            emb = F.normalize(emb.float(), dim=-1)  # (n, d)
            for i, prompt in enumerate(missing):
                if len(self._text_cache) >= self.max_text_cache:
                    break  # capped; see `max_text_cache` -- insertion stops, nothing is evicted
                self._text_cache[prompt] = emb[i].detach()  # (d,)
            # The freshly computed rows are used directly below via the cache OR this map, so a
            # prompt that did not fit in the cache is still correct this call.
            fresh = {prompt: emb[i] for i, prompt in enumerate(missing)}  # (d,) each
        else:
            fresh = {}

        # Per-row `.to(device)` before the stack, not after: a cached row lives on whatever device it
        # was computed on, and `torch.stack` of mixed devices raises. Free when they already match.
        rows = [self._text_cache.get(p, fresh.get(p)).to(device) for p in prompts]  # (d,) each
        return torch.stack(rows, dim=0)  # (b, d)

    # ------------------------------------------------------------------
    # First-forward sanity check
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sanity_check(self, device: torch.device, dtype: torch.dtype):
        """Assert both towers discriminate and are deterministic, and PRINT the score scale.

        WHAT IT CATCHES. The failure this repo has actually seen is a silently CONSTANT judge -- a
        weight load that quietly fell back to random initialization, a tokenizer that returns the
        same ids for everything -- which does not crash, does not move the loss curve, and trains on
        nothing. So the check brackets both towers from both ends: an embedding scored against itself
        must give ~1 (i.e. the L2 normalization happened), and two DIFFERENT inputs must give
        strictly less (i.e. the tower is not returning a constant).

        BOTH towers, separately, because they fail independently: PickScore's release ships no
        tokenizer, so the text side loads from a different repo than the weights and is the more
        likely of the two to be wrong.

        Deliberately NO ordering assert on the score itself. A cosine has a known fixed point (1
        against itself), which is why the checks above can be exact; the PREFERENCE ranking of two
        synthetic images under a synthetic caption has no a-priori value, so any claim about it would
        be a guess dressed as an assert. That is the same call ``HPSv3Loss._sanity_check`` makes.

        THE PRINT is why this runs at all in the happy path: the cosine's scale is what ``margin``
        has to be set from, and it is not knowable in advance.

        Args:
            device: Device the real inputs live on.
            dtype: dtype of the real inputs.

        Raises:
            AssertionError: A score is non-finite, either tower is near-constant, or the image tower
                is not deterministic.
        """
        size = self.target_size
        # A FLAT field and uniform noise: they differ in every marginal statistic AND spatially, so a
        # model that separates them at all is doing something. (A linear ramp would be a poor probe
        # against noise -- same marginal distribution, separable only by spatial structure.)
        flat = torch.full((size, size, 3), 0.5, device=device, dtype=dtype)  # (h, w, 3)
        noise = torch.rand((size, size, 3), device=device, dtype=dtype)  # (h, w, 3)
        images = torch.stack([flat, noise], dim=0).unsqueeze(0)  # (1, 2, h, w, 3)

        img_emb = self._embed_images(images)  # (1, 2, d)
        txt_emb = self._embed_text(list(_SANITY_PROMPTS), device=device)  # (2, d)

        assert torch.isfinite(img_emb).all() and torch.isfinite(txt_emb).all(), (
            f"PickScore returned a non-finite embedding (image finite="
            f"{bool(torch.isfinite(img_emb).all())}, text finite={bool(torch.isfinite(txt_emb).all())})."
        )

        for what, emb in (("image", img_emb[0]), ("text", txt_emb)):  # each (2, d)
            same = float((emb[0] * emb[0]).sum())
            diff = float((emb[0] * emb[1]).sum())
            assert same > 0.99, (
                f"PickScore's {what} tower: an input scored against itself gave {same:.4f}, expected "
                f"~1.0. The embedding is not being L2-normalized, or the weights / preprocessing are "
                f"wrong."
            )
            assert diff < same - 1e-3, (
                f"PickScore's {what} tower scored two unrelated inputs {diff:.4f} against each other "
                f"vs {same:.4f} for an identical pair -- it is returning a near-CONSTANT embedding, "
                f"so this loss would be silently flat and train on nothing. Check that the "
                f"checkpoint actually loaded (a `from_pretrained` that finds no weights warns and "
                f"initializes randomly) and, for the text side, that the tokenizer came from a CLIP "
                f"repo."
            )

        # Determinism on the IMAGE tower only: the text side is memoized after the first call, so a
        # second query would compare a cache against itself and prove nothing. Nothing here is
        # stochastic (frozen, eval-pinned, no dropout in CLIP's inference path), and the value of
        # pinning it is that a future `use_grad_checkpointing` recompute reruns this same forward.
        again = self._embed_images(images)  # (1, 2, d)
        assert torch.equal(img_emb, again), (
            f"PickScore's image tower is NOT deterministic: the same input embedded twice differs by "
            f"{float((img_emb - again).abs().max()):.3e}. Gradient checkpointing recomputes this "
            f"forward during the backward, so a stochastic tower makes the two passes disagree and "
            f"the gradient is wrong. Modules left in training mode: "
            f"{[n for n, m in self.named_modules() if m.training] or 'none -- suspect a kernel'}"
        )

        cos = torch.einsum("qd,td->qt", img_emb[0], txt_emb)  # (2 images, 2 prompts)
        scale = float(self.clip.logit_scale.detach().float().exp())
        print(
            f"[pickscore] sanity check OK. cosine flat/noise vs prompt0 = "
            f"{float(cos[0, 0]):.4f}/{float(cos[1, 0]):.4f}, vs prompt1 = "
            f"{float(cos[0, 1]):.4f}/{float(cos[1, 1]):.4f} | target_size={size} "
            f"logit_scale.exp()={scale:.2f} use_logit_scale={self.use_logit_scale} "
            f"| set `margin` from `pickscore_cosine` at step 0 and `weight` from grad_x1_norm.",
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
        use_grad_checkpointing: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """Negative PickScore preference of every view against its prompt, as a loss.

        Args:
            premultiplied_rgb:
                (b, q, h, w, 3) in [0, 1], premultiplied on black, channels-LAST, WITH gradient --
                the views being scored. Channels-last because it is exactly what ``ctx.render``
                returns, so the adapter passes it through unreshaped.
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
                How the per-view scores collapse. NAMED BY MEANING rather than by arithmetic -- see
                ``VIEW_REDUCTIONS`` for why ``min`` / ``max`` would be a trap.
                  ``"mean"`` -- average over scored views, the plain preference objective.
                  ``"worst_view"`` -- the LOWEST score per sample, i.e. "the worst view a human
                    would see". Needs a LOWER ``margin`` than ``"mean"`` does; a margin set for one
                    and used with the other either never binds or never releases.
                  ``"best_view"`` -- the HIGHEST score per sample. DISCOURAGED: it scores the view
                    that already needs the least work.
                ``"min"`` is accepted as the pre-rename spelling of ``"worst_view"``.
            margin:
                ``None`` -> the loss is ``-score``, which always pulls harder. A float ->
                ``relu(margin - score)``, which stops pushing once the views are as good as the data
                is. PickScore is trained PAIRWISE, so its absolute level is uncalibrated and this
                cannot be set in advance -- read ``pickscore_cosine`` at step 0. It matters here for
                the same reason it does on ``hpsv3``: over-optimizing a preference model is the
                canonical ReFL failure (saturated, oversharpened output), and a bounded objective is
                the cheapest guard. Applied AFTER the view reduction -- reducing first means
                "penalize if the worst view is below margin", while hinging first and then taking the
                smallest per-view PENALTY would select the least-penalized view and invert the intent.

                IN THE SAME UNITS AS THE SCORE, i.e. by default a ``logit_scale``-scaled cosine
                (~17, band ~16.1-17.9). Divide by ~98.86 to express it as a raw cosine, and rescale
                it by that factor if ``use_logit_scale`` is flipped to False.
            use_grad_checkpointing:
                Recompute the image tower during the backward instead of holding its activations.
                Gradient-transparent, MEASURED on real weights (H100, b=2 q=3 224 px): the loss is
                bitwise identical and the gradient at the pixels differs by 4e-4 relative, i.e. bf16
                reduction noise in the backward, not the recompute. (No contradiction with
                ``_sanity_check``'s ``torch.equal`` -- the FORWARD is exactly reproducible.)

                AND AT THAT SHAPE IT SAVES NOTHING: peak was 3.18 GiB either way, because 1.84 GiB of
                it is weights and the tower's activations over three 224 px images are small. So
                default it OFF and reach for it only at a shape where the activations actually
                dominate -- many views, or a much larger render. This is the opposite advice from
                ``hpsv3``, whose per-layer knob is near-mandatory (15.11 GB -> 1.53 GB there), and the
                difference is entirely that a 7B over 792-token sequences holds far more.

        Returns:
            dict with:
                loss:
                    (,) or (b,). A quantity to MINIMIZE -- every loss in this framework is, and
                    returning a score instead inverts the objective, which produces a
                    plausible-looking curve with a diverging model.
                pickscore:
                    (,) detached mean SCORE, in the objective's own units (cosine, or cosine times
                    ``logit_scale.exp()``). THE number the ``margin`` is comparable against.
                pickscore_cosine:
                    (,) detached mean raw cosine in [-1, 1]. Logged separately so runs with and
                    without ``use_logit_scale`` stay comparable; identical to ``pickscore`` when it
                    is off.
                pickscore_worst_view:
                    (,) detached mean over samples of the per-sample MINIMUM score over views.
                    Reported even under ``view_reduction="mean"``, because "the average view is fine
                    and one view is broken" is a failure the mean hides.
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
        # is already False and the guard makes the call free.
        if self.training:
            self.eval()

        # `"min"` is accepted as the pre-rename spelling of `"worst_view"`; normalized BEFORE the
        # assert, so everything downstream sees exactly one vocabulary.
        view_reduction = VIEW_REDUCTION_ALIASES.get(view_reduction, view_reduction)
        assert view_reduction in VIEW_REDUCTIONS, (
            f"view_reduction must be one of {list(VIEW_REDUCTIONS)} (or the legacy alias "
            f"{sorted(VIEW_REDUCTION_ALIASES)}), got {view_reduction!r}"
        )
        assert premultiplied_rgb.ndim == 5, (
            f"expected (b, q, h, w, 3) channels-last input, got {tuple(premultiplied_rgb.shape)}"
        )
        assert premultiplied_rgb.shape[:4] == alpha.shape[:4], (
            f"alpha {tuple(alpha.shape)} does not match premultiplied_rgb "
            f"{tuple(premultiplied_rgb.shape)} over (b, q, h, w)"
        )
        b, q = premultiplied_rgb.shape[:2]
        assert len(prompts) == b, (
            f"got {len(prompts)} prompts for {b} samples. ONE prompt per SAMPLE, not per view. Under "
            f"a grouped rollout the render's leading dim is b*group_size, so the adapter must "
            f"repeat_interleave the captions the same way `ctx.gt_views` repeats the GT views -- "
            f"otherwise object A's render is scored against object B's caption, which does not crash "
            f"and does not show up in the loss curve."
        )

        # One draw per sample, composited BEFORE any checkpoint boundary. That placement is the
        # point: the background draw is the only RNG in this forward, and recomputing it during the
        # backward would composite over a DIFFERENT background than the forward did.
        bg = self._draw_background(
            num_samples=b,
            device=premultiplied_rgb.device,
            dtype=premultiplied_rgb.dtype,
        )  # (b, 1, 1, 1, c)
        composited = self._composite(
            premultiplied_rgb=premultiplied_rgb,
            alpha=alpha,
            bg=bg,
        )  # (b, q, h, w, 3)

        if self._sanity_check_pending:
            self._sanity_check_pending = False
            self._sanity_check(device=premultiplied_rgb.device, dtype=premultiplied_rgb.dtype)

        img_emb = self._embed_images(composited, use_grad_checkpointing=use_grad_checkpointing)  # (b, q, d)
        txt_emb = self._embed_text(list(prompts), device=img_emb.device)  # (b, d)
        cos = (img_emb * txt_emb.unsqueeze(1)).sum(dim=-1)  # (b, q) image-text cosine

        # A pure positive rescaling, so it cannot change WHICH view is worst -- which is why the
        # view reduction below is unaffected by this branch and `pickscore_cosine` stays comparable.
        score = cos * self.clip.logit_scale.detach().float().exp() if self.use_logit_scale else cos  # (b, q)

        worst_per_sample = score.amin(dim=-1)  # (b,)
        if view_reduction == "mean":
            per_sample = score.mean(dim=-1)  # (b,)
        elif view_reduction == "worst_view":
            per_sample = worst_per_sample  # (b,) the LOWEST score -- amin, because this is a SCORE
        elif view_reduction == "best_view":
            per_sample = score.amax(dim=-1)  # (b,) the HIGHEST score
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
            pickscore=score.detach().mean(),  # (,)
            pickscore_cosine=cos.detach().mean(),  # (,)
            pickscore_worst_view=worst_per_sample.detach().mean(),  # (,)
            # Both, because they answer different questions. The scalar is what can be LOGGED
            # (`_compute_phase_loss` forwards every returned key to `self.log`); the tensor is what
            # was actually drawn. Returning only the tensor would make the log batch-size-dependent:
            # `_keep_scalars` keeps anything with numel 1, so a (1, 1, 1, 1, 1) draw at batch_size 1
            # would be logged and b > 1 silently dropped.
            avg_bg_value=bg.detach().float().mean(),  # (,)
            bg_color=bg.detach(),  # (b, 1, 1, 1, c)
        )


#: Default ground-truth preference: OUR render and the reference are equally preferable.
#:
#: 0.5 rather than 1.0, and this is the whole design decision of ``PairedPickScoreLoss``. See its
#: ``target_preference`` docstring: a tie target makes the gradient TWO-SIDED, so the loss pulls back
#: if the render overshoots the ground truth, while 1.0 ("a human always prefers ours") asks the
#: generator to BEAT path-traced ground truth and is the reward-hacking direction by construction.
_TIE_PREFERENCE = 0.5


class PairedPickScoreLoss(PickScoreLoss):
    """PickScore's OWN pairwise training objective, applied to (our render, the reference).

    THE OBJECTIVE, which is PickScore's training loss and not an invention here. PickScore
    (Kirstain et al. 2023) was fitted on Pick-a-Pic PAIRS: two images under one prompt are scored,
    the two scores go through a SOFTMAX to give a model preference distribution, and the loss is the
    KL divergence from the ground-truth preference distribution to it. Written out for our pair::

        s_ours = logit_scale.exp() * cos(text, render)     # a SCALED score, see `use_logit_scale`
        s_ref  = logit_scale.exp() * cos(text, reference)  # detached
        d      = s_ours - s_ref
        p      = softmax([s_ours, s_ref])[0]  ==  sigmoid(d)
        loss   = KL( Bernoulli(target_preference) || Bernoulli(p) )

    ``p = softmax(...)[0] == sigmoid(d)`` is an identity, not an approximation -- a softmax over
    exactly TWO logits is the logistic function of their difference. That identity is what makes this
    the same functional family as ``PairedHPSv3Loss``, and ``test_paired_pickscore_loss.py`` pins it
    against the 2-way form so the claim is checked rather than asserted in a comment.

    WHY IT IS WORTH A CLASS, given that family overlap. Three things, in order of how much they
    matter:

    1. **The tie target, and its TWO-SIDED gradient.** ``dL/dd = sigmoid(d) - target_preference``.
       At the default ``0.5`` that is negative while our render is worse than the reference and
       POSITIVE once it is better -- so the loss actively pulls an overshooting render back toward
       parity. ``PairedHPSv3Loss``'s ``softplus(margin - d)`` cannot: its gradient is bounded in
       ``(-1, 0)``, always pushing ``d`` up, and it merely SATURATES rather than reversing. For a
       reconstruction task "be indistinguishable from the ground-truth render" is the honest ask, and
       "beat path-traced ground truth" is a request for reward hacking. This is the structural guard
       the absolute ``pickscore`` loss has to approximate with a hand-set ``margin``.
    2. **The KL floors at exactly 0**, because the constant ``H(target_preference)`` is subtracted.
       ``PairedHPSv3Loss`` returns a cross-entropy and therefore floors at ``log 2 ~ 0.6931``, which
       its own docstring flags as an irreducible offset polluting ``{phase}/phase_loss``. Same
       gradient, readable curve: 0 means "at the target".
    3. **The score unit is PickScore's, not ours to pick.** See ``use_logit_scale`` below -- the
       learned ``logit_scale`` is part of the objective's SHAPE here, where in the absolute loss it is
       a cosmetic rescaling.

    Everything ``PairedHPSv3Loss``'s docstring says about a pairwise judge being used pairwise carries
    over verbatim, and is the reason both exist: the reference score IS the margin, per sample, per
    prompt and per pose, re-measured every step -- so nothing has to be calibrated in advance, which
    is exactly what ``PickScoreLoss.margin`` cannot escape (PickScore is trained purely pairwise, so
    its absolute level is uncalibrated and its cosine band is only hundredths wide).

    WHAT IT CANNOT FIX, and the main risk, identical to the HPSv3 pairing: the reference is a
    path-traced Blender render and ours is a splat, so ``d`` carries a constant negative offset from a
    domain gap no generator can close. Read ``paired_pickscore_gap`` at step 0. If it is large, LOWER
    ``target_preference`` below 0.5 -- that is this loss's release valve, and it is the same knob
    rather than a second one, since ``target_preference = sigmoid(margin)`` exactly.

    A SUBCLASS, not a mode flag, for the reasons ``PairedHPSv3Loss`` gives: only ``forward`` is
    overridden (the load and its ``_build_model`` seam, ``_embed_images``, ``_embed_text`` and its
    memo, ``_draw_background``, ``_composite``, ``_sanity_check``, ``target_size`` and the frozen /
    eval pinning are all the parent's), and ``_SHAREABLE_JUDGE_MODULES`` matches by ``isinstance`` --
    so a ``pickscore`` judge and a ``paired_pickscore`` judge in one A/B recipe hold ONE 1.84 GiB
    tower and need no table entry of their own.

    ``forward`` is deliberately NOT a superset of the parent's, which is safe because each loss
    adapter is bound to its own loss type: a mis-bound judge raises ``forward() got an unexpected
    keyword argument 'premultiplied_rgb_ref'`` at the first step, which is loud.

    Args are the parent's. See documentation/reward-loss-design.md for the judge conventions.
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
        target_preference: float = _TIE_PREFERENCE,
        use_grad_checkpointing: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """KL divergence from the target preference to PickScore's own two-way softmax.

        Args:
            premultiplied_rgb_ref:
                (b, qa, h, w, 3) in [0, 1], premultiplied on black, channels-LAST. The reference --
                the ground-truth render at the SAME camera as the scored views. Scored under
                ``no_grad`` and detached, so it costs one image-tower forward and NO activations.
            alpha_ref:
                (b, qa, h, w, 1) in [0, 1]. ``qa`` must be 1 or ``qb``: with ``qa == qb`` reference
                view ``j`` is the counterpart of scored view ``j``, which is correct precisely BECAUSE
                the cameras match -- something this class cannot verify, so it is a contract on the
                caller. ``qa == 1`` broadcasts one reference across every scored view.
            prompts_ref:
                Length ``b``. Its own argument rather than folded into ``prompts`` so a future
                unrelated reference CAN carry its own caption -- but doing so leaves the training
                regime: the softmax compares two images under ONE prompt and PickScore's calibration
                ACROSS prompts is unconstrained, so a differing caption puts an arbitrary per-prompt
                offset into ``d``. Asserted equal to ``prompts`` for now.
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
                Over the per-view LOSSES, so the arithmetic is the MIRROR of ``PickScoreLoss``'s --
                see ``VIEW_REDUCTIONS``. ``"mean"`` averages them; ``"worst_view"`` is ``amax`` (the
                largest loss); ``"best_view"`` is ``amin``. There is deliberately NO ``"min"`` alias
                (``VIEW_REDUCTION_ALIASES`` is never consulted here): on this judge it would select
                the BEST view, the opposite of what it means on the parent, and being new there is no
                config to stay compatible with.

                ``"mean"`` is the default and does most of what ``"worst_view"`` would, for free: the
                gradient on view ``j`` is ``(sigmoid(d_j) - target_preference)/q``, automatically
                largest on the views furthest from the target, where reducing BEFORE the KL would
                weight every view equally.
            target_preference:
                The ground-truth probability that a human prefers OUR render, i.e. the ``p_gt`` of
                PickScore's training loss. In ``(0, 1)``.

                ``0.5`` (default) is a TIE: "indistinguishable from the ground-truth render". This is
                the value that makes the gradient two-sided and the loss a genuine target rather than
                a direction -- see the class docstring. Equivalent to ``PairedHPSv3Loss``'s
                ``margin=0`` in position, but not in behaviour: that one keeps pushing past parity.

                ``> 0.5`` asks the render to BEAT the reference, which is the reward-hacking
                direction; ``1.0`` reproduces ``PairedHPSv3Loss``'s ``softplus(-d)`` exactly (the KL
                and the cross-entropy coincide because ``H(1) = 0``) and is offered for that A/B.
                ``< 0.5`` is the release valve when the splat-vs-path-traced domain gap makes parity
                unreachable -- read ``paired_pickscore_gap`` at step 0 before reaching for it.

                It is a PROBABILITY rather than a margin in score units on purpose: ``d`` is measured
                in ``logit_scale``-scaled logits whose absolute size means little to a reader, while
                ``target_preference = sigmoid(margin)`` says the same thing in the units the judge's
                own metric (``paired_pickscore_win_rate``) is reported in. ``0.73`` is "beat the
                reference by one logit".
            use_grad_checkpointing:
                Recompute the image tower during the backward instead of holding its activations.
                SCORED SIDE ONLY -- the reference side is one ``no_grad`` forward and holds no
                activations either way. Measured gradient-transparent on the parent.

        Returns:
            dict with:
                loss:
                    (,) or (b,). A quantity to MINIMIZE, and it floors at exactly **0** when every
                    view sits at ``target_preference`` -- unlike ``PairedHPSv3Loss``, whose softplus
                    floors at ``log 2``. So the level IS readable here.
                paired_pickscore_win_rate:
                    (,) detached mean ``sigmoid(d)``: P(a human prefers our render over the
                    reference). THE number to read -- it is a probability, so it needs no knowledge
                    of the score scale, and ``target_preference`` is the value it is being pulled to.
                paired_pickscore_gap:
                    (,) detached mean ``d``, the same thing in ``logit_scale``-scaled logits.
                paired_pickscore_gap_worst_view:
                    (,) detached mean over samples of the per-sample MINIMUM ``d``. Reported under
                    EVERY ``view_reduction``, because "the average view is fine and one is broken" is
                    what a mean hides.
                paired_pickscore_cosine / paired_pickscore_cosine_ref:
                    (,) detached mean RAW cosine of each side, before the logit scale. Reported
                    because the cosine band is only hundredths wide (measured 0.163-0.181), so these
                    are what tell you whether ``d`` moved because the render improved or because the
                    reference mix drifted.
                paired_pickscore_score / paired_pickscore_score_ref:
                    (,) detached mean SCALED score of each side. WATCH ``_ref``: it should be
                    stationary in the epoch mean (the dataloader permutes views per sample, so it is
                    noisy step to step). A trend means the view/pose mix is drifting and the gap is
                    measuring the wrong thing.
                avg_bg_value / bg_color:
                    As on the parent, and NOT prefixed: they are compositing diagnostics with
                    identical meaning across every judge, so a prefix would break the comparison that
                    is the only reason to log them.

        Raises:
            NotImplementedError: On an unknown ``reduction`` or ``view_reduction``.
            AssertionError: On mismatched shapes, a bad ``qa``, a ``target_preference`` outside
                ``(0, 1)``, or prompt lists that are the wrong length or disagree.
        """
        # The trainer's `train()` override re-pins every declared-frozen path, so in a real run this
        # is already False and the guard makes the call free.
        if self.training:
            self.eval()

        # NO alias lookup, unlike the parent -- see `view_reduction` above.
        assert view_reduction in VIEW_REDUCTIONS, (
            f"view_reduction must be one of {list(VIEW_REDUCTIONS)}, got {view_reduction!r}. NOTE "
            f"'min' / 'max' are NOT accepted here, though 'min' is on PickScoreLoss: this loss "
            f"reduces a per-view LOSS rather than a score, so 'min' would select the BEST view."
        )
        assert 0.0 < float(target_preference) < 1.0, (
            f"target_preference must be a probability strictly inside (0, 1), got "
            f"{target_preference!r}. It is P(a human prefers our render); the endpoints are "
            f"unreachable targets whose KL is unbounded, and 1.0 in particular is spelled by passing "
            f"a value just below it (or by using the absolute `pickscore` loss)."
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
        # 1 or q, and nothing else: the pairing is BY INDEX, so a qa=2 against q=3 has no meaning that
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
        # EQUAL, for now. Both sides must share one prompt for the softmax to be the comparison
        # PickScore was trained on at all, and the adapter passes one list twice so nothing in config
        # can violate this. Asserted rather than warned because a warning would be dead code.
        assert list(prompts_ref) == list(prompts), (
            f"prompts_ref differs from prompts. The two-way softmax compares two images under ONE "
            f"prompt and PickScore's calibration ACROSS prompts is unconstrained, so a differing "
            f"caption puts an arbitrary per-prompt offset into `d` -- which does not crash and does "
            f"not show up in the loss curve. Got {list(prompts_ref)[:2]} vs {list(prompts)[:2]}."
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
            self._sanity_check_pending = False
            self._sanity_check(device=premultiplied_rgb.device, dtype=premultiplied_rgb.dtype)

        # ---- the two sides ---------------------------------------------------------------------
        # The reference under `no_grad`, which `_embed_images` already selects on its own (the input
        # carries no gradient), so this is stated for the contract rather than to change behaviour --
        # and it is a hard guarantee if a future caller hands this a grad-carrying reference.
        with torch.no_grad():
            emb_ref = self._embed_images(composited_ref)  # (b, qa, d)
        emb = self._embed_images(composited, use_grad_checkpointing=use_grad_checkpointing)  # (b, q, d)
        # ONE text forward for both sides: the same prompts, and the memo would collapse them anyway.
        txt = self._embed_text(list(prompts), device=emb.device)  # (b, d)

        cos_ref = (emb_ref * txt.unsqueeze(1)).sum(dim=-1).detach()  # (b, qa)
        cos = (emb * txt.unsqueeze(1)).sum(dim=-1)  # (b, q) grad-carrying

        # THE LOGIT SCALE IS ALWAYS APPLIED HERE, and `self.use_logit_scale` is deliberately IGNORED.
        # On the parent that flag is a cosmetic rescaling of an absolute score; here the scale is part
        # of the OBJECTIVE'S SHAPE, because it sets where the sigmoid saturates. Measured: the cosine
        # band is ~0.163-0.181, so two renders differ by ~0.01-0.02 raw -- times ~98.86 that is a
        # `d` of 1-2 logits, a real Bradley-Terry range. Un-scaled, `d ~ 0.01` gives
        # `sigmoid(d) ~ 0.5025` and the KL degenerates to a nearly linear `(0.5 - t) * d`: no
        # saturation, no two-sided pull-back, and the self-calibrating property this class exists for
        # is gone. It is also simply the unit PickScore was TRAINED in.
        scale = self.clip.logit_scale.detach().float().exp()  # (,)
        score_ref = cos_ref * scale  # (b, qa)
        score = cos * scale  # (b, q)

        # Paired BY INDEX when qa == q, broadcast when qa == 1 (asserted above). `score_ref` is
        # already detached, so the subtraction contributes no gradient path of its own -- which is what
        # makes the reference a fixed target rather than something the loss can move.
        d = score - score_ref  # (b, q) preference logit, `sigmoid(d)` = P(ours preferred)

        # KL( Bern(t) || Bern(sigmoid(d)) ) = CE(d, t) - H(t), PER VIEW.
        #
        # Through `binary_cross_entropy_with_logits` rather than an explicit softmax + log: it is the
        # same number (pinned by the test against the 2-way form) and it is the numerically stable
        # one, computed by log-sum-exp on the logit instead of taking the log of a probability that
        # underflows for |d| of a few tens -- which is exactly the range a ~99x scale puts us in.
        #
        # H(t) is a CONSTANT, so subtracting it changes no gradient; what it buys is that the loss
        # floors at exactly 0 at the target instead of at H(t), making `{phase}/phase_loss` readable.
        # `PairedHPSv3Loss` does not subtract it and says so in its own docstring.
        target = torch.full_like(d, float(target_preference))  # (b, q)
        entropy = -(
            float(target_preference) * math.log(float(target_preference))
            + (1.0 - float(target_preference)) * math.log(1.0 - float(target_preference))
        )
        per_view = F.binary_cross_entropy_with_logits(d, target, reduction="none") - entropy  # (b, q)

        # PER VIEW, then reduce -- the same order as `PairedHPSv3Loss` and for the same reason: the
        # KL has no dead zone, so every view keeps a nonzero monotone weight and reducing afterwards
        # cannot strand a zero-gradient view. (`PickScoreLoss` must reduce FIRST because its `relu`
        # hinge does have one.)
        if view_reduction == "mean":
            objective = per_view.mean(dim=-1)  # (b,)
        elif view_reduction == "worst_view":
            objective = per_view.amax(dim=-1)  # (b,) LARGEST loss == furthest from target -- a LOSS
        elif view_reduction == "best_view":
            objective = per_view.amin(dim=-1)  # (b,) smallest loss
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
            # The probability, not the logit: the one metric interpretable without knowing the score
            # scale, which is exactly what this loss exists to stop needing.
            paired_pickscore_win_rate=torch.sigmoid(d_det).mean(),  # (,)
            paired_pickscore_gap=d_det.mean(),  # (,)
            paired_pickscore_gap_worst_view=d_det.amin(dim=-1).mean(),  # (,)
            paired_pickscore_cosine=cos.detach().mean(),  # (,)
            paired_pickscore_cosine_ref=cos_ref.mean(),  # (,) already detached
            paired_pickscore_score=score.detach().mean(),  # (,)
            paired_pickscore_score_ref=score_ref.mean(),  # (,) already detached
            # Unprefixed, unlike everything above: identical meaning across every judge, so a prefix
            # would break the cross-judge comparison that is the only reason to log them.
            avg_bg_value=bg.detach().float().mean(),  # (,)
            bg_color=bg.detach(),  # (b, 1, 1, 1, c)
        )
