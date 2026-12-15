#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The pull mechanism for ``LiToDiTMultiTrainer``.
#
# There are NO stages. There is a lazily-memoized cache of expensive
# intermediates, and a loss is a plain function that pulls what it needs.
#
# Why that distinction matters. A *push* pipeline (fixed ordered stages, each
# feeding the next) forces you to understand the whole chain to add one loss,
# and inserting a step in the middle is a breaking change. A *pull* design has
# neither property: dependency order is emergent from what each provider itself
# calls (``render`` calls ``decode`` calls ``rollout``), and a new kind of
# intermediate is a new provider method that no existing loss calls.
#
# Two rules make that hold in practice:
#   1. Every provider returns a DICT. A future need — RL trajectories, a perturbed
#      render — is then an additive key that touches no existing caller. This is
#      not hypothetical: GRPO needs per-step log-probs, which with a bare-tensor
#      return would be a breaking change to every loss.
#   2. The context is an OPTIMIZATION, NOT A CONTRACT. A loss may ignore it
#      entirely and call ``gen.get_tokenizer_unnormalized_latent(...)`` with its own
#      rollout. It just won't share work. That preserves the one good property of
#      the old ``mode`` design: write a self-contained thing, don't think about the
#      others.
#
# See documentation/multi-trainer-design.md §5.

import contextlib
import dataclasses
import typing as T

import torch

from lito.trainers.multi import cameras as cameras_mod, spec as spec_mod
from plibs import structures

if T.TYPE_CHECKING:  # pragma: no cover - import cycle guard for type hints only
    from lito.trainers.lito_dit_multi_trainer import LiToDiTMultiTrainer


def _resize_views(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
    H_c2w: torch.Tensor,
    intrinsic: torch.Tensor,
    new_width_px: int,
    new_height_px: int,
    antialias: bool = False,
) -> T.Dict[str, torch.Tensor]:
    """Resize conditioning views AND scale their intrinsics to match.

    Both halves are necessary and the second is the easy one to forget: intrinsics are
    in pixel units, so rendering at a different resolution with unscaled ``fx, fy, cx,
    cy`` silently changes the field of view -- you get a crop, not a smaller picture,
    and nothing raises. Delegating to ``RGBDImage.resize`` keeps the pixel-center
    convention in plibs, where it belongs, instead of re-deriving ``K' = diag(sx, sy,
    1) K`` here.

    Args:
        rgb: (b, q, h, w, 3) straight [0, 1].
        alpha: (b, q, h, w, 1) [0, 1].
        H_c2w: (b, q, 4, 4).
        intrinsic: (b, q, 3, 3).
        new_width_px / new_height_px: Target size.
        antialias:
            Low-pass before sampling. APPLIED ONLY WHERE A DIMENSION SHRINKS -- gated here
            rather than by the caller, because an upsample has no detail to lose and asking
            for it there would only route through a different kernel and perturb the result
            for nothing. Same gate and same reason as the patch encoder's
            ``cond_resize_antialias``.

            It matters most for a loss that compares this against a RENDER: the render is
            rasterised directly at the target size (band-limited by construction) while this
            side is resampled, so an aliased ground truth is a systematic estimate-vs-target
            difference rather than a shared nuisance. Off by default -- turning it on changes
            pixel values, so it is a per-run decision (``optim_config.gt_resize_antialias``).

    Returns:
        dict with ``rgb`` / ``alpha`` / ``H_c2w`` / ``intrinsic``, all consistent at
        the new size.
    """
    shrinks = (new_width_px < rgb.size(-2)) or (new_height_px < rgb.size(-3))
    rgbd = structures.RGBDImage(
        rgb=rgb,  # (b, q, h, w, 3)
        depth=None,
        camera=structures.Camera(
            H_c2w=H_c2w,  # (b, q, 4, 4)
            intrinsic=intrinsic,  # (b, q, 3, 3)
            width_px=rgb.size(-2),
            height_px=rgb.size(-3),
        ),
        normal_w=None,
        hit_map=None,
        feature=None,
        other_maps={"alpha": alpha},  # (b, q, h, w, 1)
    ).resize(
        new_width_px=new_width_px,
        new_height_px=new_height_px,
        interpolation_mode="bilinear",
        antialias=bool(antialias) and shrinks,
    )
    return dict(
        rgb=rgbd.rgb,  # (b, q, h', w', 3)
        alpha=rgbd.other_maps["alpha"],  # (b, q, h', w', 1)
        H_c2w=rgbd.camera.H_c2w,  # (b, q, 4, 4)
        intrinsic=rgbd.camera.intrinsic,  # (b, q, 3, 3) rescaled
    )


def _rescale_intrinsic(
    intrinsic: torch.Tensor,
    src_width_px: int,
    src_height_px: int,
    new_width_px: int,
    new_height_px: int,
) -> torch.Tensor:
    """Scale an intrinsic to a new resolution, preserving field of view. No images involved.

    The camera-only half of ``_resize_views``, for a pose that has no delivered image to resize
    with it. Both go through ``plibs`` for the same reason: ``K' = diag(sx, sy, 1) K`` is a
    convention that belongs there, and two hand-inlined copies of it would drift apart silently
    the moment the pixel-center handling changes.

    Reusing an intrinsic at a different resolution is the easy mistake here: they are in PIXEL
    units, so unscaled ``fx, fy, cx, cy`` give a CROP of the field of view rather than a smaller
    picture, and nothing raises.

    Args:
        intrinsic: (b, q, 3, 3), built for ``src_width_px`` x ``src_height_px``.
        src_width_px / src_height_px: The resolution ``intrinsic`` was built for.
        new_width_px / new_height_px: Target resolution.

    Returns:
        (b, q, 3, 3), rescaled. Always a new tensor, never the input.
    """
    camera = structures.Camera(
        # A resize scales the intrinsic and moves no camera, so there is no pose to supply.
        # `Camera` tolerates None here (`clone` guards it) and `resize` never reads it.
        H_c2w=None,
        intrinsic=intrinsic,  # (b, q, 3, 3)
        width_px=src_width_px,
        height_px=src_height_px,
    ).resize(
        new_width_px=new_width_px,
        new_height_px=new_height_px,
    )
    return camera.intrinsic  # (b, q, 3, 3)


# ---------------------------------------------------------------------------
# Batch-level cache (lifetime: one training_step / validation_step)
# ---------------------------------------------------------------------------


def _select_views(x: torch.Tensor, indices: T.Sequence[int]) -> torch.Tensor:
    """Select entries along the view dimension.

    Prefers basic slicing when ``indices`` is a contiguous prefix, because that returns a
    VIEW while list indexing returns a COPY -- and the common case here is a full-
    resolution image tensor, so copying it on every conditioning lookup would be tens of
    megabytes of churn per step for nothing.

    Args:
        x: (b, q, ...), indexed along dim 1.
        indices: Which views to take.

    Returns:
        (b, q', ...), a view when the selection is a prefix, a copy otherwise.
    """
    idx = list(indices)
    if idx == list(range(len(idx))):
        return x[:, : len(idx)]
    return x[:, idx]


def build_cond_inputs(
    rgbd: T.Mapping[str, torch.Tensor],
    view_indices: T.Sequence[int],
    drop_camera: T.Optional[torch.Tensor],
) -> T.Dict[str, T.Any]:
    """Assemble the conditioning input a generator's encoder consumes.

    The ONE place that turns "a bundle of conditioning views" into "the arguments of
    ``get_image_conditioning``", used by both paths that need to: the current batch, and
    a record replayed from a buffer. A buffer row is stored in the same shape a batch's
    ``rgbd_dict_cond`` has precisely so this function serves both, because the failure
    mode being designed out is the two paths assembling conditioning differently.

    Args:
        rgbd:
            ``rgb`` (b, q, h, w, 3) straight [0, 1], ``alpha`` (b, q, h, w, 1),
            ``H_c2w`` (b, q, 4, 4), ``intrinsic`` (b, q, 3, 3). May hold more views than
            are selected.
        view_indices: Which views to condition on.
        drop_camera:
            (b,) bool camera-dropout mask, or None for "drop nothing". Per SAMPLE, not
            per view.

    Returns:
        dict with:
            rgb / alpha / H_c2w / intrinsic: the selected views.
            drop_camera: as passed.
            view_indices: the selection, as a tuple (hashable, so it can key a memo).
            width_px / height_px:
                The resolution ``intrinsic`` is calibrated at. Part of the record rather
                than left to a consumer to derive, because an intrinsic matrix is only
                meaningful with its resolution -- ``render`` rescales intrinsics whenever
                it draws at a different size.
    """
    return dict(
        rgb=_select_views(rgbd["rgb"], view_indices),  # (b, q', h, w, 3)
        alpha=_select_views(rgbd["alpha"], view_indices),  # (b, q', h, w, 1)
        H_c2w=_select_views(rgbd["H_c2w"], view_indices),  # (b, q', 4, 4)
        intrinsic=_select_views(rgbd["intrinsic"], view_indices),  # (b, q', 3, 3)
        drop_camera=drop_camera,  # (b,) bool or None
        view_indices=tuple(int(i) for i in view_indices),
        width_px=int(rgbd["rgb"].shape[-2]),
        height_px=int(rgbd["rgb"].shape[-3]),
    )


class _BatchCache:
    """Intermediates shared by EVERY phase of one ``training_step``.

    Only DETACHED values live here. That is the whole rule, and it is what makes the
    two lifetimes safe to reason about:

    ======================  ============================  =========================
    ..                      ``_BatchCache`` (this class)   ``_StepContext``
    ======================  ============================  =========================
    lifetime                one training_step              one PHASE
    holds                   real_latent (detached)         rollout / decode / render
    why                     the tokenizer forward is        every autograd graph must
                            expensive and gradient-free     die before the next phase
                                                            builds its own
    ======================  ============================  =========================

    Conditioning tokens deliberately do NOT live here -- they are computed by
    ``_StepContext.compute_cond_tokens``, which memoizes nothing. They used to: the
    live, graph-carrying tensor was cached for the whole step so several phases could
    share one patch-encoder forward. That saved one DINO forward and cost a genuinely
    subtle invariant -- exactly one phase could backprop it, the graph had to be built
    before any ``toggle_optimizer`` or the owning phase would silently train nothing,
    and enforcing both took claim bookkeeping plus an eager prefetch. See
    ``compute_cond_tokens`` for the arithmetic. The conditioning INPUTS are detached
    batch slices plus one Bernoulli draw, so those do stay here, as ``cond_inputs``.

    Attributes:
        trainer: The owning ``LiToDiTMultiTrainer``.
        batch: The already-collated batch.
    """

    def __init__(
        self,
        trainer: "LiToDiTMultiTrainer",
        batch: T.Dict[str, T.Any],
    ):
        """
        Args:
            trainer: Owning trainer (provides generators, spec, device).
            batch: Collated batch (see ``LiToDiTTrainer._step`` for the schema).
        """
        self.trainer = trainer
        self.batch = batch

        # ---- memos ----
        # Unnormalized tokenizer output, keyed by the tuple of settings that
        # actually affect it (see ``_tokenizer_key``) rather than by generator
        # name, so generators sharing one frozen tokenizer share the forward.
        self._unnorm_latent: T.Dict[T.Tuple[T.Any, ...], T.Dict[str, T.Any]] = {}
        # Normalized real latent, keyed by generator name: normalization depends on
        # that generator's latent_mean / latent_std / include_latent_coord.
        self._real_latent: T.Dict[str, T.Dict[str, T.Optional[torch.Tensor]]] = {}
        # Camera-dropout mask, keyed by ROLLOUT name: two rollouts of one generator may
        # want different dropout, and the mask describes how a SAMPLE was generated.
        # Memoized rather than redrawn so every conditioning forward in an iteration sees
        # ONE decision; see ``cond_camera_drop``.
        self._camera_drops: T.Dict[str, T.Optional[torch.Tensor]] = {}

    # -- tokenizer latent ------------------------------------------------
    def _tokenizer_key(self, generator: str) -> T.Tuple[T.Any, ...]:
        """Memo key for the *unnormalized* tokenizer forward.

        Two generators may share one frozen tokenizer instance (see
        ``LiToDiTMultiTrainer._share_frozen_modules``) yet still disagree on how
        they call it, so the key covers every setting that changes the output —
        including ``sample_posterior`` / ``std_posterior``, which inject noise.

        ``id()`` of the tokenizer module is part of the key so unshared tokenizers
        never collide.

        Args:
            generator: Generator name.

        Returns:
            A hashable key.
        """
        gen = self.trainer.gen(generator)
        return (
            id(gen.pretrained_tokenizer),
            gen.num_latent,
            gen.optim_config["num_tokenizer_points"],
            bool(gen.sample_posterior),
            float(gen.std_posterior) if gen.std_posterior is not None else None,
        )

    def real_latent(self, generator: str) -> T.Dict[str, T.Optional[torch.Tensor]]:
        """Tokenizer latent for this batch, normalized in ``generator``'s space.

        Detached: this is the real/target data, so neither a generator nor a critic
        should backprop into the tokenizer through it. The tokenizer is frozen so
        the detach is a no-op today, but it documents the intent and stays correct
        if the tokenizer is ever unfrozen.

        Two-level memo: the expensive tokenizer forward is shared across generators
        with identical tokenizer settings, while normalization is per generator.

        Args:
            generator: Generator name whose latent normalization to apply.

        Returns:
            dict with:
                latent:
                    (b, nl, dl), normalized and detached. ``dl`` includes the +3
                    xyz dims when that generator has ``include_latent_coord``.
                xyz:
                    (b, nl, 3) per-latent coordinate, or None when the generator
                    does not keep latent coords.
        """
        if generator in self._real_latent:
            return self._real_latent[generator]

        gen = self.trainer.gen(generator)
        key = self._tokenizer_key(generator)
        if key not in self._unnorm_latent:
            batch = self.batch
            self._unnorm_latent[key] = gen.get_tokenizer_unnormalized_latent(
                xyz_w=batch["point_xyz_w"],  # (b, n, 3)
                rgb=batch["point_rgb"],  # (b, n, 3) [0, 1]
                normal_w=batch.get("point_normal_w", None),  # (b, n, 3)
                albedo=batch.get("point_albedo", None),  # (b, n, 3) [0, 1]
                roughness_metallic=batch.get("point_roughness_metallic", None),  # (b, n, 2) [0, 1]
                ray_origin_direction_w=batch.get("point_ray_origin_direction_w", None),  # (b, n, 6)
                alpha=batch.get("point_alpha", None),  # (b, n, 1) [0, 1]
                num_points=gen.optim_config["num_tokenizer_points"],
            )
        ldict = self._unnorm_latent[key]

        latent = gen.normalize_latent_v2(
            feature=ldict["latents"],  # (b, nl, dl_tokenizer)
            xyz=ldict["latent_coord"],  # (b, nl, 3) or None
        ).detach()  # (b, nl, dl) normalized; real data is a fixed leaf
        assert latent.size(1) == gen.num_latent, f"{latent.size(1)} != {gen.num_latent} for generator {generator!r}"

        self._real_latent[generator] = dict(
            latent=latent,  # (b, nl, dl)
            xyz=ldict["latent_coord"],  # (b, nl, 3) or None
        )
        return self._real_latent[generator]

    # -- image conditioning ----------------------------------------------
    def cond_view_indices(
        self,
        generator: str,
        rollout: T.Optional[spec_mod.RolloutSpec] = None,
    ) -> T.List[int]:
        """Which of the batch's conditioning views one conditioning event consumes.

        The single resolution of that question, because everything assembled from it has
        to agree: a sample stored in a replay buffer pairs views with the cameras those
        views were taken from, and a drift between the two slices would mis-associate them
        silently.

        Precedence, widest to narrowest:

        1. ``rollouts.<name>.num_cond_views`` -- the first N delivered views, for a rollout
           conditioning on a different number than its generator normally would.
        2. ``generators.<name>.cond_view_indices`` -- an explicit list, preferred over an
           implicit prefix so a student(4-view)/teacher(1-view) pairing is a fact in the
           config rather than an emergent property of dataloader ordering.
        3. The generator's own ``num_cond_views``, clamped to what the batch delivered.

        (1) OVERRIDES (2) rather than narrowing it, so setting both is probably a mistake;
        ``_report_conditioning`` warns about it at startup.

        Args:
            generator: Generator whose views to select.
            rollout:
                The rollout doing the conditioning, or None for a site that is not a
                rollout -- a latent loss, or a DMD score-net evaluation.

        Returns:
            Indices into ``batch["rgbd_dict_cond"]``'s view dimension.

        Raises:
            AssertionError: If an explicit index exceeds what the dataloader provides.
        """
        q_avail = self.batch["rgbd_dict_cond"]["rgb"].size(1)
        if rollout is not None and rollout.num_cond_views is not None:
            return list(range(min(int(rollout.num_cond_views), q_avail)))

        gspec = self.trainer.spec.generators[generator]
        if gspec.cond_view_indices is None:
            return list(range(min(int(self.trainer.gen(generator).num_cond_views), q_avail)))

        idx = list(gspec.cond_view_indices)
        bad = [i for i in idx if i >= q_avail]
        assert not bad, (
            f"generators.{generator}.cond_view_indices {bad} exceed the {q_avail} conditioning views the "
            f"dataloader provides; raise num_cond_views / num_sphere_views in the data config."
        )
        return idx

    def cond_camera_drop(self, rollout: T.Optional[spec_mod.RolloutSpec]) -> T.Optional[torch.Tensor]:
        """The camera-dropout mask in force for one rollout on this batch.

        Keyed by ROLLOUT, not by generator, because the mask describes how a SAMPLE was
        generated: two rollouts of one generator may legitimately want different dropout,
        and a replay buffer entry has to record the one actually in force. Keying it by
        generator made those two rollouts share a draw, which is neither.

        The probability comes from ``rollouts.<name>.prob_drop_cond_camera``, NOT from the
        generator's ``optim_config``. That value arrives from the ``init_from`` checkpoint,
        so it is invisible in the recipe and cannot differ between two rollouts of one
        generator; ``_report_conditioning`` warns when a checkpoint carries one.

        Memoized, and that lifetime is the whole point. The mask has to satisfy three
        things at once:

        * **Per sample.** ``LiToDiTTrainer.training_step`` draws one Bernoulli per batch
          element rather than one per batch, because a single draw would correlate every
          sample in a step and buy a much weaker signal for the same number of steps.
          This mirrors it.
        * **Stable within an iteration.** A rollout's conditioning and a loss's
          conditioning must be the same conditioning; two draws would silently make them
          differ. Batch lifetime also means two phases naming one rollout agree.
        * **Local, not rank-synced.** It is a per-sample augmentation and ranks hold
          different samples, so unlike ``iter_draw`` this deliberately uses the ambient
          generator.

        Batch lifetime with detached contents is exactly this class's contract, which is
        why the draw belongs here rather than in ``_StepContext``.

        Whether the generator's architecture even consumes cameras is NOT consulted: a
        nonzero probability on a camera-free generator is a config mistake that
        ``_report_conditioning`` warns about, so the runtime just executes.

        Args:
            rollout: The rollout doing the conditioning, or None.

        Returns:
            (b,) bool, True where this sample's camera conditioning should be zeroed, or
            None to drop nothing -- which is the default, and the case for every
            non-rollout site.
        """
        if rollout is None or rollout.prob_drop_cond_camera <= 0.0:
            return None
        if rollout.name in self._camera_drops:
            return self._camera_drops[rollout.name]

        b = int(self.batch["rgbd_dict_cond"]["rgb"].shape[0])
        drawn = torch.rand(b, device=self.trainer.device) < rollout.prob_drop_cond_camera  # (b,) bool
        self._camera_drops[rollout.name] = drawn
        return drawn

    def cond_inputs(
        self,
        generator: str,
        rollout: T.Optional[spec_mod.RolloutSpec] = None,
    ) -> T.Dict[str, T.Any]:
        """The full conditioning input one generator's encoder consumes on this batch.

        Replaces what used to be two providers (views, and cameras) kept aligned by
        convention. They are one thing -- the argument list of
        ``get_image_conditioning`` -- and making that explicit is what lets a buffer
        store "the conditioning that produced this sample" as a single value, with
        nothing to keep in step.

        View selection lives here rather than in ``LiToDiTTrainer`` because that class is
        not modified: ``get_image_conditioning`` takes already-sliced tensors.

        Args:
            generator: Generator needing conditioning.
            rollout:
                The rollout doing the conditioning, whose ``num_cond_views`` and
                ``prob_drop_cond_camera`` then apply. None for a site that is not a
                rollout -- a latent loss, or a DMD score-net evaluation -- which takes the
                generator's own view selection and drops nothing.

        Returns:
            See ``build_cond_inputs``.
        """
        cond = build_cond_inputs(
            rgbd=self.batch["rgbd_dict_cond"],
            view_indices=self.cond_view_indices(generator=generator, rollout=rollout),
            drop_camera=self.cond_camera_drop(rollout=rollout),
        )
        self._warn_once_if_upsampling(generator=generator, gen=self.trainer.gen(generator), rgb=cond["rgb"])
        return cond

    def _warn_once_if_upsampling(self, generator: str, gen, rgb: torch.Tensor):
        """Warn if this generator's encoder will upsample the delivered views.

        The dataloader hands every generator ONE resolution, and each encoder resizes to
        its own target. What this flags is a DATA problem, not a resize problem: the
        source has less detail than the model wants, so interpolation fills the gap and
        the model pays full price for pixels carrying no information -- 2x resolution is
        4x tokens through a quadratic-attention ViT, and it lengthens the DiT's joint
        attention sequence too. The fix is to raise the dataloader's ``target_width_px``
        to at least the largest generator target, so those pixels are real.

        Not in tension with the encoder preferring to resize UP when it must choose among
        a list of target resolutions (see ``SpatialDinov2.resize_input``). Both serve
        "do not lose information": given a fixed input, going up keeps everything it has;
        this warning says the input itself should have been better where you control it.

        Warn rather than raise: it is wasteful, not incorrect, and having only
        low-resolution data for a high-resolution checkpoint is a real situation.
        Checked here rather than at startup because this compares against the resolution
        actually DELIVERED, which no config value reliably predicts.

        Args:
            generator: Generator name, for the message and the once-per-run memo.
            gen: The ``LiToDiTTrainer``, read for its encoder's target.
            rgb: (b, q', h, w, 3) the views about to be encoded.
        """
        warned = self.trainer._cond_resolution_warned
        if generator in warned:
            return
        warned.add(generator)

        encoder = getattr(gen, "patch_encoder", None)
        width, height = getattr(encoder, "width_px", None), getattr(encoder, "height_px", None)
        if width is None or height is None:
            return  # encoder consumes the batch as-is; nothing to compare

        # A list means "sample one per iteration", so the largest entry is the one that
        # decides whether upsampling can happen at all.
        target_w = max(width) if isinstance(width, (list, tuple)) else int(width)
        target_h = max(height) if isinstance(height, (list, tuple)) else int(height)
        h, w = int(rgb.shape[2]), int(rgb.shape[3])
        if target_w <= w and target_h <= h:
            return

        if self.trainer.global_rank == 0:
            print(
                f"[multi] WARNING generators.{generator}: the dataloader delivers {w}x{h} conditioning "
                f"but this generator's encoder needs {target_w}x{target_h}, so the extra pixels are "
                f"interpolated rather than real -- ~{(target_w * target_h) / max(w * h, 1):.1f}x the "
                f"encoder tokens for no extra information. Raise the data config's target_width_px / "
                f"target_height_px to at least {target_w}x{target_h}; generators wanting less will "
                f"downsample from it.",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Phase-level context (lifetime: one phase update)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ContextStats:
    """Per-phase counters, logged so shared vs. duplicated work is never invisible.

    If a config accidentally names two different rollouts for two losses that
    could have shared one, ``num_rollouts`` says so immediately instead of the cost
    hiding inside a slower step time.

    Attributes:
        num_rollouts: Distinct rollouts computed in this phase.
        num_decodes: Distinct gaussian decodes computed in this phase.
        num_renders: Distinct renders computed in this phase.
        num_buffer_reads:
            Rollouts served from a replay buffer instead of being computed. Logged
            UNCONDITIONALLY (as 0 when nothing was served), because ``_log_metrics``
            reduces with ``sync_dist=True`` and ranks emitting different metric KEYS
            would mismatch in that collective -- which is a live risk here, since
            ``buffer_draw_synced: false`` lets ranks disagree about whether they read.
        num_buffer_writes: Rollouts stored into a replay buffer in this phase.
    """

    num_rollouts: int = 0
    num_decodes: int = 0
    num_renders: int = 0
    num_buffer_reads: int = 0
    num_buffer_writes: int = 0


class _StepContext:
    """Per-phase memo cache of expensive intermediates.

    One instance per (step, phase, update). Dropped at the end of that update so
    every autograd graph it holds is freed before the next phase builds its own —
    which is why the D-phase rollout graph never coexists with the G-phase one.

    Sharing is by rollout NAME. Naming rollouts in config (rather than keying a
    memo on an anonymous tuple of fields) has two benefits: sharing is visible when
    you read the YAML, and "why did this iteration do two rollouts?" is answerable
    without instrumenting the code.

    Attributes:
        trainer: Owning trainer.
        bcache: The step-level cache (real latents, cond tokens).
        phase: Phase name this context belongs to.
        optimize: True during training, False during validation.
        split: ``"train"`` or ``"valid"``; the logging namespace.
        train_iter: Completed training iterations (drives weight ramps, warmups).
        iter_draw: Rank-synced per-iteration random draws; see ``resolved_num_steps``.
        stats: Work counters for this phase.
    """

    def __init__(
        self,
        trainer: "LiToDiTMultiTrainer",
        bcache: _BatchCache,
        phase: str,
        optimize: bool,
        split: str,
        train_iter: int,
        iter_draw: T.Mapping[str, T.Any],
        update_index: int = 0,
    ):
        """
        Args:
            trainer: Owning trainer.
            bcache: Step-level cache to pull shared intermediates from.
            phase: Phase name.
            optimize: Whether this run performs optimizer steps.
            split: ``"train"`` or ``"valid"``.
            train_iter: Completed training iterations.
            iter_draw: Per-iteration random draws, keyed by rollout name.
            update_index:
                Which of this iteration's ``schedule.updates_per_iter`` updates this context
                is, from 0. Only the gradient probes read it, to keep their cadence in exact
                units of UPDATES rather than active iterations; at the default
                ``updates_per_iter: 1`` it is always 0.
        """
        self.trainer = trainer
        self.bcache = bcache
        self.phase = phase
        self.optimize = optimize
        self.split = split
        self.train_iter = train_iter
        self.iter_draw = iter_draw
        self.update_index = update_index
        self.stats = ContextStats()

        # Backward-time gradient measurements, keyed by rollout name. EMPTY until
        # `manual_backward` has run -- the hooks that fill it fire during the backward pass,
        # so `grad_probe_metrics` must be called after that, not from a loss. See
        # `grad_probe_enabled`.
        #   "<rollout>/steps" -> {k: {"t": t_k, "norm": (,) ||dL/dx_k||}}, from the integrator
        #   "<rollout>/x1"    -> {0: {"t": 1.0, "norm": (,) ||dL/dx1||}}, from one hook here
        self._grad_probe: T.Dict[str, T.Dict[int, T.Dict[str, T.Any]]] = {}

        # Memos, all keyed by rollout name (plus extra dims for decode / render).
        self._rollouts: T.Dict[str, T.Dict[str, T.Any]] = {}
        # Rollout specs not declared in `rollouts:` -- currently the ones derived
        # from validation samplers. Registering them here lets sampling reuse the
        # rollout / decode / render providers instead of a parallel implementation
        # that would drift on engine dispatch and fp32 discipline.
        self._adhoc_rollouts: T.Dict[str, spec_mod.RolloutSpec] = {}
        self._decodes: T.Dict[T.Tuple[T.Any, ...], T.Dict[str, T.Any]] = {}
        self._renders: T.Dict[T.Tuple[T.Any, ...], T.Dict[str, torch.Tensor]] = {}
        # Ground-truth view slices, keyed WITHOUT `init_coord_src` -- the GT does not depend on
        # the decode. Split out of `_renders` so a judge whose anchor is the input photograph can
        # reach it without splatting gaussians purely to discard them. See `gt_views`.
        self._gt_views: T.Dict[T.Tuple[T.Any, ...], T.Dict[str, torch.Tensor]] = {}

    # -- convenience -----------------------------------------------------
    @property
    def batch(self) -> T.Dict[str, T.Any]:
        """The collated batch."""
        return self.bcache.batch

    def gen(self, name: str):
        """The named generator (a ``LiToDiTTrainer``)."""
        return self.trainer.gen(name)

    def judge(self, name: str) -> torch.nn.Module:
        """The named frozen judge, from the trainer's ``judges`` ModuleDict.

        A registered loss adapter is a plain function and cannot own weights, so a judge lives on
        the trainer and is reached from here. Deliberately NOT memoized or wrapped: a judge is an
        IDENTITY and there is exactly one instance per name, which is the whole reason the
        ``judges:`` block is name-keyed while renders are value-keyed.

        Args:
            name: Key in ``spec.judges``.

        Returns:
            The judge module, already on the trainer's device, frozen and eval-pinned.

        Raises:
            KeyError: If no judge is registered under that name. ``resolve_training_spec``
                validates every ``losses[].judge`` reference at startup, so reaching this means
                an adapter asked for a name its own spec does not declare.
        """
        judges = self.trainer.judges
        if name not in judges:
            raise KeyError(
                f"no judge {name!r} was constructed; declared: {sorted(judges.keys())}. "
                f"`resolve_training_spec` validates `losses[].judge` at startup, so this is an "
                f"adapter asking for a name its loss spec does not carry."
            )
        return judges[name]

    # -- gradient probes -------------------------------------------------
    #
    # THREE INDEPENDENT CADENCES, declared per phase in `phases[].probe` (see
    # `spec.ProbeSpec`), because the three measurements differ in cost by orders of magnitude
    # and one knob for all of them would price the cheap ones at the expensive one's rate:
    #
    #   every_n_runs        ||dL/dx_t|| at every integrator state, plus ||dL/dx1||. A handful
    #                       of `norm()` calls on states that are ALREADY retained (under
    #                       `per_step_grad_ckpt` they ARE the checkpoint boundaries), so
    #                       microseconds and no extra memory. Affordable at 1.
    #   plot_every_n_runs   The ||dL/dx_t|| / ||dL/dx1|| vs ODE-time FIGURE, plus the same
    #                       profile as one rank-0 log line. Cheap (a matplotlib render) but it
    #                       is TensorBoard image volume and log volume, so it gets a rarer
    #                       cadence. Implies the above recorded.
    #   loss_every_n_runs   Per-LOSS ||dL/dx1|| for a render-based loss. Costs one extra
    #                       backward through render + gaussian decode + LPIPS, ~5-15% of the
    #                       phase, and holds that subgraph alive via retain_graph. Expensive.
    #
    # UNITS ARE THIS PHASE'S UPDATES, NOT ITERATIONS, and that is a bug fix rather than a
    # preference -- `ProbeSpec`'s docstring has the three ways the old `train_iter % m` form
    # went wrong, including one that never fired at all. `run_index` makes the conversion
    # exact and stateless.
    #
    # ALL THREE must stay pure functions of `train_iter` (plus rank-uniform config):
    # `_log_metrics` reduces with `sync_dist=True`, which allreduces per key, so two ranks
    # disagreeing about whether to emit a probe KEY would mismatch in that collective --
    # the same hazard `num_buffer_reads` is emitted unconditionally to avoid.
    def _probe_update_count(self, schedule: spec_mod.ScheduleSpec) -> int:
        """How many updates this phase performed before the current one.

        Counts UPDATES rather than active iterations so the cadence stays exact under
        ``schedule.updates_per_iter > 1``, where one active iteration performs several. At
        the default of 1 this is just ``run_index``.

        Args:
            schedule: The owning phase's schedule.

        Returns:
            0 for the phase's very first update, incrementing by one thereafter.
        """
        return schedule.run_index(train_iter=self.train_iter) * schedule.updates_per_iter + self.update_index

    def _probe_fires(self, every_n_runs: int) -> bool:
        """Whether one probe's cadence fires on this update.

        Gates on ``is_active`` itself rather than trusting the caller: that makes "a probe
        only ever fires on an update this phase actually performed" a local property, and
        ``run_index`` is negative before ``first_iter``.

        Args:
            every_n_runs: The cadence from ``phases[].probe``; 0 disables.

        Returns:
            True if this update should run that probe.
        """
        if every_n_runs <= 0 or not self.optimize:
            return False
        schedule = self.trainer.spec.phase(self.phase).schedule
        if not schedule.is_active(train_iter=self.train_iter):
            return False
        return self._probe_update_count(schedule=schedule) % every_n_runs == 0

    @property
    def _probe_spec(self) -> spec_mod.ProbeSpec:
        """This phase's declared probe cadences."""
        return self.trainer.spec.phase(self.phase).probe

    @property
    def grad_probe_enabled(self) -> bool:
        """Whether to RECORD the per-step / ``x1`` gradient norms and log their summaries.

        The OR of the record and plot cadences: plotting a profile that was never recorded
        would draw nothing, so asking for a figure implies recording what it draws.

        Returns:
            True if the cheap hooks should be registered and their summaries logged.
        """
        return self._probe_fires(self._probe_spec.every_n_runs) or self.grad_probe_plot_enabled

    @property
    def grad_probe_plot_enabled(self) -> bool:
        """Whether to draw the gradient-vs-ODE-time figure (and log line) this update.

        Separate from ``grad_probe_enabled`` only because of volume: the summaries are a
        series you plot at any cadence, while the figure is a shape you read occasionally
        and each one is a TensorBoard image.

        Returns:
            True if the profile should be plotted and printed.
        """
        return self._probe_fires(self._probe_spec.plot_every_n_runs)

    @property
    def grad_probe_loss_enabled(self) -> bool:
        """Whether to attribute ``||dL/dx1||`` to each render-based loss this update.

        THE EXPENSIVE PROBE, and the reason it has its own knob: it runs a second backward
        through the render path. Deliberately independent of ``grad_probe_enabled`` -- the
        two answer different questions ("where along the ODE" vs "which loss"), so neither
        implies the other.

        Note ``dmd_kl``'s counterpart is analytic inside ``DMDLoss`` and therefore always
        logged, so in practice this knob gates the COMPARISON between a reward term and the
        KL rather than one number.

        Returns:
            True if the per-loss gradient probe should run.
        """
        return self._probe_fires(self._probe_spec.loss_every_n_runs)

    def _grad_probe_slot(self, key: str) -> T.Dict[int, T.Dict[str, T.Any]]:
        """Get or create the probe dict a set of backward hooks writes into.

        Args:
            key: ``"<rollout>/steps"`` or ``"<rollout>/x1"``.

        Returns:
            The mutable dict, shared with whatever hooks were registered against it.
        """
        return self._grad_probe.setdefault(key, {})

    def _probe_rollout_names(self) -> T.List[str]:
        """Rollout names this phase's losses backprop through, from the SPEC.

        Derived from the spec rather than from what actually ran, so the metric key set is
        identical on every rank and on every probe iteration -- including when a role is
        served from a replay buffer and no rollout happens at all (that row then reports
        0.0 rather than dropping a key). See ``grad_probe_enabled``.

        Returns:
            Sorted rollout names, restricted to ``with_grad`` rollouts.
        """
        names = set()
        for lspec in self.trainer.spec.losses_for_phase(self.phase):
            for binding in lspec.roles.values():
                if binding.rollout is None:
                    continue
                if self.rollout_spec(binding.rollout).with_grad:
                    names.add(binding.rollout)
        return sorted(names)

    def grad_probe_profiles(self) -> T.Dict[str, T.Dict[str, T.Any]]:
        """The raw ``(t, ||dL/dx_t||)`` curve per rollout. CALL ONLY AFTER ``backward()``.

        What ``grad_probe_metrics`` summarizes into five scalars, unreduced -- the input to
        the TensorBoard figure. Unlike the scalars this is allowed to skip rollouts that
        recorded nothing and to report the TRUE step count, because a figure is drawn on
        rank 0 and never goes through a ``sync_dist`` reduction. That is the whole reason
        the figure can show a shape the scalars cannot: no fixed key set, so no padding to
        ``num_steps_max``, so no 0.0 that might mean "not measured" or might mean "zero".

        ``t`` comes from the integrator's own grid (recorded at forward time by the
        sampler), not re-derived here, so a non-uniform schedule would plot correctly.
        ``w`` comes with it, for the same reason: under parameter-space weighting the hooks
        still measure the TRUE, unweighted adjoint, so the raw curve and the effective one
        (``w_t * ||dL/dx_t||``, what the optimizer receives) are two different questions and a
        consumer needs both to tell whether a weight schedule did what it was meant to.

        Returns:
            ``{rollout name: {"t": [float], "norm": [float], "w": [float],
            "x1_grad_norm": float}}``, ascending in ``t``. Rollouts with no recorded steps are
            omitted entirely. Empty when the probe is off.
        """
        if not self.grad_probe_enabled:
            return {}

        out: T.Dict[str, T.Dict[str, T.Any]] = {}
        for name in self._probe_rollout_names():
            steps = self._grad_probe.get(f"{name}/steps", {})
            recorded = [
                (v["t"], float(v["norm"]), float(v.get("w", 1.0))) for _, v in sorted(steps.items()) if "norm" in v
            ]
            if not recorded:
                continue
            x1_probe = self._grad_probe.get(f"{name}/x1", {})
            out[name] = dict(
                t=[t for t, _, _ in recorded],
                norm=[n for _, n, _ in recorded],
                w=[w for _, _, w in recorded],
                x1_grad_norm=float(x1_probe[0]["norm"]) if x1_probe and "norm" in x1_probe[0] else 0.0,
            )
        return out

    def rollout_stats(self) -> T.Dict[str, float]:
        """Per-rollout shape counters: how long the trajectory was, and how much of it learned.

        Separate from the gradient probes and NOT on their cadence: these are a handful of
        floats, free at any frequency, and they are configuration provenance rather than a
        measurement -- with ``num_steps_min/max`` drawn per iteration and ``backprop_from_t`` /
        ``grad_weight_func`` reshaping what each step contributes, none of "how many steps
        carried gradient", "at what weight" or "how much total gradient scale" can be read off
        the config.

        Keys come from the SPEC (see ``_probe_rollout_names``), so they are identical on every
        rank and on every iteration -- including when a role was served from a replay buffer
        and no rollout ran, which reports 0 rather than dropping a key. ``_log_metrics``
        reduces with ``sync_dist``, which allreduces per key.

        The weight summary is four fixed scalars rather than the per-step vector for the same
        reason ``grad_probe_metrics`` summarizes: ``num_steps`` varies while metric KEYS must
        not, so a per-step series would have to be padded and a padded 0.0 is
        indistinguishable from a genuine zero. The shape lives in the probe figure instead.

        Returns:
            Per grad-carrying rollout this phase declares, 0 where nothing was integrated:
                ``<rollout>/num_steps``: Integrator steps taken.
                ``<rollout>/backprop_steps``: Of those, how many carried gradient.
                ``<rollout>/grad_weight_sum``:
                    ``sum_k w_k``. Equals ``num_steps`` when unweighted, so the ratio between
                    the two IS the change in effective step size that ``lr`` / ``grad_clip``
                    have to absorb.
                ``<rollout>/grad_weight_min`` / ``_max``:
                    Range of the resolved weights, over the RETAINED steps only -- a truncated
                    step reports 0.0 and would otherwise pin the min at 0 and hide the actual
                    spread.
                ``<rollout>/grad_weight_eff``:
                    ``(sum w)^2 / sum w^2``, the effective number of contributing steps.
                    Equals ``num_steps`` when unweighted and falls toward 1 as the weight mass
                    concentrates on a single step.
        """
        out: T.Dict[str, float] = {}
        for name in self._probe_rollout_names():
            sample = self._rollouts.get(name, None)
            steps = (sample or {}).get("num_steps", None)
            backprop = (sample or {}).get("num_backprop_steps", None)
            out[f"{name}/num_steps"] = float(steps or 0)
            out[f"{name}/backprop_steps"] = float(backprop or 0)

            weights = list((sample or {}).get("grad_weights", None) or [])
            nonzero = [w for w in weights if w > 0.0]
            total = sum(weights)
            out[f"{name}/grad_weight_sum"] = float(total)
            out[f"{name}/grad_weight_min"] = float(min(nonzero)) if nonzero else 0.0
            out[f"{name}/grad_weight_max"] = float(max(nonzero)) if nonzero else 0.0
            sq = sum(w * w for w in weights)
            out[f"{name}/grad_weight_eff"] = float(total * total / sq) if sq > 0.0 else 0.0
        return out

    def grad_probe_metrics(self) -> T.Dict[str, float]:
        """Summarize the per-step gradient profile. CALL ONLY AFTER ``backward()``.

        The hooks that populate the profile fire during the backward pass, so this is
        meaningless before it and returns zeros.

        Five scalars per rollout rather than one series per integrator step: the step count
        varies (``num_steps_min/max``) while metric KEYS must not, so a per-step series
        would have to be padded to ``num_steps_max`` with zeros -- and a padded 0.0 is
        indistinguishable from a genuinely zero gradient. The SHAPE comes from
        ``grad_probe_profiles`` instead, which a figure can carry without a fixed key set.

        Returns:
            ``{key: float}``, empty when the probe is off. Per rollout:
                ``<rollout>/dLdx_out``:
                    ``||dL/dx_N||`` -- what the phase's losses inject at the ODE output
                    (``t = 1``).
                ``<rollout>/dLdx_in``:
                    ``||dL/dx_1||`` -- what survives back through every integrator step, at
                    the noise end of the trajectory.
                ``<rollout>/dLdx_max``:
                    The largest per-step norm anywhere along the chain.
                ``<rollout>/dLdx_in_over_out``:
                    ``dLdx_in / dLdx_out``, i.e. the LEFTMOST POINT of the normalized figure
                    -- the two are the same quantity, so they must agree. THE diagnostic:
                    ``<< 1`` means the gradient vanishes before reaching the early
                    high-noise steps (so truncated backprop is free); ``>> 1`` means the
                    Jacobian product amplifies going back, i.e. tail explosion.
                ``<rollout>/x1_grad_norm``:
                    ``||dL/dx1||`` measured by an independent hook on the sampled latent.
                    Should equal ``dLdx_out``; a mismatch means the probe itself is wrong,
                    which is why both are reported.
        """
        if not self.grad_probe_enabled:
            return {}

        out: T.Dict[str, float] = {}
        for name in self._probe_rollout_names():
            steps = self._grad_probe.get(f"{name}/steps", {})
            x1_probe = self._grad_probe.get(f"{name}/x1", {})
            # `float()` here rather than in the hooks: converting a tensor forces a device
            # sync, and doing that per step INSIDE the backward would serialize num_steps
            # stalls into it.
            profile = {k: float(v["norm"]) for k, v in sorted(steps.items()) if "norm" in v}
            first = profile[min(profile)] if profile else 0.0
            last = profile[max(profile)] if profile else 0.0

            out[f"{name}/dLdx_in"] = first
            out[f"{name}/dLdx_out"] = last
            out[f"{name}/dLdx_max"] = max(profile.values()) if profile else 0.0
            # 0.0 rather than inf/nan when `last` is 0: a zero denominator here means the
            # probe recorded nothing (buffer read, or a grad-free update), and a nan would
            # poison the sync_dist reduction for every rank.
            out[f"{name}/dLdx_in_over_out"] = (first / last) if last > 0.0 else 0.0
            out[f"{name}/x1_grad_norm"] = float(x1_probe[0]["norm"]) if x1_probe and "norm" in x1_probe[0] else 0.0
        return out

    # -- providers: delegated to the batch cache -------------------------
    def real_latent(self, generator: str) -> T.Dict[str, T.Optional[torch.Tensor]]:
        """Normalized, detached tokenizer latent. See ``_BatchCache.real_latent``."""
        return self.bcache.real_latent(generator=generator)

    def compute_cond_tokens(
        self,
        generator: str,
        grad: bool,
        cond: T.Optional[T.Mapping[str, T.Any]] = None,
    ) -> T.Dict[str, torch.Tensor]:
        """Run ``generator``'s patch encoder on a conditioning input.

        Named ``compute_`` rather than ``cond_tokens`` because, unlike every other
        provider on this class, it memoizes NOTHING -- each call is a fresh encoder
        forward. The name is the warning label.

        Every generator owns its own patch encoder, so this is simply that encoder run
        on that generator's views. There used to be a ``cond_from`` mechanism that let one
        generator consume another's tokens; it was removed once it turned out to be an
        efficiency feature rather than the correctness requirement it was documented as
        (see ``compute_dmd_fake_flow_matching_loss``).

        Recomputing is a deliberate reversal, and worth explaining because caching looks
        obviously right:

        The live tensor carries a graph through the encoder's trainable head, and a
        graph can be backpropped once. Sharing one across phases therefore needed a
        claim protocol (exactly one phase may take it with grad) AND eager construction
        before the first ``toggle_optimizer`` -- because ``toggle_optimizer`` flips
        ``requires_grad`` on every other optimizer's parameters, so if the first phase to
        ask did not own the encoder, the forward happened with the encoder switched off
        and the owning phase's later ``grad=True`` request handed back a tensor with no
        path to it. The encoder then silently never trained: no error, plausible loss
        curve. Two coupled mechanisms guarding one hazard, for one saved forward.

        Recomputing removes the hazard by construction. Each caller gets a graph built
        under its OWN phase's toggle state, so ``grad=True`` in the owning phase always
        reaches the encoder, and "backward a second time" is impossible because no graph
        is shared. ``grad=False`` runs under ``no_grad``, which is strictly cheaper than
        detaching a live graph (no activations are retained at all).

        THE ARITHMETIC, since this trades compute for simplicity. DINOv2's trunk is
        frozen, so a forward builds graph nodes only for the trainable head. On the
        singleview_dmd recipe a full iteration asks 4-5 times (each phase's rollout, plus
        the DMD scores' conditioning) where it previously asked once. A DINOv2-L forward
        over 1036px is order 0.3 TFLOPs per view against 100+ for a 15-30 step
        checkpointed DiT rollout -- so ~1% of the step. For a rollout-free recipe (`fm`,
        `af`) there is exactly ONE request per step either way, so nothing regresses
        where the encoder is a large fraction of the cost.

        The INPUT it reads is batch-derived and detached, so that stays memoized on
        ``_BatchCache.cond_inputs``; only the encoder forward is repeated.

        Args:
            generator: Generator needing conditioning.
            grad: Build a graph through the encoder (i.e. this caller trains it).
            cond:
                A conditioning input from ``build_cond_inputs`` to encode instead of this
                generator's slice of the current batch. The caller that needs it is a
                sample replayed from a buffer: that latent came from a PAST batch, and
                encoding the current one instead would fit a conditional score against
                conditioning its samples never came from -- the wrong conditional, not a
                stale one, and invisible in the loss.

        Returns:
            dict with:
                tokens: (b, m, d), carrying a graph iff ``grad``.
        """
        gen = self.trainer.gen(generator)
        cond = cond if cond is not None else self.bcache.cond_inputs(generator=generator)
        with contextlib.nullcontext() if grad else torch.no_grad():
            tokens = gen.get_image_conditioning(
                straight_rgb=cond["rgb"],  # (b, q', h, w, 3) [0, 1] straight
                alpha=cond["alpha"],  # (b, q', h, w, 1) [0, 1]
                # Required, not optional: `get_image_conditioning` asserts on these when
                # the generator sets any of cond_use_patch_origin / cond_use_patch_plucker
                # / cond_use_pixel_plucker, so omitting them made every camera-conditioned
                # generator unusable under this trainer. Inert for the rest -- the encoder
                # only consults them where camera-derived inputs exist.
                H_c2w=cond["H_c2w"],  # (b, q', 4, 4)
                intrinsic=cond["intrinsic"],  # (b, q', 3, 3) at (width_px, height_px)
                drop_camera=cond["drop_camera"],  # (b,) bool or None
            )  # (b, m, d)
        return dict(tokens=tokens)

    # -- providers: per-phase --------------------------------------------
    def register_rollout(self, rspec: spec_mod.RolloutSpec) -> str:
        """Make an undeclared rollout spec available to this context by name.

        Args:
            rspec: The spec to register. Its ``name`` becomes the lookup key and the
                memo key, so it must not collide with a declared rollout.

        Returns:
            The rollout name, for passing to ``rollout`` / ``decode`` / ``render``.
        """
        assert rspec.name not in self.trainer.spec.rollouts, (
            f"ad-hoc rollout {rspec.name!r} collides with a declared one; derived names are prefixed "
            f"(see SamplerSpec.rollout_name) precisely to avoid this."
        )
        self._adhoc_rollouts[rspec.name] = rspec
        return rspec.name

    def rollout_spec(self, name: str) -> spec_mod.RolloutSpec:
        """Look up a rollout spec, declared or registered ad hoc.

        Args:
            name: Rollout name.

        Returns:
            The spec.
        """
        rspec = self._adhoc_rollouts.get(name, None)
        return rspec if rspec is not None else self.trainer.spec.rollouts[name]

    def resolved_num_steps(self, rspec: spec_mod.RolloutSpec) -> int:
        """The ODE step count to use for ``rspec`` on this iteration.

        For a fixed-step rollout this is just ``rspec.num_steps``. For a
        randomized one (``num_steps_min/max``) it is the value drawn ONCE for this
        iteration in ``LiToDiTMultiTrainer._draw_iteration_randoms`` using
        ``generator_shared``, which is seeded identically on every rank.

        Drawing per family instead would be doubly wrong: DDP ranks would disagree
        on the graph and deadlock in the collective, and the value would vary
        within an iteration so two losses naming the same rollout would silently
        stop sharing it.

        Args:
            rspec: The rollout spec.

        Returns:
            Number of integrator steps.
        """
        if not rspec.is_num_steps_random:
            return int(rspec.num_steps)
        drawn = self.iter_draw.get(f"num_steps::{rspec.name}", None)
        assert drawn is not None, (
            f"rollout {rspec.name!r} has num_steps_min/max but no per-iteration draw was made. "
            f"_draw_iteration_randoms must cover every randomized rollout."
        )
        return int(drawn)

    def rollout_name_for(self, lspec: spec_mod.LossSpec, role: str) -> str:
        """The rollout name bound to one role of one loss, asserted to exist.

        Adapters used to resolve a ``RolloutSpec`` themselves and pass its ``.name`` back
        so this class could look the same spec up again. Taking (loss, role) removes that
        round-trip and lets the failure message name the ROLE, which is what the reader
        needs: "which of my three roles is missing a rollout" was previously unanswerable.

        Args:
            lspec: The loss being computed.
            role: One of its declared roles.

        Returns:
            The rollout name, for passing to ``rollout`` / ``decode`` / ``render``.

        Raises:
            AssertionError: If the role is not declared, or is bound without a rollout.
        """
        assert role in lspec.roles, (
            f"loss {lspec.name!r} ({lspec.loss_type}) has no role {role!r}; declared: {sorted(lspec.roles)}"
        )
        binding = lspec.roles[role]
        assert binding.rollout is not None, (
            f"loss {lspec.name!r} ({lspec.loss_type}) needs a rollout on role {role!r} -- it operates on a "
            f"GENERATED sample of {binding.module!r}. Add `rollout: <name>` to that role."
        )
        return binding.rollout

    def rollout_for(self, lspec: spec_mod.LossSpec, role: str) -> T.Dict[str, T.Any]:
        """The sample bound to ``role``: from its replay buffer if drawn, else rolled out.

        This is where a buffer read is decided, because ``rollout`` takes only a name and
        the buffer binding lives on the ROLE (see ``RoleBinding.buffer``).

        The result is memoized under the rollout NAME, in the same dict a computed
        rollout uses -- so ``_StepContext.rollout``'s promise that every loss naming one
        rollout gets the same tensor object holds whichever way it was obtained. That is
        also why the draw is keyed by rollout name rather than by role, and why
        ``_validate_references`` makes two roles naming one rollout agree on their read
        policy.

        Three conditions must all hold to serve from the buffer, and each falls back
        silently to the rollout:

        * The role names a buffer and the per-iteration draw came up true. When
          ``buffer_draw_synced`` (the default) that draw is rank-shared, so every rank
          reads or rolls out together -- not for correctness (both paths give gradient to
          exactly the same parameters) but for wall-clock: DDP's backward all-reduce is a
          barrier, so one rank rolling out costs every rank the wait.
        * The buffer has an instance for this split. A ``split: "train"`` buffer simply
          does not exist during validation, which is how validation is kept off the
          replay path without a special case here.
        * ``train_iter >= binding.first_iter_from_buffer``. Gates on training PROGRESS,
          which pool population is no proxy for: a pool fed every iteration is full long
          before a generator phase with ``first_iter: 1000`` has stepped once.
        * ``can_serve`` -- it holds enough rows for the draw AND has reached its
          ``min_size``. This makes warmup self-healing: a recipe whose writer phase has
          ``first_iter: 1000`` rolls out for 1000 iterations and starts replaying once the
          pool has warmed, with no cold-start knob.

        A read additionally requires ``batch_size: 1``, asserted rather than fallen back
        from so a config that cannot ever replay says so at once. Entries carry their own
        conditioning view selection and may differ in how many views they used, so a
        multi-sample draw would be ragged; see ``_RolloutBuffer.sample``.

        Args:
            lspec: The loss being computed.
            role: One of its declared roles; see ``rollout_name_for``.

        Returns:
            Same keys as ``rollout``, including ``cond``, ``rgbd``, ``text`` and
            ``provenance`` -- a replayed sample carries the conditioning it was generated
            from, the caption it was generated under, and every view its batch delivered; a
            live one carries the current batch's; and both are shaped identically so a
            consumer never branches on provenance.
            ``from_buffer`` says which path ran, and ``num_steps`` is None on a replayed
            sample: nothing rolled out, so no step count applies.
        """
        name = self.rollout_name_for(lspec=lspec, role=role)
        if name in self._rollouts:
            return self._rollouts[name]

        binding = lspec.roles[role]
        served = self._serve_from_buffer(binding=binding, rollout_name=name)
        if served is not None:
            self._rollouts[name] = served
            self.stats.num_buffer_reads += 1
            return served
        return self.rollout(name)

    def _serve_from_buffer(
        self,
        binding: spec_mod.RoleBinding,
        rollout_name: str,
    ) -> T.Optional[T.Dict[str, T.Any]]:
        """Try to satisfy one role from its replay buffer.

        Args:
            binding: The role's binding; ``buffer`` / ``prob_from_buffer`` are read here.
            rollout_name: The rollout this would stand in for; also the draw key.

        Returns:
            A rollout-shaped dict, or None to fall back to the live rollout.
        """
        if binding.buffer is None:
            return None
        buf = self.trainer.rollout_buffer(name=binding.buffer, split=self.split)
        if buf is None:
            return None  # no instance for this split (e.g. a train-only buffer in valid)

        if binding.buffer_draw_synced:
            drawn = self.iter_draw.get(f"from_buffer::{rollout_name}", None)
            assert drawn is not None, (
                f"rollout {rollout_name!r} is read from buffer {binding.buffer!r} with "
                f"`buffer_draw_synced: true` but no per-iteration draw was made. "
                f"_draw_iteration_randoms must cover every buffer-reading rollout."
            )
            # ONE value for the whole iteration, so every reach of this method for this
            # rollout sees it -- across two phases naming it, and across all of a phase's
            # `updates_per_iter` repeats. Expected rollout count is unchanged; only the
            # variance rises. Deliberate, and not drawn per call because `generator_shared`
            # must be consumed in a rank-uniform order and `_draw_iteration_randoms` is its
            # one site. See `RoleBinding.buffer_draw_synced`.
        else:
            # Deliberately local and unsynced: the caller asked for it, and per-rank
            # decisions are safe here because both paths give gradient to the same
            # parameters. Costs wall-clock under DDP; see RoleBinding.buffer_draw_synced.
            drawn = bool(torch.rand(()) < binding.prob_from_buffer)
        if not drawn:
            return None

        # Placed AFTER the draw so a `prob_from_buffer: 0` binding costs nothing at any
        # batch size, and before `can_serve` so it fires during warmup rather than
        # thousands of iterations later when the pool first fills.
        rows = int(self.bcache.batch["rgbd_dict_cond"]["rgb"].shape[0])
        assert rows == 1, (
            f"a buffer read needs batch_size 1, but this batch holds {rows} samples. Each stored entry "
            f"carries its own conditioning view selection and entries may differ in how many views they "
            f"used, so a multi-sample draw would be ragged in the view dimension -- and after encoding, in "
            f"the token dimension. Set batch_size to 1, or drop the `buffer` binding on this role."
        )
        # Two policy gates, and they answer different questions: this one asks whether the
        # RUN is far enough along for replay to be acceptable, `can_serve` whether the POOL
        # has a population to draw from. Both after the assert above, which is a config
        # validity check and wants to fire on iteration 0 rather than at `first_iter`.
        if self.train_iter < binding.first_iter_from_buffer:
            return None
        if not buf.can_serve(rows=rows):
            return None

        drew = buf.sample(rows=rows, device=self.trainer.device)
        return dict(
            x1=drew["x1"],  # (b, nl, dl) normalized, detached
            traj=None,
            spec=self.rollout_spec(rollout_name),
            num_steps=None,  # nothing was integrated
            num_backprop_steps=None,  # and therefore nothing was truncated either
            grad_weights=None,  # nor weighted; `rollout_stats` reports 0 for every summary
            # Built from the STORED views with the STORED indices and mask -- never
            # re-derived from the reading generator's `num_cond_views`, which would make
            # one row decode differently depending on who read it.
            cond=build_cond_inputs(
                rgbd=drew["rgbd"],
                view_indices=drew["cond_view_indices"],
                drop_camera=drew["drop_camera"],
            ),
            rgbd=drew["rgbd"],  # every view the originating batch delivered
            # THIS row's object transform, from the same draw as `x1` -- never the current batch's.
            # A synthesized camera composed in the object frame is posed with it, so a mismatch
            # orbits the wrong axis at the wrong scale and neither crashes nor shows in the loss.
            # None when the writing dataset mode emitted no transform; `render_cameras` is where
            # that becomes an error, and only for `compose_in_object_coord: true`.
            H_obj2world=None if drew["obj2world"] is None else drew["obj2world"]["H_obj2world"],  # (b, 4, 4)
            scale_obj2world=None if drew["obj2world"] is None else drew["obj2world"]["scale_obj2world"],  # (b,)
            provenance=drew["provenance"],
            # THIS row's caption, not the reading batch's -- see `_RolloutBuffer.append`.
            text=drew["text"],  # (1,) list of str, or None
            from_buffer=True,
        )

    def _batch_obj2world(self) -> T.Optional[T.Dict[str, torch.Tensor]]:
        """The batch's object->world similarity, or None if this dataset mode omits it.

        ONE reader for the two places that need it -- the live rollout record and the buffer write
        -- so they cannot disagree about the key names or about what absence means.

        OPTIONAL rather than required, because only ``compose_in_object_coord: true`` consumes it:
        ``lito_img_cond_ldm`` and ``img_cond_ldm`` emit it, ``vpg_generator_with_pcd_with_cond`` and
        hand-built test batches do not, and requiring it would break those for a field they never
        read. ``render_cameras`` is where absence becomes an error, with a message naming the
        dataset mode -- which is the only place a useful one can be written.

        Args:
            None.

        Returns:
            dict with ``H_obj2world`` (b, 4, 4) and ``scale_obj2world`` (b,), or None. Both keys
            or neither: a batch carrying one is a dataset bug, not a supported state.
        """
        batch = self.bcache.batch
        present = [key for key in ("H_obj2world", "scale_obj2world") if key in batch]
        if not present:
            return None
        assert len(present) == 2, (
            f"the batch carries {present} but not both of ('H_obj2world', 'scale_obj2world'). They are "
            f"the two halves of ONE similarity and are useless apart -- the rotation without the scale "
            f"poses a camera at the wrong distance, the scale without the rotation about the wrong axis. "
            f"Emit both from the dataset mode or neither."
        )
        H_obj2world = batch["H_obj2world"]  # (b, 4, 4)
        # The structural invariant `convert_H_c2obj_to_H_c2w` is built on: object->world is a PURE
        # rotation and the scalar is the separate field. Checked here, once per rollout on a (b, 4, 4),
        # rather than per sample in a dataloader worker. A nonzero block would mean the dataset started
        # folding the translation or the scale in, which makes `diag(s,s,s,1) @ H` look correct and
        # silently returns a sheared camera.
        assert (H_obj2world[..., :3, 3] == 0).all() and (H_obj2world[..., 3, :3] == 0).all(), (
            f"H_obj2world must be a PURE rotation with zero translation, but its translation block is "
            f"{H_obj2world[..., :3, 3].abs().max().item():.3e} at most. The scale lives in "
            f"`scale_obj2world` and is applied to translations ONLY -- see "
            f"`multi.cameras.convert_H_c2obj_to_H_c2w`. If the dataset now premultiplies them, that "
            f"function has to change too, not just this assert."
        )
        return dict(
            H_obj2world=H_obj2world,  # (b, 4, 4)
            scale_obj2world=batch["scale_obj2world"],  # (b,)
        )

    def _write_to_buffer(
        self,
        rspec: spec_mod.RolloutSpec,
        x1: torch.Tensor,
        cond: T.Mapping[str, T.Any],
        num_steps: int,
    ):
        """Store a freshly computed rollout into the buffer it declares, if any.

        Detaches, so a ``with_grad: true`` rollout may write -- and that is the intended
        topology: the generator phase's expensive differentiable rollout fills the pool
        the fake-score phase reads, which is why the write is never gated on the read.

        Stores EVERY conditioning view the batch delivered, not just the ones that formed
        the conditioning input, together with the indices that selected them. The extra
        views cost ~13 MB per sample and buy two things: a replayed sample can be rendered
        against its own ground truth from any viewpoint, and a reader never has to agree
        with the writer about view selection.

        A no-op outside the buffer's declared split, so validation never contributes to a
        training pool. Ad-hoc rollouts derived from validation samplers carry
        ``save_to_buffer=None``, so plotting cannot write either.

        Args:
            rspec: The rollout that just ran.
            x1: (b, nl, dl), its sampled latent.
            cond: The conditioning input it was generated from, from ``build_cond_inputs``.
            num_steps: The step count actually integrated, for the provenance record.
        """
        if rspec.save_to_buffer is None:
            return
        buf = self.trainer.rollout_buffer(name=rspec.save_to_buffer, split=self.split)
        if buf is None:
            return

        buf.append(
            x1=x1,  # (b, nl, dl)
            rgbd=self.bcache.batch["rgbd_dict_cond"],
            # Stored for the same reason the views are: a replayed latent must be posed with ITS
            # object's transform, not whichever object the reading batch happens to hold.
            obj2world=self._batch_obj2world(),
            cond_view_indices=cond["view_indices"],
            drop_camera=cond["drop_camera"],
            # (b,) list of str, or None when the dataset delivers no captions. Written for the
            # same reason `rgbd` is: the pool must hold what this sample was conditioned on.
            text=self.bcache.batch.get("text", None),
            provenance=dict(
                generator=rspec.generator,
                rollout=rspec.name,
                engine=rspec.engine,
                # The RESOLVED count, not the spec's min/max: a randomized rollout draws
                # per iteration, so the spec cannot say what this sample actually cost.
                num_steps=num_steps,
                cfg_scale=rspec.cfg_scale,
                use_ema=rspec.use_ema,
                train_iter=self.train_iter,
            ),
        )
        self.stats.num_buffer_writes += 1

    def rollout(self, name: str) -> T.Dict[str, T.Any]:
        """Roll the named generator out, memoized for this phase.

        Unifies the three rollout implementations that exist in
        ``LiToDiTTrainer`` (``imf_sampling_with_grad``,
        ``e2e_sample_latent_with_grad``, and the inline Euler loop the GAN trainer
        keeps in ``_sample_fake_latent``) behind ``spec.engine``. That unification
        is what lets one rollout serve several families.

        HOW THE SAMPLED LATENT IS SHARED. Every loss in a phase that names this rollout
        gets THE SAME TENSOR OBJECT, carrying THE SAME autograd graph -- not an equal copy.
        The memo is ``self._rollouts``, keyed by rollout NAME, so whichever loss asks
        first pays for the ODE and the rest hit the dict.

        In the ``singleview_dmd`` recipe that is `img_recon` and `dmd_kl` in
        ``opt_generator``, both defaulting to the phase's ``q_grad``: `img_recon` triggers
        it (through ``render`` -> ``decode`` -> here) and `dmd_kl` reuses it. Verified
        behavior, not intent -- ``ctx.stats.num_rollouts`` reports 1 and is logged as
        ``{phase}/num_rollouts``.

        Three consequences worth knowing, because they are what make this safe rather than
        merely cheap:

        * ONE BACKWARD SUFFICES. The phase objective is ``sum_i(weight_i * loss_i)`` and
          exactly one ``manual_backward`` runs on it. Because the losses share one graph
          rather than owning separate ones, that single backward accumulates every loss's
          contribution through the rollout -- there is no "backward through the graph a
          second time", and the activation memory does not multiply by the number of
          losses.
        * SHARING IS PER PHASE UPDATE. ``_StepContext`` is constructed and ``del``-ed
          around each update, precisely so this graph dies before the next phase builds
          its own. Two phases naming the same rollout therefore each pay for one -- the
          memo is on the context, deliberately NOT on the batch-level ``_BatchCache``,
          which holds only detached values.
        * THE KEY IS THE NAME, NOT THE SETTINGS. Two losses naming two rollouts that
          happen to be identical get two rollouts. That is why naming them in config is
          the mechanism: sharing is visible in the YAML, and
          ``{phase}/num_rollouts`` says immediately when it did not happen.

        Args:
            name: Key in ``spec.rollouts``.

        Returns:
            dict with:
                x1:
                    (b * group_size, nl, dl) final latent in NORMALIZED space.
                    Carries a graph iff ``spec.with_grad``.
                traj:
                    None unless ``spec.record_trajectory`` (reserved for RL; see
                    the module docstring on why this key exists now).
                spec:
                    The ``RolloutSpec`` used, so a consumer can key its own cache.
                num_steps:
                    The resolved step count for this iteration.
                num_backprop_steps:
                    How many of those steps carried gradient, after
                    ``spec.backprop_from_t`` truncation. Equals ``num_steps`` for an
                    untruncated grad rollout, 0 for a grad-free one, and None for a sample
                    served from a replay buffer (nothing was integrated).
                cond:
                    The conditioning input this sample was generated from, from
                    ``build_cond_inputs``. Uniform with what ``rollout_for`` returns for a
                    replayed sample, so a consumer needing sample and conditioning matched
                    need not know which path produced it.
                rgbd:
                    EVERY conditioning view the batch delivered -- ``rgb``, ``alpha``,
                    ``H_c2w``, ``intrinsic`` -- not only those ``cond`` selected. What
                    ``render`` slices for its own view set.
                provenance:
                    One dict per row: which generator / rollout / engine / resolved step
                    count / cfg / EMA produced it, and at which iteration. A live rollout
                    shares one record across the batch; a replayed one may mix rows from
                    several writes.

                    NOTE ``cond`` and ``rgbd`` are ``(b, ...)`` while ``x1`` is
                    ``(b * group_size, ...)``. At ``group_size > 1`` a consumer must
                    expand them itself, as ``render`` does -- and a buffer cannot be
                    written by a grouped rollout at all, precisely because one stored row
                    pairs one sample with one conditioning input.
                text:
                    ``(b,)`` list of str -- the caption each sample was conditioned on --
                    or None when the dataset delivers none (the released dataset loader
                    delivers no captions). Length ``b``, NOT ``b * group_size``:
                    it obeys the NOTE above, so a consumer expands it with
                    ``repeat_interleave`` semantics to match the flatten order ``render``
                    produces. That is ``[t for t in text for _ in range(group_size)]``, and
                    getting it wrong pairs prompts with the wrong samples silently.
                from_buffer:
                    False here. See ``rollout_for``.
        """
        if name in self._rollouts:
            # Same object, same graph: see HOW THE SAMPLED LATENT IS SHARED above.
            return self._rollouts[name]

        rspec = self.rollout_spec(name)
        gen = self.gen(rspec.generator)
        num_steps = self.resolved_num_steps(rspec)

        # Built ONCE and both encoded and recorded, so "the conditioning this sample was
        # generated from" is that fact rather than a second lookup that could differ.
        cond = self.bcache.cond_inputs(generator=rspec.generator, rollout=rspec)

        # A rollout that carries grad needs a graph through the encoder -- that is how
        # the patch encoder learns from a render loss. A grad-free one runs the encoder
        # under no_grad, so it retains no activations. Requested once here and reused by
        # every loss naming this rollout, since the rollout itself is memoized.
        cond_tokens = self.compute_cond_tokens(
            generator=rspec.generator,
            grad=rspec.with_grad,
            cond=cond,
        )["tokens"]  # (b, m, d)

        if rspec.group_size > 1:
            # Group-relative RL draws several samples per conditioning. Expanding
            # here keeps every downstream provider shape-agnostic; the family
            # reshapes (b*g, ...) -> (b, g, ...) for its own advantage math.
            cond_tokens = cond_tokens.repeat_interleave(rspec.group_size, dim=0)  # (b*g, m, d)

        b = cond_tokens.shape[0]
        x0 = torch.randn(b, gen.num_latent, gen.dim_latent, device=self.trainer.device)  # (b*g, nl, dl)

        # Opt-in gradient measurement. The per-step slot is allocated BEFORE the engine runs
        # because the hooks are registered inside it; both slots are filled during
        # `backward()` and read afterwards by `grad_probe_metrics`. Only for a rollout that
        # carries grad -- there is nothing to hook otherwise.
        probing = rspec.with_grad and self.grad_probe_enabled
        step_probe = self._grad_probe_slot(f"{name}/steps") if probing else None

        # Resolved HERE as well as inside the sampler, from the same helper and the same
        # arguments, because this is what gets REPORTED (`backprop_steps`, `grad_weight_*`).
        # Duplicating the call is cheap (a linspace and a list comprehension) and is the
        # price of never letting the logged numbers and the executed ones come from two
        # different definitions.
        resolved_grad = (
            gen.resolve_step_grad_weights(
                num_steps=num_steps,
                grad_weight_func=rspec.grad_weight_func,
                grad_weight_at_t=rspec.grad_weight_at_t,
                backprop_from_t=rspec.backprop_from_t,
            )
            if rspec.with_grad
            else dict(weights=[], backprop_start=0)
        )

        # A grad-free rollout must not build a graph at all; wrapping it in
        # no_grad also lets the engines share one code path.
        ctx = contextlib.nullcontext() if rspec.with_grad else torch.no_grad()
        with ctx:
            x1 = self._run_engine(
                gen=gen,
                rspec=rspec,
                x0=x0,  # (b*g, nl, dl)
                cond_tokens=cond_tokens,  # (b*g, m, d)
                num_steps=num_steps,
                grad_probe=step_probe,
            )  # (b*g, nl, dl)

        if probing and x1.requires_grad:
            x1_probe = self._grad_probe_slot(f"{name}/x1")
            x1_probe[0] = dict(t=1.0)

            def _record_x1_grad(grad: torch.Tensor):
                """Record ``||dL/dx1||``, summed over every loss in this phase.

                Registered HERE rather than inside the engine, and therefore deliberately
                redundant with the last per-step hook: agreement between ``x1_grad_norm``
                and ``dLdx_out`` is a self-check on the probe. It is also the only probe an
                engine with no per-step support could still report.

                Args:
                    grad: (b*g, nl, dl), the accumulated gradient at the sampled latent.
                """
                x1_probe[0]["norm"] = grad.detach().norm()  # (,)

            x1.register_hook(_record_x1_grad)

        out = dict(
            x1=x1,  # (b*g, nl, dl) normalized
            traj=None,  # reserved for RL; see RolloutSpec.record_trajectory
            spec=rspec,
            num_steps=num_steps,
            # How much of the trajectory actually carried gradient, and how much each step
            # contributed. From the SAME helper the samplers weight and truncate with, so the
            # reported numbers cannot drift from the behavior -- and worth logging rather than
            # re-derived, because `num_steps` is drawn per iteration, so neither "how much did
            # I truncate" nor "what did the weights resolve to" is a constant.
            num_backprop_steps=(num_steps - resolved_grad["backprop_start"]) if rspec.with_grad else 0,
            grad_weights=resolved_grad["weights"] if rspec.with_grad else [],
            cond=cond,
            rgbd=self.bcache.batch["rgbd_dict_cond"],
            # This batch's object transform, matching the replayed record's keys exactly so a
            # consumer never has to know which path a sample came from. NOT expanded by
            # `group_size` -- like `rgbd`, that is the reader's job (see `render_cameras`).
            **(self._batch_obj2world() or dict(H_obj2world=None, scale_obj2world=None)),
            # (b,) list of str, or None when the dataset delivers no captions. Left UNEXPANDED at
            # `group_size > 1`, exactly like `cond` and `rgbd` above -- see the NOTE below.
            text=self.bcache.batch.get("text", None),
            provenance=[
                dict(
                    generator=rspec.generator,
                    rollout=rspec.name,
                    engine=rspec.engine,
                    num_steps=num_steps,
                    cfg_scale=rspec.cfg_scale,
                    use_ema=rspec.use_ema,
                    train_iter=self.train_iter,
                )
            ]
            * b,
            from_buffer=False,
        )
        self._rollouts[name] = out
        self.stats.num_rollouts += 1
        self._write_to_buffer(rspec=rspec, x1=x1, cond=cond, num_steps=num_steps)
        return out

    @staticmethod
    def _run_engine(
        gen,
        rspec: spec_mod.RolloutSpec,
        x0: torch.Tensor,
        cond_tokens: torch.Tensor,
        num_steps: int,
        grad_probe: T.Optional[T.Dict[int, T.Dict[str, T.Any]]] = None,
    ) -> torch.Tensor:
        """Dispatch one rollout to the matching ``LiToDiTTrainer`` sampler.

        Kept static and free of context state so it reads as what it is: a pure
        adapter from ``RolloutSpec`` to the three existing samplers.

        Args:
            gen: The ``LiToDiTTrainer`` to roll out.
            rspec: Rollout spec (engine, method, grad settings).
            x0: (b, nl, dl) initial noise in normalized space.
            cond_tokens: (b, m, d) conditioning.
            num_steps: Number of integrator steps for this iteration.
            grad_probe:
                DIAGNOSTIC. ``{step index: ||dL/dx_k||}`` filled by backward hooks; see
                ``_StepContext.grad_probe_metrics``. Asserted unsupported rather than
                silently dropped for an engine with no differentiable stepping, since a
                silently-empty probe reads as "no gradient" instead of "not measured".

        Returns:
            (b, nl, dl) sampled latent in normalized space.

        Raises:
            NotImplementedError: On an engine/grad combination with no sampler.
                ``resolve_training_spec`` rejects these at startup, so reaching
                here means the spec and this dispatch have drifted.
        """
        # Under `no_grad` there is no backward, so neither backprop strategy does
        # anything -- and `rspec.grad_method` is then whatever the spec left it as,
        # including the "none" sentinel `SamplerSpec.to_rollout_spec` puts on every
        # validation sampler. Neither sampler accepts "none", so it is normalized here
        # rather than passed through: doing the latter raised
        # `NotImplementedError: unknown e2e_grad_method: 'none'` on the first fm
        # validation epoch. "unrolled" is the right target because it is the one that
        # adds no checkpoint machinery around a forward that will never be backpropped.
        grad_method = rspec.grad_method if rspec.with_grad else "unrolled"
        # Same reasoning, same gating for both engines: recomputing an FFN in backward
        # is meaningless when there is no backward.
        ffn_ckpt = rspec.ffn_use_grad_checkpointing if rspec.with_grad else False

        if rspec.engine == "fm":
            # The only differentiable multi-step FM sampler. `grad_method`
            # selects unrolled / per-step checkpointed / adjoint backprop.
            return gen.e2e_sample_latent_with_grad(
                x0=x0,  # (b, nl, dl)
                cond_tokens=cond_tokens,  # (b, m, d)
                num_steps=num_steps,
                method=rspec.method,
                grad_method=grad_method,
                cfg_scale=rspec.cfg_scale,
                ffn_use_grad_checkpointing=ffn_ckpt,
                grad_probe=grad_probe,
                backprop_from_t=rspec.backprop_from_t,
                grad_weight_func=rspec.grad_weight_func,
                grad_weight_at_t=rspec.grad_weight_at_t,
            )

        if rspec.engine == "imf":
            # `imf_sampling` just forwards to `imf_sampling_with_grad`; calling the
            # grad-capable entry point directly (already inside no_grad when
            # with_grad is False) keeps one call site.
            return gen.imf_sampling_with_grad(
                x0=x0,  # (b, nl, dl)
                use_ema=rspec.use_ema,
                cfg_scale=rspec.cfg_scale,
                cond_tokens=cond_tokens,  # (b, m, d)
                num_steps=num_steps,
                method=rspec.method,
                grad_method=grad_method,
                ffn_use_grad_checkpointing=ffn_ckpt,
                grad_probe=grad_probe,
                backprop_from_t=rspec.backprop_from_t,
                grad_weight_func=rspec.grad_weight_func,
                grad_weight_at_t=rspec.grad_weight_at_t,
            )

        if rspec.engine == "imf_inst":  # imf used as velocity estimator
            # No differentiable variant exists (the inner velocity helper is
            # @torch.no_grad), which resolve_training_spec enforces.
            assert not rspec.with_grad
            assert grad_probe is None, "engine 'imf_inst' has no differentiable stepping to probe"
            assert rspec.backprop_from_t is None, (
                "engine 'imf_inst' has no differentiable stepping to truncate; resolve_training_spec "
                "rejects backprop_from_t on a grad-free rollout, so reaching here means the two drifted."
            )
            assert rspec.grad_weight_func is None, (
                "engine 'imf_inst' has no differentiable stepping to weight; resolve_training_spec "
                "rejects grad_weight_func on a grad-free rollout, so reaching here means the two drifted."
            )
            return gen.imf_instantaneous_sampling(
                x0=x0,  # (b, nl, dl)
                use_ema=rspec.use_ema,
                cfg_scale=rspec.cfg_scale,
                cond_tokens=cond_tokens,  # (b, m, d)
                num_steps=num_steps,
                method=rspec.method,
            )

        raise NotImplementedError(f"rollout engine {rspec.engine!r} has no sampler dispatch")

    def _view_indices(
        self,
        view_indices: T.Optional[T.Sequence[int]],
        rgbd: T.Mapping[str, torch.Tensor],
    ) -> T.Tuple[int, ...]:
        """Resolve and validate the conditioning views a render should cover.

        Args:
            view_indices:
                Explicit indices into ``rgbd``, or None for the first
                ``main_generator.num_cond_views``.
            rgbd:
                The bundle being rendered against -- the current batch's for a live
                sample, the stored one for a replayed sample. Taken as an argument rather
                than read off the batch so a replayed sample is validated against the
                views it actually has.

        Returns:
            Validated indices as a tuple (hashable, so it can key the render memo).
        """
        q_avail = rgbd["rgb"].size(1)
        if view_indices is None:
            n = min(int(self.trainer.main_gen.num_cond_views), q_avail)
            return tuple(range(n))

        idx = tuple(int(i) for i in view_indices)
        bad = [i for i in idx if i < 0 or i >= q_avail]
        assert not bad, (
            f"view_indices {bad} are out of range: {q_avail} conditioning view(s) are available. Raise "
            f"num_cond_views / num_sphere_views in the data config."
        )
        return idx

    def decode(
        self,
        rollout_name: str,
        init_coord_src: str = "voxel_decoder",
    ) -> T.Dict[str, T.Any]:
        """Decode 3D gaussians from a rollout's latent, memoized for this phase.

        Camera-agnostic on purpose: the per-latent decode happens ONCE here and the
        result feeds any number of camera sets, so a multi-view render costs one
        decode.

        WHERE THE GRADIENT GOES. This is the subtle part of the whole render path, and
        the shape of it is fixed rather than configurable -- see below for why.

        The gaussian ATTRIBUTE decode (color / opacity / scale) always carries
        gradient, so a render always backprops into the generator through the latent
        feature. Gaussian POSITIONS are

            xyz = predicted_offset(latent)  +  region_coord

        (``point_decoder.py``, ``GaussianDecoderXv.forward``), so the offset half is
        always differentiable too. Where ``region_coord`` comes from is what differs:

          * ``region_coord_src="input"`` (the default tokenizer): the occupied voxel
            centers from ``inference_init_coords_for_decoder``, which derive from
            ``est_occ_grid >= occ_bool_threshold`` followed by ``torch.nonzero``. A
            bool threshold and an integer index -- so ``region_coord`` has NO gradient
            path to the latent, and cannot be given one by making the voxel decoder's
            forward differentiable. (``LightTokenizationTrainer`` still exposes an
            ``occ_grid_no_grad`` flag; this passes ``True`` always, because ``False``
            only retains a voxel-decoder graph that ``inference_estimate_gaussians``
            then discards. Identical gradients, extra memory.)
          * ``region_coord_src="latent_coord"``: ``region_coord`` IS the latent's own
            xyz, so with ``include_latent_coord=True`` it is fully differentiable --
            and the voxel-decoder call is unused.

        So the lever for a better geometry gradient is ``include_latent_coord`` (or a
        differentiable occupancy readout), not a flag here.

        Args:
            rollout_name: Key in ``spec.rollouts``.
            init_coord_src:
                Occupancy / xyz init source. ``"voxel_decoder"`` is a single forward
                and the only one cheap enough to run per training step;
                ``"sample_xyz"`` runs a multi-step ODE.

        Returns:
            dict with:
                gs_dicts: list of per-sample gaussian dicts, for ``render``.
                feature:  (b*g, nl, dl_feature) unnormalized latent feature.
                xyz:      (b*g, nl, 3) per-latent coord, or None.
        """
        key = (rollout_name, init_coord_src)
        if key in self._decodes:
            return self._decodes[key]

        rspec = self.rollout_spec(rollout_name)
        gen = self.gen(rspec.generator)
        x1 = self.rollout(rollout_name)["x1"]  # (b*g, nl, dl) normalized

        unnorm = gen.unnormalize_latents_v2(normalized_latents=x1)
        feature = unnorm["feature"]  # (b*g, nl, dl_feature)
        xyz = unnorm.get("xyz", None)  # (b*g, nl, 3) or None

        oc = gen.optim_config
        gs_dicts = gen.pretrained_tokenizer.inference_estimate_gaussians(
            fpoint_latent=feature.float(),  # (b*g, nl, dl_feature)
            init_coord_src=init_coord_src,
            init_coord=None,
            latent_coord=xyz,  # (b*g, nl, 3) or None
            given_occ_xyz_w=None,
            # Only consulted for init_coord_src="sample_xyz"; harmless otherwise.
            num_points_for_sample_xyz=oc.get("st_num_sample_points_for_occ", 100_000),
            method_for_sample_xyz=oc.get("st_sampling_method", "heun"),
            steps_for_sample_xyz=oc.get("st_sampling_steps", 100),
            # Always True: see the gradient discussion above -- False buys no
            # gradient and costs a retained graph.
            occ_grid_no_grad=True,
        )

        out = dict(gs_dicts=gs_dicts, feature=feature, xyz=xyz)
        self._decodes[key] = out
        self.stats.num_decodes += 1
        return out

    def gt_views(
        self,
        rollout_name: str,
        view_indices: T.Optional[T.Sequence[int]] = None,
        width_px: T.Optional[int] = None,
        height_px: T.Optional[int] = None,
    ) -> T.Dict[str, T.Any]:
        """The GROUND TRUTH views a sample would be compared against, WITHOUT rendering.

        Split out of ``render`` because a judge whose anchor is the input photograph needs the GT
        and nothing else: reaching it through ``render`` would splat the gaussians at that camera
        purely to throw them away -- a wasted splat AND a wasted backward, every step.

        This is the ONE definition of "the GT at these views at this resolution", so ``render``
        and a reference-only consumer cannot disagree about the resize, the intrinsic rescale that
        preserves the field of view instead of cropping, or the group expansion. ``render`` calls
        this and then only adds the splat.

        RETURNS STRAIGHT RGB, not premultiplied, and that is the deliberate choice: premultiplying
        is a ONE-WAY transform. Recovering straight rgb from a premultiplied buffer means dividing
        by alpha, which is unstable exactly at the object edge where alpha goes to zero -- the same
        reason the judges take premultiplied rgb PLUS alpha rather than straight. So this returns
        the lossless form and a consumer that wants the other one writes ``rgb * alpha``, which is
        one multiply and not an operation two callers can get subtly wrong. The resize and the
        intrinsic rescale ARE such operations, which is why they live here and premultiplication
        does not.

        WHY THIS RESOLVES THE ROLLOUT, given that ground truth needs no model output. The
        dependency is not on the latent, it is on WHICH BUNDLE this sample's ground truth lives
        in, and that is not answerable until the rollout is resolved:

          * a LIVE sample compares against the current batch's ``rgbd_dict_cond``;
          * a REPLAYED sample compares against the bundle stored beside its latent, from a PAST
            batch holding a DIFFERENT object.

        Reading ``bcache.batch`` directly would therefore score one object's render against
        another object's photograph as soon as replay begins -- silently, and only visible as bad
        samples. The buffer draw happens inside ``rollout_for`` / ``_serve_from_buffer``, so there
        is no way to know which case applies without going through ``rollout``.

        Note the COST, which is easy to miss because this method advertises itself as cheap: on a
        cold context this call can trigger the whole 15-30 step ODE. Every current caller renders
        the same rollout too, so in practice the rollout is already memoized and this is a dict
        lookup -- but that is an ordering property of the callers, not a guarantee of this method.
        A future GT-only consumer that must not pay for a rollout should take an explicit bundle
        rather than have this method guess one.

        NOT dtype-matched to any render: a standalone caller has no render to match. ``render``
        applies its own ``.to(est_rgb.dtype)`` on top. The memo key deliberately omits
        ``init_coord_src``, since the ground truth does not depend on the decode.

        Args:
            rollout_name: Key in ``spec.rollouts``.
            view_indices:
                Which delivered views to take, or None for the first ``num_cond_views``. NOTE
                that None resolves to the CONDITIONING views; a caller wanting the complement
                (the unseen views) must pass it explicitly.
            width_px / height_px: Size to resize to; None keeps the batch's own resolution.

        Returns:
            dict with:
                straight_rgb:
                    (b*g, q', h, w, 3) [0, 1] STRAIGHT (not premultiplied), in the batch's dtype.
                    Multiply by ``alpha`` for the premultiplied form every image loss and judge
                    wants; see above for why that is the caller's job.
                alpha:     (b*g, q', h, w, 1) [0, 1].
                H_c2w:     (b*g, q', 4, 4).
                intrinsic: (b*g, q', 3, 3), rescaled if the size was overridden.
                view_indices: the resolved indices, as a tuple.
                width_px / height_px: the resolved size.
        """
        # See WHY THIS RESOLVES THE ROLLOUT above: this picks the right bundle for a live vs a
        # replayed sample, and on a cold context it may pay for the ODE to do so.
        sample = self.rollout(rollout_name)
        rgbd = sample["rgbd"]  # every view the originating batch delivered
        idx = self._view_indices(view_indices, rgbd=rgbd)
        w_px = int(width_px) if width_px is not None else rgbd["rgb"].size(-2)
        h_px = int(height_px) if height_px is not None else rgbd["rgb"].size(-3)

        key = (rollout_name, idx, w_px, h_px)
        if key in self._gt_views:
            return self._gt_views[key]

        view_list = list(idx)
        H_c2w = rgbd["H_c2w"][:, view_list]  # (b, q', 4, 4)
        intrinsic = rgbd["intrinsic"][:, view_list]  # (b, q', 3, 3)
        gt_rgb_straight = rgbd["rgb"][:, view_list]  # (b, q', h, w, 3) straight
        gt_alpha = rgbd["alpha"][:, view_list]  # (b, q', h, w, 1)

        # A requested size other than the batch's needs BOTH the ground truth resized (so the
        # image losses compare like with like) and the intrinsics rescaled (so a render keeps the
        # same field of view rather than cropping). Doing only the first is a silent shape
        # mismatch; only the second, a silently wrong render.
        if (w_px, h_px) != (gt_rgb_straight.size(-2), gt_rgb_straight.size(-3)):
            resized = _resize_views(
                rgb=gt_rgb_straight,
                alpha=gt_alpha,
                H_c2w=H_c2w,
                intrinsic=intrinsic,
                new_width_px=w_px,
                new_height_px=h_px,
                # Read here rather than taken as an argument, so the memo key does not need it:
                # two losses asking for the GT at the same views and size must get the SAME
                # tensor, which a per-loss setting would silently break (whichever ran first
                # would win). One switch per run is the only form that keeps that invariant.
                antialias=bool(self.trainer.optim_config.get("gt_resize_antialias", False)),
            )
            gt_rgb_straight = resized["rgb"]  # (b, q', h_px, w_px, 3)
            gt_alpha = resized["alpha"]  # (b, q', h_px, w_px, 1)
            H_c2w = resized["H_c2w"]  # (b, q', 4, 4)
            intrinsic = resized["intrinsic"]  # (b, q', 3, 3) rescaled

        # A grouped rollout produced (b*g) samples by repeat_interleave-ing the
        # conditioning, so sample j's g copies are contiguous. Expand the cameras
        # and GT the same way to keep them aligned.
        g = self.rollout_spec(rollout_name).group_size
        if g > 1:
            H_c2w = H_c2w.repeat_interleave(g, dim=0)  # (b*g, q', 4, 4)
            intrinsic = intrinsic.repeat_interleave(g, dim=0)  # (b*g, q', 3, 3)
            gt_rgb_straight = gt_rgb_straight.repeat_interleave(g, dim=0)  # (b*g, q', h, w, 3)
            gt_alpha = gt_alpha.repeat_interleave(g, dim=0)  # (b*g, q', h, w, 1)

        out = dict(
            straight_rgb=gt_rgb_straight,  # (b*g, q', h, w, 3) NOT premultiplied
            alpha=gt_alpha,  # (b*g, q', h, w, 1)
            H_c2w=H_c2w,  # (b*g, q', 4, 4)
            intrinsic=intrinsic,  # (b*g, q', 3, 3)
            view_indices=idx,
            width_px=w_px,
            height_px=h_px,
        )
        self._gt_views[key] = out
        return out

    def _render_given_H_c2w_intrinsic(
        self,
        rollout_name: str,
        H_c2w: torch.Tensor,
        intrinsic: torch.Tensor,
        width_px: int,
        height_px: int,
        init_coord_src: str,
    ) -> T.Dict[str, torch.Tensor]:
        """Decode a rollout's latent and splat it at the given cameras. The render, and nothing else.

        The one place gaussians are rasterized, shared by ``render`` (delivered views) and
        ``render_cameras`` (synthesized poses) so those two differ only in how they arrive at a
        camera. It resolves no view indices, defaults no size, reads no ground truth and writes no
        memo: the caller hands it cameras that are already correct for ``width_px`` x ``height_px``.

        NO RESIZE, deliberately. Rescaling an intrinsic needs the resolution it was BUILT for, and
        an intrinsic does not carry that -- recovering it from ``2 * cx`` is wrong for any
        off-center principal point. "I have cameras at resolution X and want them at Y" is
        something each caller knows and this method cannot, so it stays with them (``gt_views``
        and ``_rescale_intrinsic``) and this one just renders.

        PRIVATE, and it has to stay that way. It counts ``num_renders`` but owns no memo, so that
        counter is a count of SPLATS only while every caller checks a memo first. ``num_renders``
        is what says whether two losses shared one render (see ``spec.py`` on
        ``{phase}/num_renders``), and a single unmemoized caller would make it lie.

        Args:
            rollout_name: Key in ``spec.rollouts``.
            H_c2w:
                (b*g, q', 4, 4), poses to render from, already expanded by ``group_size``.
            intrinsic:
                (b*g, q', 3, 3), ALREADY at ``width_px`` x ``height_px``. One built for a
                different resolution silently crops the field of view; nothing here can detect it.
            width_px / height_px: Render size, in pixels.
            init_coord_src: Forwarded to ``decode``.

        Returns:
            dict with:
                premultiplied_rgb: (b*g, q', height_px, width_px, 3) [0, 1], black background.
                alpha:             (b*g, q', height_px, width_px, 1) [0, 1].
        """
        gen = self.gen(self.rollout_spec(rollout_name).generator)
        # Camera-agnostic and memoized, so two camera sets over one rollout share this.
        decoded = self.decode(
            rollout_name=rollout_name,
            init_coord_src=init_coord_src,
        )
        rendered = gen.pretrained_tokenizer.render_gaussians(
            gs_dicts=decoded["gs_dicts"],
            H_c2w=H_c2w,  # (b*g, q', 4, 4)
            intrinsic=intrinsic,  # (b*g, q', 3, 3)
            width_px=width_px,
            height_px=height_px,
        )
        self.stats.num_renders += 1
        return dict(
            premultiplied_rgb=rendered["premultiplied_rgb"],  # (b*g, q', h, w, 3)
            alpha=rendered["alpha"],  # (b*g, q', h, w, 1)
        )

    def render(
        self,
        rollout_name: str,
        view_indices: T.Optional[T.Sequence[int]] = None,
        init_coord_src: str = "voxel_decoder",
        width_px: T.Optional[int] = None,
        height_px: T.Optional[int] = None,
    ) -> T.Dict[str, torch.Tensor]:
        """Render a rollout at DELIVERED views, with matched GT.

        Returns the ground truth alongside the render so every image-space loss gets
        consistent, dtype-matched targets instead of each re-deriving them (which is
        what the per-mode branches in ``LiToDiTTrainer`` each do separately). The GT half is
        ``gt_views``, which several losses may also reach directly -- so this is ``gt_views``
        + ``_render_given_H_c2w_intrinsic`` + the premultiply, and nothing else.

        For poses SYNTHESIZED from the delivered ones, use ``render_cameras``. That is a separate
        method rather than a ``cameras=`` argument here because the two share only the splat: it
        resolves no view indices, has no ground truth, and returns a different set of keys. Every
        caller already knows statically which one it wants -- ``resolve_training_spec`` makes a
        loss declare ``view_indices`` XOR ``cameras`` -- so a runtime dispatch would only be a
        second copy of a branch the caller has already taken.

        The memo key includes ``view_indices``, so two losses over different view sets do not
        collide and two over the same set share one render.

        Args:
            rollout_name: Key in ``spec.rollouts``.
            view_indices:
                Which conditioning views to render, or None for the first
                ``num_cond_views``. NOTE these are the views to SUPERVISE, which
                need not be the views the encoder conditions on
                (``generators.<name>.cond_view_indices``) -- supervising extra views
                changes the objective from "reproduce the input image" to
                "reconstruct the object", so it is a deliberate choice.
            init_coord_src: Forwarded to ``decode``.
            width_px / height_px: Render size; None uses the batch's cond resolution.

        Returns:
            dict with:
                premultiplied_rgb: (b*g, q', h, w, 3) [0, 1] render, black background.
                alpha:             (b*g, q', h, w, 1) [0, 1] render alpha.
                gt_rgb:            (b*g, q', h, w, 3) [0, 1] GT, premultiplied, dtype-matched.
                gt_alpha:          (b*g, q', h, w, 1) GT alpha, dtype-matched.
                view_indices:      the resolved indices, as a tuple.
                H_c2w:             (b*g, q', 4, 4), the poses rendered from.
                intrinsic:         (b*g, q', 3, 3), rescaled if the size was overridden.
        """
        # Resolved by `gt_views` rather than here, so the two cannot disagree about which views
        # or what size a request means, nor about the intrinsic rescale. Free to call before the
        # memo check below: `gt_views` is itself memoized, so a render-memo hit costs one extra
        # dict lookup.
        gt = self.gt_views(
            rollout_name=rollout_name,
            view_indices=view_indices,
            width_px=width_px,
            height_px=height_px,
        )
        idx, w_px, h_px = gt["view_indices"], gt["width_px"], gt["height_px"]

        key = (rollout_name, init_coord_src, idx, w_px, h_px)
        if key in self._renders:
            return self._renders[key]

        rendered = self._render_given_H_c2w_intrinsic(
            rollout_name=rollout_name,
            H_c2w=gt["H_c2w"],  # (b*g, q', 4, 4)
            intrinsic=gt["intrinsic"],  # (b*g, q', 3, 3) already rescaled by `gt_views`
            width_px=w_px,
            height_px=h_px,
            init_coord_src=init_coord_src,
        )
        est_rgb = rendered["premultiplied_rgb"]  # (b*g, q', h, w, 3)

        out = dict(
            premultiplied_rgb=est_rgb,  # (b*g, q', h, w, 3)
            alpha=rendered["alpha"],  # (b*g, q', h, w, 1)
            # Premultiply and dtype-match here, so no downstream image loss has to. `gt_views`
            # deliberately hands back the STRAIGHT rgb (premultiplying is one-way; see there), and
            # only a render knows what dtype it came out in.
            gt_rgb=(gt["straight_rgb"] * gt["alpha"]).to(est_rgb.dtype),  # (b*g, q', h, w, 3)
            gt_alpha=gt["alpha"].to(est_rgb.dtype),  # (b*g, q', h, w, 1)
            view_indices=idx,
            H_c2w=gt["H_c2w"],  # (b*g, q', 4, 4)
            intrinsic=gt["intrinsic"],  # (b*g, q', 3, 3)
        )
        self._renders[key] = out
        return out

    def render_cameras(
        self,
        rollout_name: str,
        camera_name: str,
        init_coord_src: str = "voxel_decoder",
        width_px: T.Optional[int] = None,
        height_px: T.Optional[int] = None,
    ) -> T.Dict[str, torch.Tensor]:
        """Render at poses SYNTHESIZED from the delivered cameras. The ``cameras`` counterpart of ``render``.

        **The output OMITS ``gt_rgb`` / ``gt_alpha`` / ``view_indices``**, because no ground truth
        exists at a pose nobody rendered and there are no delivered indices to report. Omitting
        rather than returning zeros or the nearest view is deliberate: a pixel loss handed a
        plausible-looking wrong target trains against it silently, while a missing key raises at
        the first step. ``img_recon`` cannot reach this method at all -- ``cameras`` is not in its
        ``param_keys``.

        NO GROUND TRUTH also means the render size has no batch resolution to default to -- the
        delivered images are what fixes that on the other path. So ``width_px`` / ``height_px``
        fall back to the batch's cond resolution purely to have a defined answer; a judge always
        passes its own ``target_size``.

        THE INTRINSIC IS THE REFERENCE CAMERA'S, RESCALED FOR THE REQUESTED SIZE. A rigid rotation
        preserves field of view, so the reference intrinsic already describes the pose -- but it
        was built for the delivered resolution, and an intrinsic is in PIXELS. ``_rescale_intrinsic``
        is the same plibs path ``_resize_views`` takes for the delivered views, so the two cannot
        disagree about the convention.

        Args:
            rollout_name: Key in ``spec.rollouts``.
            camera_name: Key in ``spec.cameras``.
            init_coord_src: Forwarded to ``decode``.
            width_px / height_px: Render size; None uses the batch's cond resolution.

        Returns:
            dict with:
                premultiplied_rgb: (b*g, num_views, h, w, 3) [0, 1] render, black background.
                alpha:             (b*g, num_views, h, w, 1) [0, 1] render alpha.
                cameras:           the camera-set name.
                H_c2w:             (b*g, num_views, 4, 4), the synthesized poses.
                intrinsic:         (b*g, num_views, 3, 3), rescaled for the render size.
                and deliberately NO ``gt_rgb`` / ``gt_alpha`` / ``view_indices``. See above.
        """
        cspec = self.trainer.spec.cameras.get(camera_name, None)
        assert cspec is not None, (
            f"unknown camera set {camera_name!r}; declared: {sorted(self.trainer.spec.cameras)}. "
            f"resolve_training_spec should have rejected this at startup."
        )

        # Keyed by NAME, not by value: the poses are drawn per call, so this is not a deterministic
        # function of its arguments and there is nothing value-like to key on. Two losses naming the
        # same set within one phase therefore share ONE splat and ONE draw -- which is also the only
        # way they can be scoring the same views at all. One dict with `render`'s, tagged so the two
        # key shapes cannot collide, which keeps `num_renders` a single number over both paths.
        key = (rollout_name, init_coord_src, ("cameras", camera_name), width_px, height_px)
        if key in self._renders:
            return self._renders[key]

        sample = self.rollout(rollout_name)
        rgbd = sample["rgbd"]  # every delivered view, (b, q_avail, ...)
        H_c2w_delivered = rgbd["H_c2w"]  # (b, q_avail, 4, 4)
        intrinsic_delivered = rgbd["intrinsic"]  # (b, q_avail, 3, 3)

        # A grouped rollout produced (b*g) samples by repeat_interleave-ing the conditioning, so
        # expand the delivered cameras the same way BEFORE synthesizing -- otherwise sample j's g
        # copies would all orbit copy 0's reference camera. Same expansion `gt_views` applies.
        g = self.rollout_spec(rollout_name).group_size
        if g > 1:
            H_c2w_delivered = H_c2w_delivered.repeat_interleave(g, dim=0)  # (b*g, q_avail, 4, 4)
            intrinsic_delivered = intrinsic_delivered.repeat_interleave(g, dim=0)  # (b*g, q_avail, 3, 3)

        # ---- which frame the mode composes in ------------------------------------------------
        # `compose_in_object_coord: false` passes None for both, which makes `convert_H_c2obj_to_H_c2w`
        # and its inverse the identity -- so the two arms share ONE code path in the builder rather
        # than branching, and `true` is never an untested alternative.
        compose = bool(cspec.params.get("compose_in_object_coord", False))
        H_obj2world = sample["H_obj2world"] if compose else None  # (b, 4, 4) or None
        scale_obj2world = sample["scale_obj2world"] if compose else None  # (b,) or None
        assert not (compose and H_obj2world is None), (
            f"cameras.{camera_name}: `compose_in_object_coord: true` needs `H_obj2world` / "
            f"`scale_obj2world` on the sample, and this rollout's batch carries neither. They are "
            f"emitted by the `img_cond_ldm` and `lito_img_cond_ldm` dataset modes (see "
            f"`lito.datasets.obj_wdset`); a mode that does not emit them can only use "
            f"`compose_in_object_coord: false`, which orbits about world +z. If this sample came from "
            f"a replay buffer, the buffer was written before the transform was plumbed -- restart the "
            f"run rather than mixing rows."
        )
        # Expanded like the cameras above and for the same reason: these are (b, ...) while the poses
        # are (b*g, q, ...). `convert_H_c2w_to_H_c2obj` unsqueezes a view axis, not a group one, so at
        # g > 1 an unexpanded transform raises on shape -- loud, but expand explicitly regardless.
        if compose and g > 1:
            H_obj2world = H_obj2world.repeat_interleave(g, dim=0)  # (b*g, 4, 4)
            scale_obj2world = scale_obj2world.repeat_interleave(g, dim=0)  # (b*g,)

        src_w = int(rgbd["rgb"].shape[-2])
        src_h = int(rgbd["rgb"].shape[-3])
        w_px = int(width_px) if width_px is not None else src_w
        h_px = int(height_px) if height_px is not None else src_h

        built = cameras_mod.get_camera_fn(cspec.mode)(
            H_c2w_delivered=H_c2w_delivered,  # (b*g, q_avail, 4, 4)
            intrinsic_delivered=intrinsic_delivered,  # (b*g, q_avail, 3, 3)
            params=cspec.params,
            H_obj2world=H_obj2world,  # (b*g, 4, 4) or None
            scale_obj2world=scale_obj2world,  # (b*g,) or None
            # The DELIVERED resolution, not the render size: a mode that has to BUILD an intrinsic
            # (rather than reuse the reference camera's) needs a pixel width for
            # `f = 0.5 * w / tan(fov / 2)`, and returning it at the delivered size keeps one rescale
            # site -- the `_rescale_intrinsic` call below -- for every mode. See `CameraFn`.
            width_px_delivered=src_w,
            height_px_delivered=src_h,
        )

        # Cast once and render from the SAME tensors this returns, so a caller inspecting the poses
        # sees what was actually splatted rather than the camera builder's own dtype.
        H_c2w = built["H_c2w"].to(H_c2w_delivered.dtype)  # (b*g, num_views, 4, 4)
        intrinsic = _rescale_intrinsic(
            intrinsic=built["intrinsic"].to(intrinsic_delivered.dtype),  # (b*g, num_views, 3, 3)
            src_width_px=src_w,
            src_height_px=src_h,
            new_width_px=w_px,
            new_height_px=h_px,
        )  # (b*g, num_views, 3, 3)

        rendered = self._render_given_H_c2w_intrinsic(
            rollout_name=rollout_name,
            H_c2w=H_c2w,  # (b*g, num_views, 4, 4)
            intrinsic=intrinsic,  # (b*g, num_views, 3, 3)
            width_px=w_px,
            height_px=h_px,
            init_coord_src=init_coord_src,
        )

        out = dict(
            premultiplied_rgb=rendered["premultiplied_rgb"],  # (b*g, num_views, h, w, 3)
            alpha=rendered["alpha"],  # (b*g, num_views, h, w, 1)
            # NO gt_rgb / gt_alpha / view_indices. See the docstring: a missing key raises, while a
            # plausible-looking wrong target would be trained against in silence.
            cameras=camera_name,
            H_c2w=H_c2w,  # (b*g, num_views, 4, 4)
            intrinsic=intrinsic,  # (b*g, num_views, 3, 3)
        )
        self._renders[key] = out
        return out
