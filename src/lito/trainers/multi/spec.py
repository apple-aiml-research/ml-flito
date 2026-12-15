#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Declarative training spec for ``LiToDiTMultiTrainer``: frozen dataclasses plus a
# pure ``resolve_training_spec`` that turns raw (OmegaConf) config into a validated
# ``TrainingSpec``.
#
# This module is deliberately free of ``torch`` and of any LiTo model import, for
# two reasons:
#   1. Config validation is where silent misconfiguration would otherwise live, so
#      it must be cheap to unit-test (see tests/lito/trainers/multi/test_spec.py).
#      No GPU, no checkpoint download, no DINO instantiation.
#   2. It keeps the import graph one-directional:
#          spec.py  <-  context.py  <-  families.py  <-  lito_dit_multi_trainer.py
#      Family *metadata* therefore lives here (LOSS_META) while family
#      *implementations* live in families.py; ``families.register`` asserts the two
#      agree, so the split cannot silently drift.
#
# See documentation/multi-trainer-design.md §3 (schema) and §4 (construction).

import dataclasses
import typing as T
import warnings

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SpecError(ValueError):
    """Raised for any invalid / inconsistent training spec.

    Always raised at startup (never mid-training), and the message always names
    the offending config key so the fix is unambiguous.
    """


def is_under(name: str, path: str) -> bool:
    """Whether a dotted ``name`` is ``path`` itself or nested under it.

    The one place dotted-path containment is defined, so ``ParamSelector`` and the
    ordering validator cannot disagree about it. Compares on ``.``-boundaries so
    ``"generators.student2"`` is NOT under ``"generators.student"``.

    Args:
        name: Candidate dotted path (a parameter or module path).
        path: Prefix path to test against.

    Returns:
        True if ``name == path`` or ``name`` starts with ``path + "."``.
    """
    return name == path or name.startswith(path + ".")


# ---------------------------------------------------------------------------
# Generator overrides: which config keys are safe to change on a loaded checkpoint
# ---------------------------------------------------------------------------

#: ``config_overrides`` keys that cannot change any parameter shape and cannot
#: change what a latent *means*. Anything outside this set requires
#: ``allow_unsafe_overrides: true``.
#:
#: The dangerous exclusions are worth spelling out, because they fail differently:
#:   - ``velocity_estimator_config``, ``num_latent``, ``include_latent_coord``,
#:     ``patch_encoder_name`` change tensor shapes, so ``load_state_dict`` raises a
#:     size-mismatch error even under ``strict=False``. Loud, therefore survivable.
#:   - ``latent_mean``, ``latent_std``, ``pretrained_model_checkpoint_url``,
#:     ``cond_width_px``, ``cond_height_px`` change the *semantics* of what the model
#:     reads while every shape still matches. These fail SILENTLY, which is why the
#:     allowlist exists at all.
#:
#:     The two ``cond_*_px`` keys used to be listed as shape-changing. They are not:
#:     DINOv2 interpolates its position embedding per forward, the learnable head is
#:     channel-wise, and the DiT reads the conditioning token count off the tensor
#:     (``cond_pos_mtx`` is sized over the TIME/cfg tokens, not the image ones). So
#:     nothing raises -- the model just reads a token count and receptive field it was
#:     never trained on. Prefer the first-class ``generators.<name>.cond_width_px``
#:     over an override: same effect, no blanket ``allow_unsafe_overrides``, and it
#:     shows up in the startup conditioning log.
SAFE_OVERRIDE_KEYS: T.FrozenSet[str] = frozenset(
    {
        "mode",
        "num_cond_views",
        "sample_posterior",
        "std_posterior",
        "eval_ema",
        "cfg_scale",
        "t_eps",
        "debug",
        "ema_decay",
        "ema_decay_target",
        "imf_helper_config",
        "imf_inst_v_mode",
        "imf_inst_v_target",
        "optim_config",
        # A generator whose `init_from` checkpoint came from an FD run carries `mode: "fd"` and
        # `loss_weight_fd_rgb > 0`, which makes `LiToDiTTrainer.__init__` construct a full
        # FD/MIND encoder set INSIDE that generator -- one per generator, several GB, and
        # unreachable from any multi-trainer loss (judges live on the trainer). Safe to override
        # because it changes no parameter shape and no latent meaning: it only decides whether
        # modules the multi trainer never calls get built.
        "build_fd_losses",
    }
)


# ---------------------------------------------------------------------------
# Family metadata
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RoleBinding:
    """What config binds to one ROLE of one loss.

    A role is the loss's formal parameter: ``compute_dmd_kl_loss(teacher_gen=...)`` is
    filled by the ``teacher`` role. This is the actual argument — which module, and how
    to read it.

    Everything else a loss needs is an ordinary keyword argument in ``params``. There is
    deliberately no loss-TYPE metadata per role beyond the role's NAME: earlier drafts
    accumulated ``kind`` / ``trainable`` / ``same_latent_space`` / ``fixed_reference`` /
    ``weights_param`` / ``reads_ema_target`` here, and every one of them was either
    derivable, checkable at the point of use, or speculative. What each cost is recorded
    in documentation/multi-trainer-design.md §10.

    Attributes:
        module:
            Name of a ``generators`` entry. Always explicit -- there is no fallback to
            ``main_generator``, which now means only "the generator this run exports".
        rollout:
            Name of a ``rollouts`` entry to sample this module with, or None to use the
            module directly. Being per-role rather than per-loss is what lets ONE loss
            roll out two modules at different step counts (a 4-step student against a
            30-step teacher, say), which was previously inexpressible.

            ``rollouts[rollout].generator`` must equal ``module``: the rollout already
            names what it rolls out, so a mismatch means one of the two is wrong.
        use_ema:
            Read the module's EMA copy instead of its live weights. A bool rather than a
            ``"live"``/``"ema"`` string so a bad value is a type error rather than
            silently meaning "live" -- reading the wrong copy for DMD's reference is a
            bug that has actually happened here.
        buffer:
            Name of a ``buffers`` entry to serve this role from instead of running its
            ``rollout``, or None. Requires ``rollout`` on the same role: the buffer can
            always come up short (it is empty until something has written to it), so the
            live path is the fallback, not an alternative.

            This is the same axis ``rollout`` is on -- "how do I obtain this role's
            value: the module directly, a rollout of it, or a stored past rollout" --
            which is why it lives here rather than on the rollout.
        prob_from_buffer:
            Probability in [0, 1] of serving from ``buffer`` on a given iteration.
            Nonzero requires ``buffer``. Cost knob: it trades rollout compute for sample
            staleness, and 0.9 means ~10x fewer rollouts in the reading phase.

            The draw falls back to the rollout whenever the buffer cannot serve the
            batch, so ``1.0`` is a legitimate setting ("reuse whenever possible") rather
            than a way to hang.
        first_iter_from_buffer:
            Iteration before which this role never replays, however full the pool is.
            Nonzero requires ``buffer``. Default 0, i.e. no gate.

            Gates on TRAINING PROGRESS, where ``BufferSpec.min_size`` gates on POPULATION;
            both must pass, and they answer different questions. ``min_size`` asks "is
            there enough variety to draw from", which a pool reaches within a few
            iterations once anything writes to it. This asks "is the run far enough along
            that replaying is acceptable at all" -- early samples come from a model that is
            still moving fast, so they go stale quickly, and a fake-score net warming up on
            a fixed generator may want only fresh samples until it has caught up.

            Independent of the WRITER's schedule, which is why population is not a proxy
            for it: a pool fed by an ``every_n_iters: 1`` rollout is full long before a
            generator phase with ``first_iter: 1000`` has stepped even once.

            WRITES ARE UNAFFECTED. This gates reads only -- a gated read falls back to the
            rollout, and that rollout still stores its result. So the pool fills throughout
            the window and the gate opens onto the most recent ``capacity`` samples rather
            than onto an empty pool that then has to warm up. Same for
            ``BufferSpec.min_size``, which is what lets that gate open at all.
        buffer_draw_synced:
            Draw the read/rollout decision once per iteration from the rank-shared
            generator, so every rank agrees. Default True, and the default matters:
            correctness does NOT require it (both paths give gradient to exactly the
            same parameters, since ``buffer`` is rejected on a grad-carrying rollout, so
            no collective can mismatch) -- but DDP's backward all-reduce is a barrier,
            so wall-clock is the max over ranks. With independent draws at
            ``prob_from_buffer: 0.9``, the chance that NO rank rolls out is
            ``0.9 ** world_size``: 43% at 8 ranks, 3% at 32. The FLOP saving is real
            either way, but the wall-clock saving decays to nothing with world size.
            Set False only where there is no barrier to speak of, i.e. one device.

            "ONCE PER ITERATION" IS ALSO ITS SCOPE, which matters beyond ranks. The draw
            is made in ``_draw_iteration_randoms`` before any phase runs, so every reach
            of ``_serve_from_buffer`` for this rollout during that iteration sees the same
            boolean -- across two phases naming the rollout, and across all of a phase's
            ``updates_per_iter`` repeats. It is reached more than once only in those two
            cases; a single-phase, single-update recipe reaches it once and cannot tell.

            That coupling costs less than it looks. Expected rollouts per iteration is
            ``(1 - prob_from_buffer) * updates_per_iter`` either way -- coupling raises
            only the VARIANCE, making an iteration all-replay or all-rollout rather than a
            mix, and every rank is coupled identically so the barrier is unaffected. Nor is
            there a correctness difference: each read draws a fresh row, so k coupled
            replays still hand the loss k different samples.

            Why not draw per call instead: ``generator_shared``'s STATE must stay identical
            across ranks, and ``_draw_iteration_randoms`` is its only consumption site
            under this trainer. Drawing from it inside ``_serve_from_buffer`` would put it
            behind control flow, and a desync there would corrupt the ``num_steps`` draws
            permanently -- surfacing as a hang many iterations later, nowhere near the
            cause. Per-call independence is available safely by deriving one rank-shared
            SEED per iteration and drawing from a dedicated generator, which is worth doing
            if a reading phase ever runs ``updates_per_iter > 1``.
    """

    module: str
    rollout: T.Optional[str] = None
    use_ema: bool = False
    buffer: T.Optional[str] = None
    prob_from_buffer: float = 0.0
    first_iter_from_buffer: int = 0
    buffer_draw_synced: bool = True


@dataclasses.dataclass(frozen=True)
class LossMeta:
    """Static declaration of what one loss type needs, used for validation only.

    Kept here (not in loss_types.py) so ``resolve_training_spec`` stays torch-free.
    ``loss_types.register`` cross-checks that every implementation has an entry and
    vice versa.

    Attributes:
        roles:
            The names of this loss's MODULE arguments -- its signature, as far as the
            validators are concerned. Every one must be bound in config; a ``losses[]``
            role key outside this set is a startup error.
        needs_rollout:
            At least one role must be bound WITH a rollout, because the loss operates on
            a generated sample. A coarse check that catches the common mistake (no
            rollout anywhere); which specific role needs one is asserted by the adapter,
            where the precise message belongs.
        needs_judge:
            The loss scores its sample with a frozen model, so it must name one in
            ``judge:``. Required iff set, and REJECTED otherwise -- a ``judge`` on a loss
            that has no use for one is a copy-paste error that would silently keep a
            multi-GB model resident and in every ``_frozen_module_paths`` check.
        exclusive_judge:
            This loss MUTATES its judge, so no other loss may name the same one. True for
            ``fd``: ``FDLoss.forward`` advances running feature statistics as a side effect,
            so two losses sharing one judge would update its queues twice per iteration and
            the second would measure against a reference the first already moved -- silently,
            with a plausible curve. Sharing is the normal case for a stateless judge (two
            ``clip_similarity`` losses with different reductions share one CLIP), which is why
            this is opt-in per loss type rather than a blanket rule.
        needs_grad_in_valid:
            True if the loss cannot even compute its VALUE under ``torch.no_grad``
            (e.g. an autograd gradient penalty). Such losses get wrapped in
            ``torch.enable_grad()`` during validation.
        param_keys:
            Every other ``losses[]`` key this loss accepts, with defaults. Validated so
            a typo is a startup error rather than a silently ignored setting. NOTE this
            must include the arguments the loss's ``forward`` takes as well as the ones the
            adapter consumes: ``_parse_losses`` rejects any key outside
            ``_LOSS_RESERVED_KEYS | {"roles"} | param_keys``.
    """

    roles: T.FrozenSet[str] = frozenset()
    needs_rollout: bool = False
    needs_judge: bool = False
    exclusive_judge: bool = False
    needs_grad_in_valid: bool = False
    param_keys: T.Mapping[str, T.Any] = dataclasses.field(default_factory=dict)


#: Every known loss type. Adding one means adding one entry here and one
#: implementation in loss_types.py — and touching nothing else. That is the property
#: the old ``mode`` string could not provide.
LOSS_META: T.Dict[str, LossMeta] = {
    # ---- latent-space losses: no rollout, no render -----------------------
    "fm": LossMeta(
        roles=frozenset({"generator"}),
        param_keys=dict(ffn_use_grad_checkpointing=False),
    ),
    "af": LossMeta(roles=frozenset({"generator"})),
    # `imf` / `imf_v2` / `tvm` read the generator's SECOND EMA slot
    # (``velocity_estimator_ema_target``) inside their own loss math -- see
    # ``LiToDiTTrainer._imf_compute_inst_velocity_targets`` and
    # ``tvm_compute_inst_velocity(model_type="ema_target")``. That is a precondition on
    # the generator (``ema.decay_target`` must be set), asserted where the slot is read
    # rather than declared here -- see docs §10.
    "imf": LossMeta(roles=frozenset({"generator"})),
    "imf_v2": LossMeta(roles=frozenset({"generator"})),
    "tvm": LossMeta(roles=frozenset({"generator"})),
    # ---- render-based losses: need a rollout, a decode and a render ---------
    # `img_recon` is the image-space reconstruction term. It subsumes what the old
    # `fd` and `e2e` MODES had in common -- both were "differentiable rollout ->
    # render -> image loss" and both already funnelled into
    # `_render_and_compute_image_loss`. The 1-step-vs-k-step difference between them
    # lives entirely in the rollout spec, so there is no `fd` / `e2e` loss type.
    #
    # It was called `cond_view` (inherited from LiToDiTTrainer's own
    # `loss_weight_fd_cond_view_*`, which keep that name). Renamed because `view_indices`
    # supervises whatever you point it at, conditioning or not -- and because the old name
    # collided with `GeneratorSpec.cond_view_indices`, which genuinely does mean "the views
    # the patch ENCODER consumes" and is unchanged.
    "img_recon": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        param_keys=dict(
            view_indices=None,  # None -> the first num_cond_views
            init_coord_src="voxel_decoder",
            width_px=None,
            height_px=None,
            loss_weight_rgb=1.0,
            loss_weight_rgb_l1=1.0,
            loss_weight_rgb_ssim=0.0,
            loss_weight_rgb_lpips=0.2,
            loss_weight_alpha=1.0,
            loss_weight_alpha_l1=1.0,
            loss_weight_alpha_ssim=0.0,
            loss_weight_alpha_lpips=0.2,
        ),
    ),
    # ---- judge losses: a frozen model scores the render ----------------------
    # `clip_similarity` is the semantic complement to `img_recon`. That term pins PIXELS at
    # the views it supervises, which a billboard can satisfy and which has no ground truth to
    # offer at the views the generator never saw; this one asks "does this novel view still
    # depict the object in the reference image" in a contrastive embedding, which is
    # viewpoint-invariant and does not punish plausible variation on the unseen side.
    #
    # Its two view defaults are the INVERSE of `img_recon`'s, deliberately, and together they
    # partition the delivered views: the reference is the generator's own conditioning views
    # and the scored set is everything else. Both resolved indices are logged, because that
    # inversion is exactly the kind of thing a reader assumes wrongly.
    "clip_similarity": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        needs_judge=True,
        param_keys=dict(
            # "gt" anchors on the input PHOTOGRAPH: free (no splat) and grounded in the real
            # object. "render" anchors on our own render at the conditioning pose, which puts
            # both sides in the splat domain and cancels a measured cross-domain style penalty
            # as large as the whole object-identity signal -- but it MUST detach the anchor, or
            # the loss can be reduced by moving the reference toward the scored views instead.
            reference="gt",
            # None -> the SAMPLE's own conditioning views (from its `cond` record, so a
            # replayed sample uses the views IT was generated from, not this batch's).
            reference_view_indices=None,
            # None -> the complement: every delivered view the generator did NOT condition on.
            view_indices=None,
            init_coord_src="voxel_decoder",
            # The SCORED render's size. None -> the judge's own `target_size`. No render is
            # shareable with `img_recon` here (it owns view [0] and this owns the complement),
            # so the second splat is irreducible either way and its cost is ~quadratic in
            # resolution -- which inverts the usual "render high, let the judge downsample"
            # advice. The GT reference is NOT resized at all; see the adapter.
            width_px=None,
            height_px=None,
            # --- forwarded to the judge's `forward`; see CLIPSimilarityLoss -------------
            # "mean" | "worst_view" | "best_view". NAMED BY MEANING, not by arithmetic: this judge
            # reduces a per-view SCORE while `paired_hps` reduces a per-view LOSS, so `min` would
            # select the worst view in one and the BEST view in the other under this same key.
            # Measured: over random views `worst_view` mostly selects view NOISE rather than a hard
            # viewpoint, and it needs a lower `margin` than "mean" does.
            view_reduction="mean",
            # None -> the loss is -similarity. A float -> relu(margin - similarity), which
            # stops pushing once the scored views are as consistent as real renders are.
            # Measured values are an UPPER BOUND (Blender-vs-Blender); re-read at step 0.
            margin=None,
            use_grad_checkpointing=False,
        ),
    ),
    # `clip_similarity_same_view` is the SAME judge asking the opposite question: it scores each
    # rendered view against the ground truth AT THAT SAME POSE (`CLIPSimilarityLoss` with
    # `pairing="same_view"`), i.e. the published CLIP-I metric. So it is a SEMANTIC reconstruction
    # term, and it is `img_recon`'s perceptual counterpart rather than `clip_similarity`'s.
    #
    # WHY A SEPARATE LOSS TYPE rather than a `pairing:` key on `clip_similarity`. Adding one there
    # would invert the meaning of four other keys conditionally: `view_indices: null` (the complement
    # of the conditioning views -- views with NO ground truth, which this mode cannot use),
    # `reference_view_indices: null` (the conditioning views, disjoint from the scored set BY
    # CONSTRUCTION, so the default config would assert), `reference: "render"` (degenerate here --
    # render vs itself scores 1.0 with zero gradient) and `width_px: null` (the judge's `target_size`
    # there, the BATCH's resolution here). Four keys whose meaning flips on a fifth is what the
    # `hpsv3` -> `paired_hps` and `pickscore` -> `paired_pickscore` splits already declined to build.
    # ONE judge instance still serves both, with no `_SHAREABLE_JUDGE_MODULES` entry: it is one class.
    #
    # HONEST OVERLAP WITH `img_recon`, which should be read before adding this to a recipe that
    # already has one. At views with ground truth, `img_recon` supervises densely with l1 / SSIM /
    # LPIPS, and LPIPS is a far sharper perceptual signal than a cosine whose whole usable range is
    # ~0.14 wide. What this adds is tolerance: it accepts plausible texture deviation while still
    # demanding a semantic match, which makes it an ablation partner for the LPIPS term rather than
    # an addition to it. It adds NOTHING on the unseen-view axis -- that is `clip_similarity`'s job,
    # and the two are complements, not alternatives.
    #
    # NOT a `paired_*` name, deliberately: that prefix means a Bradley-Terry / softmax COMPARISON of
    # two scores (`paired_hps`, `paired_pickscore`), and this is a single similarity between two
    # images. The name says which pairing of `CLIPSimilarityLoss` it selects, which is what it is.
    "clip_similarity_same_view": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        needs_judge=True,
        param_keys=dict(
            # REQUIRED, and there is deliberately NO `cameras` key to pair it with (absence as
            # enforcement, same as `fd` / `paired_hps` / `paired_pickscore`): `render_cameras` carries
            # no ground truth, so a synthesized pose has no same-pose reference and the objective
            # collapses. There is also no complement default -- unlike `clip_similarity` this loss has
            # ONE view set, not two to partition the delivered views between.
            view_indices=None,
            init_coord_src="voxel_decoder",
            # None -> the BATCH's delivered resolution. THE INVERSE OF `clip_similarity`, for the same
            # reason `paired_hps` and `paired_pickscore` invert `hpsv3` / `pickscore`: both sides must
            # reach the encoder through the SAME resize. At the judge's `target_size` the GT would be
            # bilinear-downsampled by `_resize_views` with NO antialias (`gt_resize_antialias` defaults
            # false) while our render rasterizes natively, so the REFERENCE is the aliased image and
            # the comparison is biased. At native resolution `gt_views` skips the resize entirely and
            # both sides reach `target_size` through the encoder's own bicubic+antialias.
            #
            # It also makes the render SHAREABLE: `ctx.render`'s memo key is
            # `(rollout, init_coord_src, view_indices, w, h)`, so an `img_recon` / `paired_hps` / `fd`
            # over the same views at the same default size costs ONE splat between them all. Watch
            # `{phase}/num_renders` -- adding this loss to such a recipe should not move it.
            width_px=None,
            height_px=None,
            # --- forwarded to the judge's `forward`; see CLIPSimilarityLoss -------------
            # "mean" | "worst_view" | "best_view", over the per-view SCORE -- the same arithmetic as
            # `clip_similarity` (it is the same class), NOT the mirrored one the `paired_*` losses use.
            # NO "min" alias even so: that alias exists to keep pre-rename configs working, and this
            # loss is new, so there is none to keep working. `_validate_references` rejects it by name.
            view_reduction="mean",
            # None -> the loss is -similarity. A float -> relu(margin - similarity). NOT transferable
            # from `clip_similarity`: the reachable level here is set by the splat-vs-Blender domain
            # gap at a MATCHED pose, which is a different number from the cross-view consistency of
            # real renders. Read `{phase}/{name}/similarity` at step 0, and read
            # `similarity_cross_view` beside it -- if the gap is ~0 this loss is measuring object
            # identity, not pose agreement, and `clip_similarity` already covers that.
            margin=None,
            use_grad_checkpointing=False,
        ),
    ),
    # `hpsv3` is the SHARPNESS term, and that is the whole reason it coexists with
    # `clip_similarity` rather than replacing it. A cosine similarity says "still the same
    # object" and is nearly blind to quality -- a blurred render of the right object keeps most
    # of its similarity. HPSv3 is a Qwen2-VL-7B with a Bradley-Terry preference head whose
    # rubric scores clarity, detail richness and reasonableness, i.e. exactly the mushy-back
    # failure mode of single-image -> 3D. It is reference-free: it scores (image, prompt), with
    # no anchor view, which is the structural difference from `clip_similarity` and the reason
    # the two forward signatures are deliberately not unified (documentation/reward-loss-design.md §5).
    #
    # COST: ~16.59 GB of resident bf16 weights per rank, so one instance per RECIPE -- which is
    # what the `judges:` block is for. It also renders its own view set at its own 448, so it
    # pays a splat that neither `img_recon` nor `clip_similarity` can share; watch
    # `{phase}/num_renders`.
    "hpsv3": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        needs_judge=True,
        param_keys=dict(
            # REQUIRED unless `cameras` is set instead -- exactly one of the two, and
            # `_validate_references` enforces that. Unlike `clip_similarity` there is NO complement
            # default: that default exists there because its two view sets must partition the
            # delivered views, and this loss is reference-free so it has no second set.
            view_indices=None,
            # A named entry in the top-level `cameras` block -> SYNTHESIZED poses, a different novel
            # viewpoint every iteration, rather than the fixed set the dataloader delivers. This is
            # what the loss actually wants: a judge scored on four fixed views can be satisfied by
            # getting four viewpoints right, which is the discrete form of the billboard failure.
            # No ground truth exists at such a pose, so `ctx.render` omits `gt_rgb`/`gt_alpha` there.
            cameras=None,
            init_coord_src="voxel_decoder",
            # None -> the judge's own `target_size` (448 for HPSv3, fixed by its 256-token image
            # grid). Raising it only makes sense together with `antialias: true`: the vendored
            # differentiable preprocessor downsamples bilinear with NO antialias by default, so a
            # bigger render would just alias at a ~quadratic splat cost.
            width_px=None,
            height_px=None,
            # "fixed" -> `fixed_prompt` for every sample, which exercises HPSv3's Visual Quality
            # axis with a vacuous Text Alignment axis. That is not a consolation prize: clarity on
            # unseen views is what `clip_similarity` is blind to.
            #
            # "sample" -> the sample's own caption, which additionally exercises Text Alignment.
            # Requires the dataset to deliver captions (a `text` field per sample; the released
            # obj_wdset delivers none); an uncaptioned dataset is not rejected here or at
            # `on_train_start` -- it fails at the first step of whichever phase owns the loss, in
            # `_hpsv3_from_context`.
            prompt_source="fixed",
            fixed_prompt="a 3D render of an object",
            # --- forwarded to the judge's `forward`; see HPSv3Loss ----------------------
            # "mean" | "worst_view" | "best_view", over the per-view SCORE. `worst_view` scores the
            # worst view per sample and needs a LOWER margin than `mean` does, so the two cannot be
            # changed independently. See `clip_similarity` above for why these are named by meaning.
            view_reduction="mean",
            # None -> the loss is -miu. A float -> relu(margin - miu). `miu` is an UNBOUNDED
            # Bradley-Terry logit whose scale is not knowable before the first run, so this cannot
            # be set in advance -- read `{phase}/{name}/hps_score` at step 0. It matters MORE here
            # than for a cosine: over-optimizing a preference model is the canonical ReFL failure
            # (saturated, oversharpened output).
            margin=None,
            # bicubic+antialias matches HPSv3's own non-differentiable PIL eval path, and both are
            # no-ops when the render already arrives at `target_size`.
            resample_mode="bicubic",
            antialias=True,
            # Memory knobs. Both default False here because a LossMeta default is the framework's
            # "do nothing extra", but MEASURED (80 GB H100, b=1 q=3 448^2): per-layer checkpointing
            # takes the judge's activations from 15.11 GB to 1.53 GB and is gradient-transparent, so
            # every real config should set `use_per_layer_grad_checkpoint: true`. The shipped
            # `finetune_fm_fractal_data_hps.yaml` does, with the numbers. `use_forward_grad_checkpoint`
            # only saves across CALLS (N*A -> N*I + A), so it does nothing at one call per step.
            use_per_layer_grad_checkpoint=False,
            use_forward_grad_checkpoint=False,
        ),
    ),
    # `paired_hps` is `hpsv3` with the score turned into a Bradley-Terry COMPARISON against the
    # ground-truth render at the same camera: `softplus(miu_ref.detach() - miu_render)`. Same model,
    # same axis, one hyperparameter fewer -- HPSv3's head was fitted on human preference PAIRS, so a
    # DIFFERENCE of two miu's is the quantity it is calibrated for, while a single miu is not.
    #
    # WHAT THAT BUYS over `hpsv3`, and why both exist rather than one replacing the other: `margin`
    # stops being unmeasurable (the reference score IS the margin, per sample and per pose), the
    # gradient saturates on its own once the render reaches the data, and the per-prompt offset
    # cancels exactly. What it CANNOT do is score a synthesized pose -- there is no ground truth
    # there -- which is why `cameras` is absent below and `hpsv3` remains the loss for that.
    #
    # SHARES THE 7B BACKBONE with an `hpsv3` judge in the same recipe, via
    # `LiToDiTMultiTrainer._SHAREABLE_JUDGE_MODULES`, so running both for an A/B costs ~16.6 GB
    # rather than 33.
    "paired_hps": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        needs_judge=True,
        param_keys=dict(
            # REQUIRED, and there is deliberately NO `cameras` key to pair it with (its absence is
            # the enforcement, same as `fd`): `render_cameras` carries no ground truth, so a
            # synthesized pose has no reference to compare against and the whole objective collapses.
            view_indices=None,
            init_coord_src="voxel_decoder",
            # None -> the BATCH's delivered resolution. THE INVERSE OF `hpsv3`, and not a style
            # choice: at the judge's 448 the GT would be bilinear-downsampled from the batch's 518
            # with NO antialias (`gt_resize_antialias` defaults false) while our render rasterizes
            # natively at 448 -- so the REFERENCE is the aliased image, `miu_ref` is biased DOWN by
            # artifacts on exactly the axis HPSv3 scores, and the loss is systematically too easy
            # with a perfectly plausible curve. At native resolution `gt_views` skips the resize
            # entirely and both sides reach 448 through the judge's own bicubic+antialias. Same
            # default as `fd`, for the same reason: this loss's two sides must agree.
            width_px=None,
            height_px=None,
            # "fixed" is the MATCHED choice here, not a placeholder: HPSv3 was trained on pairs
            # sharing one prompt, so both sides must use the same caption for the difference to be a
            # calibrated preference at all. The judge asserts the two prompt lists are equal.
            prompt_source="fixed",
            fixed_prompt="a 3D render of an object",
            # --- forwarded to the judge's `forward`; see PairedHPSv3Loss ------------------
            # "mean" | "worst_view" | "best_view", over the per-view LOSS -- so the arithmetic is the
            # MIRROR of `hpsv3`'s, which is exactly why these are named by meaning. NO "min"/"max"
            # alias: here they would select the opposite view, and being new there is no existing
            # config to stay compatible with. `_validate_references` rejects them by name.
            view_reduction="mean",
            # A required SURPLUS over the reference, in miu logits -- NOT an absolute level, so
            # unlike `hpsv3`'s margin this needs no step-0 measurement. 0.0 = "as good as the ground
            # truth". Go NEGATIVE if the splat-vs-Blender domain gap makes parity unreachable (read
            # `paired_hps_gap` at step 0); POSITIVE asks the render to beat the GT, i.e. to hack.
            margin=0.0,
            # softplus temperature. 1.0 IS the Bradley-Terry likelihood, i.e. the scale HPSv3 was
            # trained on, so anything else deliberately un-calibrates it. -> inf recovers `hpsv3`'s
            # relu hinge, -> 0 the linear -miu.
            beta=1.0,
            # LOAD-BEARING here, unlike on `hpsv3` where both are documented no-ops: with the render
            # arriving at native resolution, this resize is what both sides go through, and it is
            # what makes them comparable.
            resample_mode="bicubic",
            antialias=True,
            # Same measured numbers as `hpsv3` (15.11 GB -> 1.53 GB); every real config should set
            # the first true. The REFERENCE side holds no activations either way -- it is one
            # no_grad forward -- so these apply to the scored side only.
            use_per_layer_grad_checkpoint=False,
            use_forward_grad_checkpoint=False,
        ),
    ),
    # `pickscore` is `hpsv3`'s question -- "would a human prefer this render?" -- asked by a model
    # a ninth the size: a CLIP-ViT-H-14 fine-tuned on the Pick-a-Pic preference dataset, i.e. two
    # towers and a cosine, 1.84 GiB of bf16 weights against HPSv3's ~16.6 GB and no 900-token
    # sequence per image. Structurally it is `hpsv3` (reference-free, image vs PROMPT), so its
    # param_keys are that entry's minus the two HPSv3-specific resize knobs and with one
    # checkpointing knob instead of two -- which makes the two a near one-line config swap.
    #
    # WHY BOTH EXIST rather than one replacing the other. They disagree about what "preferred"
    # means -- PickScore learned Pick-a-Pic's user choices, HPSv3 a rubric of Visual Quality and
    # Text Alignment -- so a result that survives both is worth more than either alone, and this one
    # is cheap enough to run as the A/B partner. It is also the judge to reach for when the 7B does
    # not fit alongside a DMD recipe's three DiT trunks.
    #
    # UNCALIBRATED ABSOLUTE SCALE, which is the trap: PickScore was trained purely PAIRWISE, so only
    # comparisons between images sharing a prompt are meaningful. Under `prompt_source: "fixed"` the
    # level is a constant offset -- read `{phase}/{name}/pickscore_cosine` as a DELTA over training,
    # and set `margin` from it at step 0 rather than in advance.
    "pickscore": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        needs_judge=True,
        param_keys=dict(
            # REQUIRED unless `cameras` is set instead -- exactly one of the two, and
            # `_validate_references` enforces that. Same as `hpsv3`: this loss is reference-free, so
            # unlike `clip_similarity` it has no second view set to take a complement of.
            view_indices=None,
            # A named entry in the top-level `cameras` block -> SYNTHESIZED poses, a different novel
            # viewpoint every iteration. Legal here for the same reason it is on `hpsv3` and not on
            # `paired_hps`: a prompt needs no ground truth, so `render_cameras` omitting
            # `gt_rgb`/`gt_alpha` costs this loss nothing.
            cameras=None,
            init_coord_src="voxel_decoder",
            # None -> the judge's own `target_size` (224 for CLIP-H-14). Rendering higher and letting
            # the judge downsample is defensible -- its resize is bicubic WITH antialias, unlike
            # HPSv3's vendored default -- but it pays a ~quadratic splat for detail the tower then
            # throws away, and no render is shareable with `img_recon` or `clip_similarity` anyway
            # unless the view sets and sizes coincide exactly.
            width_px=None,
            height_px=None,
            # "fixed" -> `fixed_prompt` for every sample. NOT a degenerate mode: with one prompt
            # shared by the whole run the text term is a constant offset and what is left is the
            # aesthetic/quality axis, which is exactly what `clip_similarity` is blind to.
            #
            # "sample" -> the sample's own caption, which additionally exercises text alignment.
            # Requires the dataset to deliver captions (`captions` set on the dataset config); an
            # uncaptioned dataset fails at the first step of whichever phase owns the loss.
            prompt_source="fixed",
            fixed_prompt="a 3D render of an object",
            # --- forwarded to the judge's `forward`; see PickScoreLoss --------------------
            # "mean" | "worst_view" | "best_view", over the per-view SCORE -- the same arithmetic as
            # `clip_similarity` / `hpsv3` and the MIRROR of `paired_hps`, which is why these are
            # named by meaning. "min" is accepted as the legacy spelling of "worst_view".
            view_reduction="mean",
            # None -> the loss is -score. A float -> relu(margin - score). The score is a
            # `logit_scale`-scaled cosine by default (~17, band ~16.1-17.9 measured) -- the unit
            # PickScore was trained in, and the same unit `paired_pickscore` and the eval metrics
            # report, so one number means one thing everywhere. Divide by ~98.86 for the raw cosine,
            # and rescale by that factor if the judge is built with `use_logit_scale: false`.
            # Uncalibrated either way (trained purely pairwise) -- see the header above.
            margin=None,
            # Recompute the image tower in the backward instead of holding its activations.
            # Gradient-transparent (the tower is frozen and eval-pinned). False by default, as every
            # LossMeta memory knob is; the tower is 986M parameters, so this is a real saving if the
            # judge is what pushed the step over peak memory, but it is not the near-mandatory knob
            # `hpsv3`'s is.
            use_grad_checkpointing=False,
        ),
    ),
    # `paired_pickscore` is `pickscore` turned into PickScore's OWN TRAINING OBJECTIVE: the two scores
    # (our render, the ground-truth render at the same camera) go through a two-way softmax and the
    # loss is the KL divergence from a target preference to it. Same model, same axis, and one
    # hyperparameter fewer -- PickScore was fitted on Pick-a-Pic PAIRS, so a comparison under one
    # prompt is the quantity it is calibrated for while a single absolute score is not.
    #
    # WHAT THAT BUYS over `pickscore`, and why both exist. `margin` stops being unmeasurable (the
    # reference score IS the margin, per sample and per pose, re-measured every step), the KL floors at
    # exactly 0 at the target rather than at an offset, and -- the part that has no analogue in
    # `paired_hps` -- the gradient is `sigmoid(d) - target_preference`, which at the default tie
    # target is TWO-SIDED: the loss pulls an overshooting render BACK toward the ground truth instead
    # of pushing past it forever. That is a structural guard against the canonical ReFL failure, where
    # `paired_hps`'s softplus merely saturates.
    #
    # WHAT IT CANNOT DO is score a synthesized pose -- `render_cameras` carries no ground truth, so
    # there is no reference -- which is why `cameras` is absent below (absence as enforcement, same as
    # `fd` and `paired_hps`) and `pickscore` remains the loss for that.
    #
    # SHARES THE TOWER with a `pickscore` judge in the same recipe, via
    # `LiToDiTMultiTrainer._SHAREABLE_JUDGE_MODULES` matching `PickScoreLoss` by isinstance, so
    # running both for an A/B costs 1.84 GiB rather than 3.7.
    "paired_pickscore": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        needs_judge=True,
        param_keys=dict(
            # REQUIRED, and there is deliberately NO `cameras` key to pair it with: a synthesized pose
            # has no ground truth to compare against and the whole objective collapses.
            view_indices=None,
            init_coord_src="voxel_decoder",
            # None -> the BATCH's delivered resolution. THE INVERSE OF `pickscore`, and not a style
            # choice -- the same argument `paired_hps` makes: at the judge's 224 the GT would be
            # bilinear-downsampled from the batch's resolution with NO antialias
            # (`gt_resize_antialias` defaults false) while our render rasterizes natively, so the
            # REFERENCE is the aliased image, its score is biased DOWN on exactly the axis a
            # preference model reads, and the loss is systematically too easy with a plausible curve.
            # At native resolution `gt_views` skips the resize entirely and both sides reach 224
            # through the judge's own bicubic+antialias.
            width_px=None,
            height_px=None,
            # "fixed" is the MATCHED choice here, not a placeholder: the softmax compares two images
            # under ONE prompt, so both sides must use the same caption for the comparison to be the
            # one PickScore was trained on. The judge asserts the two prompt lists are equal.
            prompt_source="fixed",
            fixed_prompt="a 3D render of an object",
            # --- forwarded to the judge's `forward`; see PairedPickScoreLoss ---------------
            # "mean" | "worst_view" | "best_view", over the per-view LOSS -- so the arithmetic is the
            # MIRROR of `pickscore`'s, which is exactly why these are named by meaning. NO "min"/"max"
            # alias: here they would select the opposite view, and being new there is no existing
            # config to stay compatible with. `_validate_references` rejects them by name.
            view_reduction="mean",
            # P(a human prefers OUR render), i.e. the `p_gt` of PickScore's training loss. 0.5 = "be
            # INDISTINGUISHABLE from the ground-truth render", which is the honest ask for a
            # reconstruction task and the value that makes the gradient two-sided. > 0.5 asks the
            # render to beat path-traced GT, i.e. to hack (1.0 exactly is rejected -- its KL is
            # unbounded -- and reproduces `paired_hps`'s one-sided softplus in the limit). < 0.5 is
            # the release valve if the splat-vs-Blender domain gap makes parity unreachable; read
            # `paired_pickscore_gap` at step 0 before reaching for it.
            #
            # A PROBABILITY, not a margin in score units, because `target_preference = sigmoid(margin)`
            # says the same thing in the units the loss's own headline metric is reported in.
            target_preference=0.5,
            # Recompute the image tower in the backward. SCORED SIDE ONLY -- the reference is one
            # no_grad forward and holds no activations either way. Measured on the parent: saves
            # nothing at b=2 q=3 224px (peak is weight-dominated), so leave it off until the shape
            # changes.
            use_grad_checkpointing=False,
        ),
    ),
    # `fd` is the DISTRIBUTIONAL term: it matches the distribution of rendered generated 3D to
    # the distribution of rendered ground-truth 3D, in a frozen encoder's feature space. That is
    # a different question from either of the judges above, which is why all three coexist --
    # `clip_similarity` compares an INPUT view to a NOVEL view of the same object (identity,
    # pairwise), `hpsv3` scores human preference on one image (quality, reference-free), and this
    # one compares two SETS and cares about neither individually.
    #
    # NOT the old `mode="fd"`, despite the name. That was "1-step rollout -> render -> pixel
    # loss", which `img_recon` subsumes (see its comment above). This is the Frechet distance
    # between feature distributions -- `models/fd_loss.py::FDLoss` -- which `img_recon` does not
    # subsume at all: a pixel loss has a per-sample target and this has none.
    #
    # STATEFUL, which is the one thing that makes it unlike every other loss here.
    # `FDLoss.forward` advances 2*K running `FeatureQueue`s as a side effect, so: the judge may
    # not be shared (`exclusive_judge`), the adapter passes `update_queues=ctx.optimize` so
    # validation does not move the training reference, and the queues are kept in the checkpoint
    # while the encoder is stripped (`FDLoss.persistent_state_prefixes`).
    "fd": LossMeta(
        roles=frozenset({"generator"}),
        needs_rollout=True,
        needs_judge=True,
        exclusive_judge=True,
        param_keys=dict(
            # "rgb" | "alpha". SEPARATE JUDGES PER CHANNEL, not a switch inside one: the queues
            # are per-DISTRIBUTION, and blending alpha silhouettes with premultiplied colour into
            # one running Sigma is not a distance between either. `exclusive_judge` is what
            # catches the config that tries.
            channels="rgb",
            # None -> the first num_cond_views. NOTE this differs from the old `num_fd_views`,
            # whose None/-1 meant EVERY delivered view; state the set explicitly in a recipe.
            view_indices=None,
            init_coord_src="voxel_decoder",
            # None -> render at the BATCH's delivered resolution and let each encoder resize
            # itself (bicubic + antialias, `FeatureEncoder._preprocess`). NOT the judge's
            # `target_size`, which is what `clip_similarity` / `hpsv3` default to -- those two
            # render disjoint view sets, so their splats are irreducible and a smaller render is
            # a pure saving, while N `fd` losses render the SAME views and a per-encoder size
            # would fragment one splat into N (siglip 224, inception 299, dinov2 252 -> 3 splats
            # where 1 suffices). Matches the old `fd_img_width_px: -1` default.
            width_px=None,
            height_px=None,
            # --- forwarded to the judge's `forward`; see FDLoss -------------------------
            # Recompute the encoder forward in the backward instead of holding its activations,
            # on the GENERATED side only (the reference side already runs under `no_grad`).
            # Gradient-transparent -- the encoder is frozen and eval-pinned, so there is no RNG
            # in the recomputed region. False by default, as every LossMeta memory knob is, but
            # this is the one loss type that is routinely declared N times over ONE shared render
            # (an ensemble), so N encoders' activations stack up while the splat does not: if an
            # `fd` ensemble is what pushed the step over peak memory, turn it on here rather than
            # dropping a head.
            use_grad_checkpointing=False,
        ),
        # NOTE deliberately NO `cameras`: both sides come from one `ctx.render` call, and
        # `render_cameras` carries no ground truth. Absence from param_keys is the enforcement.
    ),
    # ---- DMD: reverse-KL regularization toward a frozen reference -----------
    # `dmd_fake_flow_matching` fits a score model to the generator's own samples;
    # `dmd_kl` turns the two models' disagreement into grad KL(q || p). They are a
    # pair: the KL term is meaningless without a fake score that tracks q.
    "dmd_fake_flow_matching": LossMeta(
        # Two modules, and keeping them separate is the point. `generator` is the SCORE
        # NET being fitted; `data` is the model whose samples are the training data. They
        # are different generators, and the rollout belongs to `data` -- so binding a
        # rollout to `generator` would be a mismatch the validator rejects.
        roles=frozenset({"generator", "data"}),
        needs_rollout=True,
        param_keys=dict(
            ffn_use_grad_checkpointing=False,
            # Timestep draws per sample, averaged. Every draw reuses the SAME rollout AND
            # the same conditioning forward, so this is the cheapest variance reduction
            # available here -- but it only reduces variance over (t, noise), never over
            # which sample the rollout produced. See compute_dmd_fake_flow_matching_loss.
            num_t_samples=1,
            # Draws per score-net call, bounding peak activation memory. SAME NAME as
            # `dmd_kl`'s knob below and the same user-facing meaning, but NOT the same
            # bargain: there the score nets run under `no_grad`, so chunking is free,
            # while here the net is being TRAINED, so each chunk is wrapped in gradient
            # checkpointing and pays one recompute. -1 = no bound.
            max_t_chunk_size=-1,
        ),
    ),
    "dmd_kl": LossMeta(
        # `generator` is the student q, sampled with a grad-carrying rollout. `teacher`
        # is the reference p and `fake_score` the fitted estimator of grad log q; both
        # are evaluated detached, so bind them WITHOUT a rollout.
        #
        # Note `teacher` must additionally never be trained by ANY phase: the estimator
        # differentiates KL(q||p) treating log p as a function of z alone, so a trainable
        # p lets the objective be driven down by moving the REFERENCE. Not checked; see
        # docs §10.
        roles=frozenset({"generator", "teacher", "fake_score"}),
        needs_rollout=True,
        param_keys=dict(
            t_min=0.02,
            t_max=0.98,
            num_t_samples=1,
            # Bounds how many of `num_t_samples` draws go through each score net per
            # call, in DRAWS (so the denoiser batch is max_t_chunk_size * b rows).
            # -1 = no bound, which is bit-identical to not having the knob. This is
            # what makes num_t_samples > 1 affordable: extra draws are cheap in FLOPs
            # but multiply peak activation memory. Exactly equivalent, not an
            # approximation -- see DMDLoss's MEMORY / CHUNKING section.
            max_t_chunk_size=-1,
            weight_mode="dmd_abs_mean",
            # Guidance on the REFERENCE score only. DMD reports guidance helps; the
            # fake score is fitted to q's own samples at a fixed conditioning, so
            # guiding it would be meaningless.
            anchor_cfg_scale=1.0,
        ),
    ),
    # ---- RealUID: inverse distillation with real-data supervision, no GAN ----
    # arXiv:2509.22459, Algorithm 1 (Appendix B), restated in OUR time convention
    # (t=0 noise, t=1 data). Reference code: github.com/David-cripto/RealUID.
    #
    # The pair mirrors the DMD pair one-for-one, and the role NAMES are identical on
    # purpose (see `realuid_distill` below):
    #
    #   realuid_fake      Alg. 1 line 6 -- fit the fake velocity field to the student's
    #                     samples AND to real data, weighted by alpha / beta.
    #   realuid_distill   Alg. 1 line 8 -- the inverse-distillation surrogate the
    #                     GENERATOR minimizes.
    #
    # At alpha == beta == 1 the pair reduces to FGM (and SiD with alpha_SiD = 0.5), and
    # `realuid_fake` becomes EXACTLY `dmd_fake_flow_matching`. That is the baseline arm.
    #
    # WHY THERE IS NO POINT SUMMING `realuid_fake` WITH `dmd_fake_flow_matching`: the
    # family is closed under weighted sums, so `w1*dmd_fake_flow_matching +
    # w2*realuid_fake(a,b)` equals `(w1+w2)*realuid_fake(a_eff,b_eff)` with (a_eff,b_eff)
    # the convex combination of (1,1) and (a,b). It buys nothing that moving alpha/beta
    # does not, and pays a second network forward for it. Summing `realuid_distill` with
    # `dmd_kl` in the generator phase is NOT degenerate -- they are different divergences
    # -- and is a supported configuration; see the plan's §15.
    "realuid_fake": LossMeta(
        # THE SAME TWO ROLES AS `dmd_fake_flow_matching`, with the same meanings, so the
        # two are drop-in alternatives in one config. `generator` is the FAKE MODEL being
        # fitted; `data` is the student whose samples are its training data, and the
        # rollout belongs to `data`.
        roles=frozenset({"generator", "data"}),
        needs_rollout=True,
        param_keys=dict(
            # RealUID's two coefficients, both in (0, 1]. `_validate_references` enforces
            # the range AND that alpha == 1 implies beta == 1: at alpha == 1 the real-data
            # term does not exist (the reference implementation's own `if alpha != 1.0`),
            # so a beta < 1 alongside it would silently do nothing but rescale the
            # generated-data target -- and the paper reports beta < alpha == 1 unstable.
            #
            # alpha == beta earns a WARNING, not an error: the paper says a zero difference
            # "means only the generator's domain is considered" and that even alpha == beta
            # < 1 has no or negative effect. alpha == beta == 1 is exempt -- that is the
            # documented FGM reduction, not a mistake.
            alpha=1.0,
            beta=1.0,
            # Sampled time range. 0 is noise, 1 is data. Matched to `dmd_kl`'s band rather
            # than to the reference's bare `torch.rand` ([0,1)) or to
            # `compute_velocity_loss`'s t_eps=1e-4, because a recipe running RealUID and
            # DMD together needs ONE t band for their `grad_x1_norm` to be comparable --
            # which is the only tool for weighting them against each other.
            t_min=0.02,
            t_max=0.98,
            ffn_use_grad_checkpointing=False,
        ),
        # NOTE deliberately NO `num_t_samples` / `max_t_chunk_size`. On
        # `dmd_fake_flow_matching` extra draws are near-free (they reuse the rollout and
        # the conditioning forward); here the real-data half already doubles the network
        # batch, so a k-draw version would multiply the larger of the two costs. Absence
        # from param_keys is the enforcement.
    ),
    "realuid_distill": LossMeta(
        # BYTE-IDENTICAL TO `dmd_kl`'s ROLES, and that is the decision, not a coincidence.
        # The target configuration sums the two losses in ONE phase (plan §15.4), so both
        # role blocks are then literally the same three lines and one module has one name.
        # `fake_score` is loose for a velocity field -- but it is already loose in `dmd_kl`
        # for the same reason (`make_score_denoiser` converts velocity to x1_hat and calls
        # the result a score), so consistency wins over a naming purity point.
        #
        # Unlike `dmd_kl`, the trainable-reference hazard IS checked here:
        # `_validate_references` requires the `teacher` module to be `trainable: false` or
        # read via `use_ema` (the mean-teacher case). A trainable p read live lets the
        # objective be driven down by moving the REFERENCE.
        roles=frozenset({"generator", "teacher", "fake_score"}),
        needs_rollout=True,
        param_keys=dict(
            # Same meaning as on `realuid_fake`, same validation -- but note alpha here is
            # only a LEARNING-RATE SCALE: Alg. 1 line 8 multiplies both of its terms by
            # alpha, so only the ratio beta/alpha shapes the target. The two coefficients
            # act independently only in `realuid_fake`.
            alpha=1.0,
            beta=1.0,
            t_min=0.02,
            t_max=0.98,
            # Guidance on the REFERENCE only, and named to match `dmd_kl`'s key so a
            # combined phase says the same thing twice rather than two things once. The
            # fake model is fitted at a fixed guidance (its adapter pins 1.0), so guiding
            # it would read it off-distribution.
            anchor_cfg_scale=1.0,
            # THE memory lever for this loss, and the one knob that has no counterpart in
            # `dmd_kl`. Unlike DMD, this loss backpropagates THROUGH both networks -- theta
            # enters their input x_t, so the gradient contains dv/dx_t -- so two full DiT
            # forwards are held for the backward where `dmd_kl` holds none. This wraps each
            # in `torch.utils.checkpoint`, dropping peak to about one forward's worth for
            # one recompute each.
            use_grad_checkpointing=False,
            # Orthogonal to the above and composable with it (both non-reentrant); the
            # first lever to try when one retained forward is still too big.
            ffn_use_grad_checkpointing=False,
        ),
    ),
}


@dataclasses.dataclass(frozen=True)
class CameraModeMeta:
    """Declarative metadata for one entry in the ``cameras`` block. Torch-free, like ``LossMeta``.

    THE SAME TWO-MODULE SPLIT as losses, for the same reason: metadata here so config validation
    needs no torch, the builder in ``multi/cameras.py``, and a ``register_camera_mode`` decorator
    that asserts the two never drift. See ``LOSS_META``.

    Attributes:
        param_keys:
            Every key this mode accepts inside its ``params:``, with defaults. PER-MODE, and that
            is the entire reason the ``cameras`` block exists rather than flat ``camera_*`` keys on
            the loss: a nested dict validated against nothing would let a typo inside ``params:``
            be silently ignored, which is the failure mode this package exists to prevent. Flat
            keys would be validated but would add six-plus keys to every loss that scores a render.

    NO ``needs_object_transform`` FLAG, deliberately. There used to be one, gating
    ``compose_in_object_coord: true`` at startup while the transform was unplumbed. It read as a
    per-mode capability but actually meant "the dataset emits ``H_obj2world``" -- a property of the
    DATA, not of a mode, and one this module cannot see because spec parsing is deliberately
    batch-free. Now that ``img_cond_ldm`` / ``lito_img_cond_ldm`` emit it, the flag would be True on
    every mode forever. ``_StepContext.render_cameras`` asserts it instead, on the first render,
    where the batch is in hand and the message can name the dataset mode.
    """

    param_keys: T.Mapping[str, T.Any] = dataclasses.field(default_factory=dict)


#: Every known camera mode. Adding one means adding one entry here and one builder in
#: ``multi/cameras.py`` -- the same contract ``LOSS_META`` has.
CAMERA_MODE_META: T.Dict[str, CameraModeMeta] = {
    # Rigid rotation of a DELIVERED camera about an up axis through the origin.
    #
    # WHY THIS IS THE DEFAULT MODE rather than sampling fresh poses: radius, elevation and field of
    # view all carry over from a real dataset camera, because a rotation about an axis through the
    # origin is a rigid motion of the whole camera. So the framing is guaranteed in-distribution for
    # both the tokenizer and the judge, and on run 1 a low `hps_score` means "bad geometry" rather
    # than "weird framing" -- which is the one confound that would make the first result unreadable.
    "orbit_cond_camera": CameraModeMeta(
        param_keys=dict(
            # Cameras per sample. Each gets its OWN azimuth draw, so at >1 the judge sees several
            # independent novel poses of the same object in one step.
            num_views=1,
            # Which delivered view to orbit. 0 is the conditioning view, whose radius/elevation/fov
            # the generator was actually trained against.
            ref_view_index=0,
            # Drawn uniformly per sample per view, in DEGREES. The default band excludes the
            # near-input wedge on both sides: at small azimuth the orbited camera nearly reproduces
            # the conditioning view, where `img_recon` already pins pixels, so the judge would spend
            # its gradient re-scoring what is already supervised.
            azimuth_deg_min=60.0,
            azimuth_deg_max=300.0,
            # ADDED to the reference camera's own elevation, in degrees. 0 -> a pure turntable at
            # the input view's height, which is the in-distribution choice.
            elevation_deg_delta=0.0,
            # true  -> orbit about the OBJECT's up axis, `H_obj2world[..., :3, 2]`. THE DEFAULT, and
            #          the plumbed one: `img_cond_ldm` / `lito_img_cond_ldm` emit the transform and
            #          `render_cameras` forwards it, asserting it is there.
            # false -> orbit about world +z. Under the dataset's `z_up` transformation that is the
            #          CONDITIONING CAMERA's up, not the object's, so the object may be tilted
            #          relative to the camera's up -- and a judge scoring tumbled views penalizes a
            #          tilt the generator cannot act on. Two uses remain: the A/B BASELINE for what
            #          the object frame is worth, and the only arm a dataset mode that emits no
            #          transform can run at all.
            compose_in_object_coord=True,
        ),
    ),
    # Fresh poses on a spherical shell, looking at the origin. The A/B arm against
    # `orbit_cond_camera`, and the one that can leave the delivered camera's elevation entirely.
    #
    # WHY IT IS NOT THE DEFAULT: it INVENTS a pinhole distance, so nothing about the framing carries
    # over from a real dataset camera and the field of view has to be derived rather than reused. It
    # is therefore only in-distribution to the extent the fov rule below is right, where
    # `orbit_cond_camera` is in-distribution by construction. Start there, A/B here.
    "random_lookat": CameraModeMeta(
        param_keys=dict(
            # Cameras per sample, each an independent draw.
            num_views=1,
            # Which delivered view supplies the FALLBACK radius and, under
            # `compose_in_object_coord: true`, the frame the draw happens in.
            ref_view_index=0,
            # Pinhole radii, in whichever frame `compose_in_object_coord` selects. Volume-uniform
            # between them, matching `plibs.uniformly_sample_a_shell`.
            #
            # null/null -> use the REFERENCE CAMERA'S OWN radius for both, i.e. the same distance as
            # the conditioning photograph. Per-object correct and needs no render-time constant, so
            # it is the default; give both a float only to deliberately widen the shell.
            pinhole_min_r=None,
            pinhole_max_r=None,
            # Radius of the sphere the look-at point is drawn from. 0 -> look at the origin exactly.
            # Nonzero off-centers the framing, which is a quality penalty the generator cannot act
            # on, so it is not a knob to reach for.
            lookat_r=0.0,
            # Degrees, a SYMMETRIC band about the up axis: keep |elevation| <= this, dropping the
            # top-down and bottom-up poles a full shell would reach. null -> the whole shell.
            #
            # Physically meaningful ONLY with `compose_in_object_coord: true`, where up is the
            # object's own axis; under `false` it clamps elevation above the INPUT PHOTO's horizon
            # instead, which is well-defined but not what the name suggests.
            max_elevation_angle=60.0,
            # THE FOV RULE, and it is not a free pair of constants: these are the values the
            # conditioning images were rendered with,
            #     fov_deg = 2 * atan2(half_width, r - r_buffer)
            # so deriving fov from the drawn radius reproduces the render-time framing instead of
            # drawing fov independently. Measured: 1.12x spread in object fill over r in [1.8, 2.6],
            # versus 2.1x if r and fov were independent. They are OBJECT-FRAME quantities (see the
            # port plan 2.10), so they only mean what they meant at render time under
            # `compose_in_object_coord: true`.
            r_buffer=0.5,
            half_width=1.25,
            # Image y points DOWN, which is what the rendering path assumes. Exposed because
            # `plibs.get_H_c2w_lookat` exposes it; flipping it renders upside down.
            invert_y=True,
            # See `orbit_cond_camera` above. `true` is the DEFAULT, and for THIS mode it is also the
            # only setting where `max_elevation_angle` and the fov constants mean what their names
            # say -- and the only one where `scale_obj2world` is applied at all, since this mode
            # invents its pinhole in the object frame rather than rotating a delivered camera.
            compose_in_object_coord=True,
        ),
    ),
}


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


#: Which weight copy a rollout or sampler reads from a generator.
#:   "live"       -- the trainable weights.
#:   "ema"        -- ``velocity_estimator_ema``, the slow copy tracked during training.
#: ``"ema_target"`` is deliberately NOT selectable: ``LiToDiTTrainer``'s samplers take
#: a bool ``use_ema`` and can only reach the primary EMA. The second slot exists for
#: the ``imf`` / ``tvm`` loss math, which reads it internally (see


@dataclasses.dataclass(frozen=True)
class EmaSpec:
    """How one generator's EMA weight copies are maintained.

    ``timm``'s ``ModelEmaV2`` is created unconditionally by
    ``LiToDiTTrainer.__init__`` and only ever written by ``update`` under
    ``no_grad`` -- it is never a gradient target. This block makes the three
    decisions the trainer needs explicit, because none of them were controllable
    before: whether to accumulate, whether to keep the module at all, and when to
    start.

    Attributes:
        replace_live_weights:
            Copy the EMA weights over the live ``velocity_estimator`` ONCE at
            construction, right after ``init_from`` loads. After that the generator's
            live weights ARE the EMA weights, so every consumer sees them with no
            plumbing -- DMD denoisers, rollouts, samplers, plots, export.

            This is what you want for a frozen reference whose source run set
            ``eval_ema: True``: the EMA copy is the model that would be shipped, and
            without this the reference is the non-EMA weights, which nobody ships.

            NOT the same as ``use_ema: true`` on a rollout or sampler, and
            deliberately not spelled the same way. Those SELECT a copy at read time,
            non-destructively, and both copies keep existing. This one is a one-shot
            destructive initialization: afterwards there is no live-vs-EMA distinction
            left to select from. Usually paired with ``keep: false``.

            Requires that the checkpoint actually supplied EMA weights --
            ``ModelEmaV2.__init__`` deepcopies the live weights, so with no
            ``velocity_estimator_ema.*`` keys the "EMA" is a copy of live and this
            would be a silent no-op. Asserted at construction.
        update:
            Accumulate the EMA. False leaves the loaded weights frozen in place --
            useful if you want a fixed reference copy rather than a tracking one.
        keep:
            Keep the EMA module. ``false`` deletes it right after construction: for
            an auxiliary trainable generator -- DMD's fake-score network, say -- the
            EMA is a whole DiT of memory and checkpoint bytes that nothing ever
            looks at. Defaults to ``true``, and is a plain bool: it used to be
            tri-state, with ``null`` meaning "auto: drop it unless something reads
            it", which inferred one flag from four separate inputs and is exactly
            the implicitness this schema removes. ``_validate_ema`` rejects
            ``keep: false`` on a generator that some rollout or sampler reads with
            ``use_ema: true``, so turning it off cannot silently break a reader.
        start_iter:
            Do not accumulate before this iteration. Per generator, unlike the
            single global knob it replaces.
        update_when_phases:
            Only accumulate when one of these phases steps. None means "any phase
            that owns this generator's velocity estimator", which is the right
            default and the previous implicit behavior.
        decay / decay_target:
            Override ``ModelEmaV2.decay`` after construction (it is a plain
            attribute). None leaves whatever the generator's own config set.

            NOTE the units. The EMA advances once per *update*, not once per
            iteration, so under a phase ratio (``schedule.every_n_iters: 5``) a
            decay of 0.999 has a 5x longer horizon in iterations than the same
            number in a single-phase run. ``{generator}/ema_num_updates`` is logged
            so the real rate is visible rather than inferred.
    """

    replace_live_weights: bool = False
    update: bool = True
    keep: bool = True
    start_iter: int = 0
    update_when_phases: T.Optional[T.Tuple[str, ...]] = None
    decay: T.Optional[float] = None
    decay_target: T.Optional[float] = None


@dataclasses.dataclass(frozen=True)
class GeneratorSpec:
    """One ``LiToDiTTrainer`` instance.

    Attributes:
        name:
            Key in ``generators``; also the ``nn.ModuleDict`` key and therefore
            part of every state-dict key (``generators.<name>....``).
        trainable:
            If False the generator is frozen (``requires_grad=False`` + pinned to
            eval mode) and must not be claimed by any phase.
        init_from:
            Checkpoint URL. Supplies BOTH the config (from ``checkpoint["config"]
            ["plm_config"]``) and the weights, so a pretrained generator needs no
            architecture config in YAML. Mutually sufficient with ``config``.
        config:
            Explicit ``{target, params}``. Required iff ``init_from`` is None. If
            both are given, this wins for construction and the checkpoint weights
            are loaded non-strictly — which requires ``allow_unsafe_overrides``.
        config_overrides:
            Deep-merged onto the checkpoint's params. Validated against
            ``SAFE_OVERRIDE_KEYS`` unless ``allow_unsafe_overrides``.
        cond_view_indices:
            Which views this generator's patch ENCODER consumes -- its model input.
            Indices into ``batch["rgbd_dict_cond"]``, e.g. ``[0]`` for a single-view
            teacher beside a 4-view student. Distinct from a sampler's / ``img_recon``'s
            ``view_indices``, which picks the views to RENDER; the two are independent on
            purpose.

            A list is taken verbatim: order preserved, duplicates allowed, and it
            overrides ``num_cond_views`` (unchecked, so four indices under
            ``num_cond_views: 1`` silently quadruples the tokens). Only the upper bound
            is asserted -- a negative index wraps instead of raising.

            None takes the first ``min(num_cond_views, views delivered)``, so too few
            views in the data config quietly yields fewer rather than erroring. Explicit
            indices avoid that and make the assignment a config fact rather than an
            artifact of dataloader ordering.
        cond_width_px / cond_height_px:
            Resolution this generator's patch encoder resizes its views TO, int or a
            list to sample from per iteration. None (default) inherits whatever the
            generator's own ``config`` / ``init_from`` checkpoint declared -- which is
            why a multi-generator recipe can already run its generators at different
            resolutions without saying so anywhere. Stating it here makes that visible
            and skips ``allow_unsafe_overrides`` (see ``SAFE_OVERRIDE_KEYS``).

            Every generator resizes independently, inside its own encoder, from the
            single resolution the dataloader delivers. So a target ABOVE the batch is
            legal but upsamples invented detail -- and expensively: 2x resolution is
            4x tokens through a quadratic-attention ViT, and it also lengthens the
            DiT's joint attention sequence. ``_BatchCache.cond_views`` warns once per
            generator when that happens.

            CHANGING THIS FROM WHAT THE CHECKPOINT TRAINED AT IS SILENT. No parameter
            shape depends on it (DINOv2 interpolates its position embedding per
            forward; the learnable head is channel-wise; the DiT reads the cond token
            count off the tensor), so nothing raises -- you simply get a model reading
            a token count and receptive field it never learned. Fine for a modest
            change or with finetuning; do not expect zero-shot equivalence.
        cond_resize_antialias:
            Antialias that resize. None (default) inherits, and the underlying default
            is False, which is the historical behavior -- plain bilinear
            ``F.interpolate``.

            Applied only where it helps: the encoder gates it on a dimension actually
            SHRINKING, so setting it true on a generator that upsamples is a no-op
            rather than a ~1e-7 perturbation. That means one setting is safe across a
            recipe whose generators resize in different directions. Purely a
            preprocessing flag: no parameter shape changes, so checkpoints stay
            compatible either way.
        freeze_submodules:
            Dotted submodule paths (relative to the generator) to freeze and pin
            to eval, e.g. ``["patch_encoder"]``. Distinct from
            ``trainable: false``, which freezes the whole generator.
        allow_unsafe_overrides:
            Escape hatch for weight-incompatible ``config_overrides`` /
            ``config`` + ``init_from``. Prints a rank-0 warning naming the keys.
        ema:
            How this generator's EMA copies are maintained; see ``EmaSpec``.
    """

    name: str
    trainable: bool = True
    init_from: T.Optional[str] = None
    config: T.Optional[T.Mapping[str, T.Any]] = None
    config_overrides: T.Mapping[str, T.Any] = dataclasses.field(default_factory=dict)
    cond_view_indices: T.Optional[T.Tuple[int, ...]] = None
    cond_width_px: T.Optional[T.Union[int, T.Tuple[int, ...]]] = None
    cond_height_px: T.Optional[T.Union[int, T.Tuple[int, ...]]] = None
    cond_resize_antialias: T.Optional[bool] = None
    freeze_submodules: T.Tuple[str, ...] = ()
    allow_unsafe_overrides: bool = False
    ema: EmaSpec = dataclasses.field(default_factory=EmaSpec)

    @property
    def module_path(self) -> str:
        """Dotted attribute path of this generator on the trainer."""
        return f"generators.{self.name}"

    @property
    def cond_overrides(self) -> T.Dict[str, T.Any]:
        """The conditioning knobs this spec states explicitly, for injection.

        Returns:
            ``{param_name: value}`` for every non-None conditioning field, empty when
            all of them inherit. Deep-merged into the generator's ``plm_config.params``
            by ``LiToDiTMultiTrainer._build_generator``.
        """
        out: T.Dict[str, T.Any] = {}
        for key in ("cond_width_px", "cond_height_px", "cond_resize_antialias"):
            value = getattr(self, key)
            if value is not None:
                # Lists round-trip as tuples through the spec; LiToDiTTrainer indexes
                # them, so hand back a list to keep the config JSON-shaped.
                out[key] = list(value) if isinstance(value, tuple) else value
        return out


@dataclasses.dataclass(frozen=True)
class DiscriminatorSpec:
    """One adversarial critic. Constructed in M2; validated from M1.

    Attributes:
        name: Key in ``discriminators``; also the ``nn.ModuleDict`` key.
        trunk_from_generator: Generator whose velocity estimator seeds the trunk.
        trunk_from_source: ``"ema"`` (default, more stable per DMD2) or ``"live"``.
        num_blocks: Extra transformer blocks stacked on the copied trunk.
        freeze_trunk: Freeze the copied trunk for the whole run.
        freeze_trunk_during_warmup:
            Freeze the trunk while its phase is still in warmup, so an aggressive
            warmup lr only touches the freshly-initialized branches (Self-Forcing).
    """

    name: str
    trunk_from_generator: str
    trunk_from_source: str = "ema"
    num_blocks: int = 2
    freeze_trunk: bool = False
    freeze_trunk_during_warmup: bool = True

    @property
    def module_path(self) -> str:
        """Dotted attribute path of this discriminator on the trainer."""
        return f"discriminators.{self.name}"


@dataclasses.dataclass(frozen=True)
class RolloutSpec:
    """A named generator sampling recipe; also the per-phase memo key.

    Two losses naming the same rollout share ONE forward pass. Naming rollouts
    (rather than keying a memo on an anonymous tuple of fields) makes that sharing
    visible in the config and makes "why did this iteration do two rollouts?"
    answerable by reading the YAML.

    Attributes:
        name: Key in ``rollouts``; what ``losses[].rollout`` refers to.
        generator: Which generator to roll out.
        engine:
            ``"fm"``        — standard flow matching (``DiffusionTransformer``).
            ``"imf"``       — improved mean flow, mean-velocity head (few-step).
            ``"imf_inst"``  — IMF used as an instantaneous velocity predictor.

            ``"fm"`` and ``"imf"`` now share the same precision discipline: the state
            and the accumulation are fp32, autocast is disabled at the integration
            boundary and re-enabled only around the network forward, and the autocast
            flags are captured at CALL time and handed to the step explicitly — so a
            ``per_step_grad_ckpt`` recompute, which runs during backward and outside
            that context, uses the same precision as the forward it replays. (Get that
            last part wrong and the gradients are silently incorrect.) ``"fm"``
            additionally pins the autocast DTYPE, which it needs because
            ``ode_adjoint`` re-evaluates the network across an autograd ``Function``
            boundary that the ambient dtype does not cross.

            Pick by which parameterization the generator was trained for, not by
            precision: ``"imf"`` is the few-step mean-flow head, ``"fm"`` the
            multi-step instantaneous-velocity one.
        num_steps:
            Number of integrator steps; every sampler in ``LiToDiTTrainer`` shares that
            convention. Must be >= 1. Ignored when ``num_steps_min/max`` are set.
        num_steps_min / num_steps_max:
            Draw ``num_steps`` uniformly per ITERATION (not per loss) from
            ``[min, max]``. The draw is rank-synced via ``generator_shared`` and
            becomes part of the memo key, so all losses in an iteration agree.

            NOTE the draw is PER ROLLOUT NAME, so two rollouts that both randomize
            get INDEPENDENT counts in the same iteration. That is VARIANCE, not bias:
            each rollout's count is marginally uniform over the range, so a DMD
            fake-score / KL pair both see the same step-count MIXTURE and the estimator
            targets the KL against that mixture. Tying them (one fixed ``num_steps``)
            only reduces per-iteration variance.
        method: Integrator, ``"euler"`` or ``"heun"``.
        with_grad: Build an autograd graph through the rollout.
        grad_method:
            How the rollout backprops. ``engine="fm"`` accepts ``"unrolled"`` |
            ``"per_step_grad_ckpt"`` | ``"ode_adjoint"`` (see
            ``e2e_sample_latent_with_grad``); ``engine="imf"`` accepts the first two
            (see ``imf_sampling_with_grad``) — mean flow has no continuous adjoint,
            because the u-head returns an interval-mean velocity rather than
            ``dx/dt``. Defaults to ``"per_step_grad_ckpt"``, and to ``"none"`` when
            ``with_grad`` is False. A real value on a grad-free rollout is legal but
            inert: with no backward there is nothing for checkpointing to trade.
        backprop_from_t:
            TRUNCATED BACKPROP (DRaFT-K), in units of ODE TIME. Integrator steps whose
            output time is below this run under ``no_grad`` and are detached, so only the
            tail of the trajectory carries gradient. None (the default) = full backprop.

            Backprop through a long unroll of a TIED-WEIGHT network amplifies as it
            propagates back; measured on ``singleview_dmd`` at 20 steps,
            ``||dL/dx_t|| / ||dL/dx_1||`` is ~1 for ``t >= 0.8``, grows ~2x per Euler step
            down to ``t ~ 0.35``, then saturates near 400x. So the full gradient is dominated
            by the most sensitive mid-trajectory directions and ``grad_clip`` becomes the real
            step-size control; truncating to the flat tail fixes the conditioning at the
            source. Expressed as a TIME because the knee sits at a fixed ``t`` while
            ``num_steps`` may be drawn per iteration -- a fixed step count would straddle it
            differently every iteration.

            NOT free: it discards most of the gradient MAGNITUDE (>99% at the measured knee),
            so it changes the objective and wants an A/B with a re-tuned lr / grad_clip.

            Rejected on a grad-free rollout (nothing to truncate) and with
            ``grad_method: "ode_adjoint"`` (which re-solves the trajectory rather than
            stepping through retained states, so it has no per-step boundary). Truncation
            applies to the SHARED graph, so every loss reading this rollout is truncated
            identically -- which keeps their relative weighting at ``x1`` intact.
            See ``LiToDiTTrainer.resolve_backprop_start_step``.
        grad_weight_func:
            PER-STEP GRADIENT WEIGHTS ``w(t)`` -- the continuous form of
            ``backprop_from_t``, which only offers 1 or 0. Treating each integrator step as
            its own network (they share weights, but the tied gradient is still the SUM of
            per-step contributions ``sum_k g_k``), ``w_k`` is that step's learning-rate
            multiplier: the parameter gradient becomes ``sum_k w_k g_k``. One of:

              * None -- disabled; every step at ``w = 1``. Exactly today's behavior.
              * ``"t"``     -- ``w = t``. Smooth, mild de-emphasis of the noisy early steps.
              * ``"t^2"``   -- ``w = t^2``. Same shape, stronger.
              * ``"piecewise_constant"`` / ``"piecewise_linear"`` -- read
                ``grad_weight_at_t``.

            Motivation is the same measurement ``backprop_from_t`` exists for: >99.8% of the
            parameter gradient comes from ``t < 0.4`` because backprop through a tied-weight
            unroll amplifies (~2x per Euler step through the middle, ~400x overall). Deleting
            those steps is one answer; weighting them is the general one, and
            ``w(t) ~ 1/ratio(t)`` read off the ``grad_probe`` figure equalizes every step's
            contribution.

            COMPOSES with ``backprop_from_t`` rather than excluding it. That knob buys memory
            and compute (truncated steps retain no activations and are never recomputed); this
            one buys conditioning. A leading run of zero weights is routed to the same detach
            path automatically, so the two never disagree about the boundary.

            Weights are used RAW, never renormalized to sum to ``num_steps``: any such target
            is arbitrary when ``num_steps`` is drawn per iteration, and renormalizing would
            mean editing one breakpoint silently retunes every other step. So this changes the
            gradient MAGNITUDE and wants ``lr`` / ``grad_clip`` retuned -- which is why the
            resolved weights are logged as ``{phase}/{rollout}/grad_weight_*``.

            The forward pass is EXACTLY unchanged whatever the weights: the mechanism is an
            identity-forward / scale-backward view on the parameters and the conditioning. See
            ``lito_dit_trainer.resolve_step_grad_weights`` and ``grad_scaled_parameters``.

            Rejected on a grad-free rollout and with ``grad_method: "ode_adjoint"``, for the
            same reasons as ``backprop_from_t``.
        grad_weight_at_t:
            ``[[t, w], ...]`` breakpoints, required by -- and only legal for -- the two
            piecewise ``grad_weight_func`` forms. Strictly increasing in ``t``, every ``t`` in
            ``[0, 1)``, first entry at ``t = 0``, every ``w >= 0``, at least one ``w > 0``.

            A breakpoint's value takes effect AT its own ``t`` and holds until the next one
            (``w(t) = w_j`` for ``t`` in ``[t_j, t_{j+1})``), and the final value holds above
            the last breakpoint. So ``[[0.0, 0.0], [0.78, 1.0]]`` gives ``w(0.77) = 0`` and
            ``w(0.78) = 1``, which is what makes it produce exactly the gradient of
            ``backprop_from_t: 0.78``.

            Expressed against ODE TIME, not step index, because ``num_steps`` may be drawn per
            iteration -- a per-index list would mean something different on every update.
        use_ema:
            Sample from the generator's EMA copy instead of its live weights. The
            EMA is frozen, so this is rejected at startup together with
            ``with_grad: true``, and rejected against a generator declaring
            ``ema.keep: false``.
        cfg_scale: Classifier-free guidance scale; 1.0 disables.
        ffn_use_grad_checkpointing: Recompute per-block FFNs in backward.
        group_size:
            Draw this many samples per conditioning by repeat-interleaving the
            cond tokens to ``(b * group_size, m, d)``. Reserved for group-relative
            RL (GRPO); 1 everywhere else.
        record_trajectory:
            Return every ODE step (``t``, ``x_t``, ``x_next``, ``eps``, ``mean``,
            ``log_prob``) in the rollout dict. Reserved for RL. Default False so
            no non-RL family pays the memory.
        stochastic:
            Use an SDE sampler. Required for a tractable per-step log-prob (a
            deterministic ODE has no density). Reserved for RL; not yet
            implemented.
        save_to_buffer:
            Name of a ``buffers`` entry to store this rollout's result into, or None.
            The write is detached, so a ``with_grad: true`` rollout may write -- and that
            is the intended topology: the generator phase's expensive differentiable
            rollout fills the pool that the fake-score phase reads, so the write is never
            gated on the read. Skipped entirely outside the buffer's declared split, so
            validation never contributes to a training pool.

            Requires ``group_size == 1``: at ``g > 1`` the sample is ``(b*g, ...)`` while
            its conditioning is ``(b, ...)``, and a buffer entry pairs one sample with
            the views that produced it.
        num_cond_views:
            How many of the delivered conditioning views THIS rollout conditions on, or
            None to use whatever the generator would. Same meaning as the generator's own
            ``num_cond_views`` -- the first N delivered views -- so that a rollout and a
            generator saying "2 views" mean the same thing.

            Overrides an explicit ``generators.<name>.cond_view_indices`` rather than
            narrowing it, which is why setting both draws a startup warning: the resolved
            selection is well defined (the first N) but probably not what was meant.
        prob_drop_cond_camera:
            Per-SAMPLE probability of zeroing this rollout's camera-derived conditioning.
            Declared HERE, not read from the generator's ``optim_config``: that value
            arrives from the ``init_from`` checkpoint, so it is invisible in the recipe and
            cannot differ between two rollouts of one generator. Defaults to no dropping
            whatever the checkpoint says, and a checkpoint carrying a nonzero value draws a
            startup warning saying it is ignored.

            Per rollout because the mask describes HOW A SAMPLE WAS GENERATED: two
            rollouts of one generator may legitimately want different values, and a replay
            buffer entry has to record the one actually in force. Drawn once per
            ``(batch, rollout)`` so every conditioning forward in an iteration agrees.

            Inert unless the generator's architecture consumes cameras
            (``cond_use_patch_origin`` / ``cond_use_patch_plucker`` /
            ``cond_use_pixel_plucker``); a nonzero value on a camera-free generator warns
            at startup rather than silently doing nothing. That cannot be checked here --
            those flags come from the checkpoint and this module is torch-free.
    """

    name: str
    generator: str
    engine: str = "fm"
    num_steps: int = 1
    num_steps_min: T.Optional[int] = None
    num_steps_max: T.Optional[int] = None
    method: str = "euler"
    with_grad: bool = True
    grad_method: str = "per_step_grad_ckpt"
    use_ema: bool = False
    cfg_scale: float = 1.0
    ffn_use_grad_checkpointing: T.Union[bool, int] = False
    backprop_from_t: T.Optional[float] = None
    grad_weight_func: T.Optional[str] = None
    grad_weight_at_t: T.Optional[T.Tuple[T.Tuple[float, float], ...]] = None
    group_size: int = 1
    record_trajectory: bool = False
    stochastic: bool = False
    save_to_buffer: T.Optional[str] = None
    num_cond_views: T.Optional[int] = None
    prob_drop_cond_camera: float = 0.0

    @property
    def is_num_steps_random(self) -> bool:
        """True if ``num_steps`` is drawn per iteration rather than fixed."""
        return self.num_steps_min is not None and self.num_steps_max is not None


@dataclasses.dataclass(frozen=True)
class BufferSpec:
    """A fixed-capacity replay pool of past rollout samples.

    Declared at the top level, alongside ``rollouts``; written by any rollout naming it
    in ``save_to_buffer`` and read by any loss role naming it in ``buffer``. The point is
    to amortize an expensive rollout across the cheap steps that follow it: with a 20-step
    ``q_grad`` written once per generator update and read by a fake-score phase running
    every iteration, the reading phase drops ~4x in cost.

    ONE FIELD IS THE WHOLE SCHEMA BESIDES LIFETIME, deliberately. Storage layout (host
    memory, views as uint8, contents fixed at sample + conditioning + camera) is not
    configurable, and there is no ``type`` or ``sync`` field for the cross-rank variant
    that does not exist yet. ``RoleBinding`` records what happened the last time this
    package accumulated speculative fields; adding ``sync: true`` when there is something
    behind it is purely additive.

    TWO INVARIANTS THE CONFIG MUST MAINTAIN. Neither is validated -- checking them would
    mean teaching the resolver what makes two sampling recipes equivalent, which is more
    machinery than the failure justifies -- so they are stated here instead:

    1. **Every rollout writing to one buffer, and every rollout a reading role falls back
       to, should define the same sampling recipe** (same ``generator``, ``engine``,
       ``num_steps``, ``method``, ``cfg_scale``, ``use_ema``). Otherwise the pool holds a
       mixture of distributions and the score net fitted to it is not the score of what
       ``dmd_kl`` samples. Note the sharp edge: ``resolved_num_steps`` draws a randomized
       ``num_steps`` per rollout NAME, so two rollouts with identical
       ``num_steps_min/max`` still disagree every iteration -- matching a randomized step
       count across a buffer is not expressible.
    2. **The reading generator wants the views the writing rollout's generator used.**
       Views are stored already sliced by the writer's ``cond_view_indices`` and nothing
       re-slices on read, so a writer and reader with different view selections mismatch
       silently.

    Attributes:
        name: Key in the ``buffers`` block; referenced by rollouts and roles.
        capacity:
            Maximum SAMPLES held, not batches. Doubles as the staleness dial, and in the
            natural topology it has a direct reading: when the writer is the generator
            phase, consecutive writes are one generator update apart, so ``capacity``
            samples span the last ``capacity`` versions of ``q``. Writing from the
            reading phase's own rollout too mixes in fresh samples and makes the same
            capacity span far less history.
        min_size:
            Rows the pool must HOLD before it will serve anything; until then every read
            falls back to its rollout. Defaults to 1, which is "serve as soon as there is
            something", i.e. exactly the behavior before this field existed.

            The point is diversity, not warmup for its own sake. A pool holding one or two
            rows serves the same one or two samples over and over, so a loss reading it at
            a high ``prob_from_buffer`` trains on almost no variety while looking like it
            is replaying successfully. ``min_size`` is how you say "do not start replaying
            until there is a real population to draw from". Watch
            ``buffer/<name>_<split>/size`` climb to it.

            Counts rows HELD, so ``clear_every_epoch`` re-arms the gate and a cleared
            validation pool warms up again from scratch -- which for a short validation
            pass may mean it never serves at all. Once reached the gate stays open, since
            ``count`` only saturates at ``capacity`` from there.

            Must be ``<= capacity``: a larger value can never be reached, so the pool
            would sit inert forever with every read silently falling back.
        split:
            ``"train"``, ``"valid"`` or ``"both"``. ``"both"`` creates two INDEPENDENT
            instances under one name -- that separation is the mechanism that keeps
            validation samples out of the training pool, not a convention. A read or
            write from a split with no instance is a silent no-op, so the read simply
            falls back to its rollout.
        clear_every_epoch:
            Empty the buffer at the start of each validation pass. Only affects a
            ``valid`` instance (there is no train-epoch boundary in an iterable-dataset
            run). Matters because a persistent validation pool makes the validation
            metric a function of validation HISTORY -- the pass at iteration 2000 would
            read samples buffered at iteration 1000 -- which breaks comparability across
            checkpoints, and ``model_saving_monitor_loss`` ranks checkpoints on exactly
            such a metric. Clearing makes each pass self-contained: cold at the start, so
            early batches roll out fresh and later ones may replay from within the pass.
    """

    name: str
    capacity: int
    min_size: int = 1
    split: str = "train"
    clear_every_epoch: bool = False

    @property
    def splits(self) -> T.Tuple[str, ...]:
        """Which split instances this buffer has.

        Returns:
            ``("train",)``, ``("valid",)`` or both, in that order.
        """
        return ("train", "valid") if self.split == "both" else (self.split,)


@dataclasses.dataclass(frozen=True)
class JudgeSpec:
    """A frozen scoring model shared by every loss that names it.

    Declared at the top level alongside ``rollouts`` / ``buffers``, and constructed by the
    trainer into ``self.judges: nn.ModuleDict``. A registered loss adapter is a plain
    function and cannot own weights, so a judge with 300M-7B parameters has to be a
    submodule of the trainer, reached through ``ctx``.

    NAMED, not value-keyed -- the opposite call from renders, for a reason. A judge is an
    IDENTITY: a large object that must be THE SAME INSTANCE for two losses. A render is a
    VALUE, a deterministic function of (gaussians, cameras, size), so it is memoized on
    those. Identity wants names; values want value-keys.

    NOT inside a generator, which is where ``LiToDiTTrainer`` builds its FD/MIND encoders
    (``lito_dit_trainer.py``, off ``optim_config["loss_weight_fd_rgb"] > 1e-6``). That is a
    weight in the GENERATOR's config deciding module construction -- the push-not-pull
    pattern this package exists to remove -- and it gives one copy PER GENERATOR, so a DMD
    recipe with three generators would instantiate a 7B preference model three times.

    CONVENTIONS EVERY JUDGE FOLLOWS. Documented here, not inherited: there is deliberately
    no judge base class, because what one could share is five lines while the property that
    matters is already checked exactly. See documentation/reward-loss-design.md §2.

      inputs      (b, q, h, w, 3) premultiplied on black, [0, 1], channels-LAST -- exactly
                  what ``ctx.render`` and ``ctx.gt_views`` return, so an adapter passes them
                  through unreshaped. The judge owns the (b, q) -> (b*q) flatten and the
                  permute to channels-first, because the reduction over views is part of its
                  objective. (This differs from ``FDLoss``, which predates the convention and
                  takes channels-first.)
      reduction   ``"mean"`` -> (,) ; ``"per_sample"`` -> (b,). ``per_sample`` is what a
                  future best-of-k selection or a GRPO advantage needs, so the vocabulary is
                  fixed now rather than retrofitted. Adapters hard-code ``"mean"``:
                  ``_compute_phase_loss`` logs every key a loss returns, so a (b,) loss would
                  break ``self.log``.
      returns     a dict with ``loss`` -- a quantity to MINIMIZE -- plus detached SCALARS for
                  logging, like ``FDLoss``. A judge returning a score instead of a loss
                  inverts the objective and produces a plausible curve with a diverging model.
      no weight   the phase applies ``weight`` / ``weight_schedule`` from the loss
                  declaration (``_compute_phase_loss``), so a ``weight`` constructor argument
                  would be applied twice. (``FDLoss`` has one only because it predates this.)
      resolution  advertise ``target_size``; the encoder resizes internally, so a LARGER
                  input is always acceptable and a smaller one is upsampling into the judge.
                  Adapters assert against it and ``_print_resolved_spec`` prints it.
      frozen      freeze parameters and ``.eval()`` at the END of ``__init__``. Enforced, not
                  trusted: the trainer registers ``judges.<name>`` in
                  ``_frozen_module_paths``, which both re-pins eval on every ``train()`` and
                  makes ``_assert_declared_frozen_is_frozen`` fail at startup otherwise.

    Attributes:
        name: Key in the ``judges`` block; referenced by a loss's ``judge``.
        config:
            ``{target, params}`` for ``config_utils.instantiate_from_config``. Held as raw
            config rather than parsed fields because a judge's parameters are its own
            business -- this package validates the REFERENCE, and the judge class validates
            its arguments in its own ``__init__``, where the error message can be specific.
    """

    name: str
    config: T.Mapping[str, T.Any]


@dataclasses.dataclass(frozen=True)
class CameraSpec:
    """A named recipe for SYNTHESIZING camera poses, rather than using the delivered ones.

    Declared at the top level alongside ``judges`` / ``rollouts``, and named by a loss's
    ``cameras:``, exactly one of which it sets alongside ``view_indices``.

    WHY THIS EXISTS. ``view_indices`` can only address the views the dataloader delivers -- four,
    fixed per object, and the same four every time that object is drawn. A judge scored on them can
    be satisfied by getting four viewpoints right, which is the discrete version of the billboard
    failure. A named camera set instead draws a DIFFERENT novel pose each iteration, so there is no
    finite set of viewpoints to overfit.

    NAMED, and stochastic-by-design, which is why it is a block rather than inline keys. Three
    reasons, in order of how much they cost to get wrong:

      * a nested ``camera: {...}`` dict on the loss would be validated against nothing, so a typo
        INSIDE it would be silently ignored -- and a silently-ignored ``azimuth_deg_max`` is a
        different experiment, not an error. ``CAMERA_MODE_META`` gives each mode its own
        ``param_keys``, so ``_parse_cameras`` rejects the typo at startup.
      * flat ``camera_azimuth_deg_min``-style keys WOULD be validated, but add six-plus keys to
        every loss that scores a render, for a setting most of them do not use.
      * a name is what lets two losses SHARE one draw later. They do not yet -- the draw happens
        per adapter call -- but the moment sharing is wanted it moves into
        ``_draw_iteration_randoms`` keyed ``f"cameras::{name}"``, and only a named thing can be
        keyed that way.

    NO GROUND TRUTH EXISTS AT A SYNTHESIZED POSE, which is the one structural consequence. A
    reference-free judge does not care; every pixel loss does. ``ctx.render`` therefore OMITS
    ``gt_rgb`` / ``gt_alpha`` on this path so a consumer needing them fails loudly instead of
    comparing against the wrong view, and ``img_recon`` cannot name a camera set at all -- enforced
    for free, since ``cameras`` is not in its ``param_keys``.

    Attributes:
        name: Key in the ``cameras`` block; referenced by a loss's ``cameras``.
        mode: One of ``CAMERA_MODE_META``. Selects the builder in ``multi/cameras.py``.
        params:
            Fully defaulted from that mode's ``param_keys``, so a builder never has to handle a
            missing key.
    """

    name: str
    mode: str
    params: T.Mapping[str, T.Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ScheduleSpec:
    """When a phase is active, and how many updates it performs when it is.

    Attributes:
        every_n_iters:
            Active when ``(train_iter - first_iter) % every_n_iters == 0``. With
            two phases at 1 and 5 you get the 5:1 TTUR ratio used by DMD2 and
            R3GAN.
        first_iter: Not active before this iteration (per-phase warmup gate).
        last_iter: Not active at or after this iteration. None -> never stops.
        updates_per_iter:
            Backward + step this many times on an active iteration, on the SAME
            batch. Genuinely different from ``every_n_iters`` (which changes the
            ratio across *different* batches) — a distinction the GAN trainer's
            ``gan_d_g_update_ratio`` could not express. You cannot resample a
            batch inside ``training_step``, so same-batch is the only option here.
    """

    every_n_iters: int = 1
    first_iter: int = 0
    last_iter: T.Optional[int] = None
    updates_per_iter: int = 1

    def is_active(self, train_iter: int) -> bool:
        """Whether the owning phase runs on iteration ``train_iter``.

        Must be a pure function of ``train_iter`` so every DDP rank agrees; a
        data-dependent answer would deadlock the collective in the backward pass.

        Args:
            train_iter: Completed training iterations (the ``train_iter`` buffer).

        Returns:
            True if the phase should run this iteration.
        """
        if train_iter < self.first_iter:
            return False
        if self.last_iter is not None and train_iter >= self.last_iter:
            return False
        return (train_iter - self.first_iter) % self.every_n_iters == 0

    def run_index(self, train_iter: int) -> int:
        """Which activation of this phase ``train_iter`` is, counting from 0.

        The denominator for every per-phase cadence -- see ``ProbeSpec``, whose knobs are
        in units of RUNS rather than iterations precisely so they compose with
        ``every_n_iters`` instead of fighting it.

        A pure function rather than a counter, deliberately. A real counter would need a
        registered buffer per phase, resume handling, and would drift if ``phases`` were
        reordered -- which Lightning's restore-optimizer-state-by-list-index already makes
        hazardous. This needs none of that: ``train_iter`` is already a saved buffer, so the
        derivation is rank-uniform and resume-exact for free.

        Args:
            train_iter: Completed training iterations.

        Returns:
            0 on the phase's first active iteration, 1 on its next, and so on. NEGATIVE
            before ``first_iter``, so callers must gate on ``is_active`` first (every
            cadence in this file does).
        """
        return (train_iter - self.first_iter) // self.every_n_iters


@dataclasses.dataclass(frozen=True)
class ProbeSpec:
    """Per-phase gradient-diagnostic cadences, in units of THIS PHASE'S UPDATES.

    WHY UPDATES AND NOT ITERATIONS. These used to be three ``optim_config`` keys compared
    against ``train_iter``, which was wrong in three separate ways once a phase had
    ``every_n_iters > 1`` -- the probe only runs inside an active phase, so the effective
    condition was ``train_iter % m == 0 AND train_iter == first_iter (mod n)``:

      * ``m`` dividing ``n`` made ``m`` a silent NO-OP (``m=10, n=10`` probed every update).
      * otherwise the real period was ``lcm(m, n)``, not ``m`` (``m=3, n=10`` -> 30).
      * and if ``first_iter`` was not a multiple of ``gcd(n, m)`` the two were
        UNSATISFIABLE and the probe never fired at all, silently. (``first_iter: 1005``,
        ``n=10``, ``m=10`` -> never.)

    Counting this phase's own runs makes the period exactly ``n_runs * every_n_iters`` for
    every ``first_iter``, with no alignment condition. Living in the phase block rather than
    in ``optim_config`` is the other half of that fix: "runs of WHICH phase" is answered by
    position, next to the ``schedule`` these numbers multiply.

    There is deliberately no global default to fall back on. A two-level
    default/override resolution is the kind of indirection this schema exists to avoid;
    absent means off, per phase, and ``_validate_probes`` rejects a block that could never
    fire.

    Attributes:
        every_n_runs:
            ``||dL/dx_t||`` at every integrator state plus ``||dL/dx1||``, reduced to five
            scalars per rollout (``dLdx_in`` / ``dLdx_out`` / ``dLdx_max`` /
            ``dLdx_in_over_out`` / ``x1_grad_norm``). NEAR FREE -- the states it hooks are
            already retained -- so 1 is a reasonable production value.
        plot_every_n_runs:
            The ``||dL/dx_t|| / ||dL/dx1||`` vs ODE-time FIGURE, plus the same profile as one
            rank-0 log line. Cheap but it is image and log volume. Implies the recording that
            ``every_n_runs`` does, whatever that is set to.
        loss_every_n_runs:
            Per-LOSS ``||dL/dx1||``, which puts a reward term and ``dmd_kl`` on one scale.
            THE EXPENSIVE ONE: a second backward through render + gaussian decode + LPIPS,
            roughly 5-15% of the phase.

        All three: 0 (the default) disables that probe for this phase.
    """

    every_n_runs: int = 0
    plot_every_n_runs: int = 0
    loss_every_n_runs: int = 0

    @property
    def any_enabled(self) -> bool:
        """Whether this phase probes anything at all."""
        return max(self.every_n_runs, self.plot_every_n_runs, self.loss_every_n_runs) > 0


@dataclasses.dataclass(frozen=True)
class ParamSelector:
    """Which parameters a phase's optimizer owns.

    Matching is by dotted module path against ``trainer.named_parameters()``: a
    parameter matches ``p`` if its name equals ``p`` or starts with ``p + "."``.
    Paths are the trainer-level (prefixed) ones, e.g.
    ``"generators.student.velocity_estimator"``.

    Attributes:
        include_modules: Paths to claim.
        exclude_modules: Paths to un-claim, applied after includes.
    """

    include_modules: T.Tuple[str, ...] = ()
    exclude_modules: T.Tuple[str, ...] = ()

    def matches(self, param_name: str) -> bool:
        """Whether ``param_name`` is claimed by this selector.

        Args:
            param_name: A key from ``trainer.named_parameters()``.

        Returns:
            True if included and not excluded.
        """
        if not any(is_under(param_name, p) for p in self.include_modules):
            return False
        return not any(is_under(param_name, p) for p in self.exclude_modules)

    def owns_module(self, module_path: str) -> bool:
        """Whether this selector claims (some of) a module's parameters.

        Unlike ``matches``, which asks about one parameter, this asks about a whole
        submodule and so must also count the case where the selector names
        something *inside* it — e.g. a selector for
        ``generators.s.velocity_estimator.blocks`` does own part of
        ``generators.s.velocity_estimator``. Used by the phase-ordering assert and
        by the EMA update, both of which reason about modules rather than tensors.

        Args:
            module_path: Dotted trainer-level module path.

        Returns:
            True if any included path overlaps ``module_path`` and is not excluded.
        """
        overlaps = any(is_under(module_path, p) or is_under(p, module_path) for p in self.include_modules)
        if not overlaps:
            return False
        return not any(is_under(module_path, p) for p in self.exclude_modules)


@dataclasses.dataclass(frozen=True)
class PhaseSpec:
    """One optimizer == one backward == one step.

    The position of a phase in ``TrainingSpec.phases`` is its execution order within
    an iteration. It is a MODELING choice, not a correctness constraint: ``_run_phases``
    builds a fresh ``_StepContext`` per phase and drops it before the next phase starts,
    and each phase's backward happens before its own ``optimizer.step()``, so no autograd
    graph ever spans a step. DMD2's TTUR -- update the fake score more often than the
    generator, and update it FIRST so the KL sees a fresher score -- is expressed here.

    Attributes:
        name: Referenced by ``losses[].phase``.
        params: Which parameters this optimizer owns.
        lr / betas / weight_decay: AdamW hyperparameters.
        betas_warmup:
            Betas used while ``schedule.first_iter`` has not been reached by the
            *other* phases — i.e. while this phase is the only one training. A
            critic benefits from momentum before its adversary starts moving, and
            from ``beta1=0`` afterwards. None -> always use ``betas``.
        lr_warmup: Learning rate during the same window. None -> always ``lr``.
        grad_clip:
            Manual clip magnitude. NOT the Trainer's ``gradient_clip_val``, which
            must be ``null`` under manual optimization (``clip_gradients`` raises
            if the Trainer value is non-None and differs — and ``0`` is non-None).
        lr_scheduler_config: ``{target, params}`` stepped once per update, or None.
        schedule: When this phase runs.
        probe:
            Gradient-diagnostic cadences for this phase, in units of its own updates.
            See ``ProbeSpec``; absent means no probes.
        rollout:
            Default rollout name for losses in this phase that do not name one.
            Lets a whole phase share one rollout with no per-loss config.
        freeze_during_warmup:
            Module paths to freeze while this phase is in its warmup window
            (Self-Forcing's frozen-critic-trunk trick). Applied BEFORE
            ``toggle_optimizer``, which snapshots ``requires_grad``.
    """

    name: str
    params: ParamSelector
    lr: float = 1e-5
    betas: T.Tuple[float, float] = (0.9, 0.999)
    betas_warmup: T.Optional[T.Tuple[float, float]] = None
    lr_warmup: T.Optional[float] = None
    weight_decay: float = 0.01
    grad_clip: T.Optional[float] = 10.0
    lr_scheduler_config: T.Optional[T.Mapping[str, T.Any]] = None
    schedule: ScheduleSpec = dataclasses.field(default_factory=ScheduleSpec)
    probe: ProbeSpec = dataclasses.field(default_factory=ProbeSpec)
    freeze_during_warmup: T.Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class WeightSchedule:
    """Linear ramp of a loss weight over iterations.

    Lets you fade one objective out while fading another in without restarting a
    run — cheap given the ``train_iter`` buffer, and much better than editing a
    constant and relaunching.

    Attributes:
        start_iter / end_iter: Ramp window. Before/after, the weight is clamped.
        start_weight / end_weight: Multiplier at each end of the window.
    """

    start_iter: int
    end_iter: int
    start_weight: float
    end_weight: float

    def weight_at(self, train_iter: int) -> float:
        """Interpolated weight at ``train_iter`` (clamped outside the window)."""
        if train_iter <= self.start_iter:
            return self.start_weight
        if train_iter >= self.end_iter:
            return self.end_weight
        span = max(self.end_iter - self.start_iter, 1)
        frac = (train_iter - self.start_iter) / span
        return self.start_weight + frac * (self.end_weight - self.start_weight)


@dataclasses.dataclass(frozen=True)
class LossSpec:
    """One loss term: which family, which phase updates it, and its multiplier.

    The phase objective is ``sum_i(weight_i * loss_i)`` over the losses tagged
    to that phase, and exactly one ``manual_backward`` runs on that sum per update.

    Declared NESTED under its phase in config, because one phase is exactly one
    optimizer and one backward on the weighted sum of its losses -- so the nesting
    is the execution model rather than something you reconstruct by scanning a flat
    list. ``TrainingSpec.losses`` is still flattened for the runtime.

    A phase's ``losses`` is a list rather than a dict so the same loss type may
    appear more than once with different arguments (e.g. ``img_recon`` at two
    resolutions); ``name`` disambiguates them and is the logging namespace.

    Attributes:
        name: Logging namespace within its phase. Defaults to ``loss_type``.
        loss_type: Key in ``LOSS_META``; selects the implementation in loss_types.py.
        phase:
            Owning phase name. NOT a config field -- it is filled in from the
            nesting, since a loss is declared inside the phase whose optimizer
            updates it. The runtime still wants it flat, so it lives here.
        weight: Static multiplier. Overridden by ``weight_schedule`` if set.
        weight_schedule: Optional linear ramp replacing ``weight``.
        roles:
            Resolved role -> object name, e.g.
            ``{"generator": RoleBinding(module="student", rollout="r10"),
            "teacher": RoleBinding(module="anchor", use_ema=True)}``.
        judge:
            Name of the ``judges`` entry that scores this loss, or None. STRUCTURAL, like
            ``roles`` -- not a numeric knob -- which is why it is a reserved key rather than
            a ``param_key``. Required iff ``meta.needs_judge``.
        params: Family-specific keyword arguments (validated against ``param_keys``).
    """

    name: str
    loss_type: str
    phase: str
    weight: float = 1.0
    weight_schedule: T.Optional[WeightSchedule] = None
    roles: T.Mapping[str, RoleBinding] = dataclasses.field(default_factory=dict)
    judge: T.Optional[str] = None
    params: T.Mapping[str, T.Any] = dataclasses.field(default_factory=dict)

    @property
    def meta(self) -> LossMeta:
        """Static declaration for this loss's type."""
        return LOSS_META[self.loss_type]

    @property
    def log_prefix(self) -> str:
        """Metric namespace: ``{phase}/{name}``.

        Phase-qualified so two phases may each declare a loss with the same name
        without their metrics colliding -- and so a metric always says which
        optimizer it belongs to.
        """
        return f"{self.phase}/{self.name}"

    def weight_at(self, train_iter: int) -> float:
        """Effective multiplier at ``train_iter``."""
        if self.weight_schedule is not None:
            return self.weight_schedule.weight_at(train_iter)
        return self.weight


@dataclasses.dataclass(frozen=True)
class SamplerSpec:
    """One validation sampling protocol, declared independently of training.

    Decoupling this from the training recipe is the point: in ``LiToDiTTrainer``,
    ``valid/fid`` is a 100-step ODE in ``af`` mode but a 1-step sample in ``fd``
    mode, so the numbers are not comparable across recipes. Here every run reports
    the same named metrics.

    Attributes:
        name: Metric suffix, e.g. ``valid/fid_<name>``.
        generator / engine / method / cfg_scale: Sampling recipe.
        steps: Number of integrator steps, as ``RolloutSpec.num_steps``. Must be >= 1.
        use_ema: Sample the EMA copy; defaults to ``true`` (the shipped model).
        every_n_val:
            Run only every n-th validation epoch. Lets an expensive 100-step
            sampler coexist with a cheap 1-step one.
    """

    name: str
    generator: str
    engine: str = "fm"
    method: str = "euler"
    steps: int = 1
    use_ema: bool = True
    cfg_scale: float = 1.0
    every_n_val: int = 1
    view_indices: T.Optional[T.Tuple[int, ...]] = None
    init_coord_src: str = "voxel_decoder"

    @property
    def rollout_name(self) -> str:
        """Name of the (derived, never config-declared) rollout this sampler uses.

        Prefixed so it cannot collide with a ``rollouts:`` entry, and so a stray
        reference to it from a loss is obviously wrong.
        """
        return f"__sampler__{self.name}"

    def to_rollout_spec(self) -> "RolloutSpec":
        """The equivalent grad-free ``RolloutSpec``.

        Lets validation sampling go through exactly the same rollout / decode / render
        providers as training instead of a parallel implementation — so the engine
        dispatch, the fp32 accumulation discipline, and the memoization are shared
        rather than duplicated and drifting.

        Returns:
            A ``RolloutSpec`` with ``with_grad=False``.
        """
        return RolloutSpec(
            name=self.rollout_name,
            generator=self.generator,
            engine=self.engine,
            num_steps=self.steps,
            method=self.method,
            with_grad=False,
            grad_method="none",
            use_ema=self.use_ema,
            cfg_scale=self.cfg_scale,
        )

    def is_active(self, num_validations_done: int) -> bool:
        """Whether this sampler runs at this validation epoch.

        Args:
            num_validations_done: Completed validation epochs.

        Returns:
            True on every ``every_n_val``-th epoch, counting from the first.
        """
        return num_validations_done % self.every_n_val == 0


@dataclasses.dataclass(frozen=True)
class TrainingSpec:
    """The fully validated training declaration.

    Attributes:
        generators / discriminators / rollouts: name -> spec.
        buffers:
            name -> ``BufferSpec``: replay pools of past rollout samples, written by a
            rollout's ``save_to_buffer`` and read by a loss role's ``buffer``.
        judges:
            name -> ``JudgeSpec``: frozen scoring models (CLIP / SigLIP / preference
            models), constructed once per RECIPE and shared by every loss naming them.
        cameras:
            name -> ``CameraSpec``: recipes for SYNTHESIZING poses, so a judge can score a
            different novel viewpoint every iteration rather than the fixed set the
            dataloader delivers. Named by a loss's ``cameras``.
        phases: ORDERED; index is execution order within an iteration.
        losses: All loss terms across all phases.
        valid_samplers: Validation protocols.
        main_generator:
            The generator that owns the "primary" weights: used for the
            ``velocity_estimator`` property alias and, critically, as the prefix
            target when remapping a bare ``LiToDiTTrainer`` state dict on
            finetune. Auto-derived when exactly one generator is trainable.
        unassigned_ok:
            Module paths whose trainable parameters are deliberately owned by no
            optimizer, exempting them from the assignment-completeness check.
            Should be empty in practice; present so an intentional exception is
            explicit rather than silent.
        tracked_phase:
            Name of the phase whose ``optimizer.step()`` advances Lightning's
            ``global_step``; every other phase steps "uncounted".

            Under manual optimization Lightning increments ``global_step`` once per
            ``optimizer.step()`` ACROSS ALL PHASES, so an N-phase run advances it ~Nx
            per iteration. That number is the x-axis of checkpoint filenames, the
            period of ``every_n_train_steps``, and the budget for ``max_steps`` -- none
            of which can be pointed anywhere else -- so it silently means something
            different in every recipe. Counting exactly one phase makes it one per
            iteration again, matching ``train_iter``.

            Auto-derived when exactly one phase steps on every iteration; must be
            explicit otherwise, because picking the wrong one under-counts (a phase
            with ``first_iter: 1000`` contributes nothing for the first 1000
            iterations, so ``global_step`` would stall there).
    """

    generators: T.Mapping[str, GeneratorSpec]
    discriminators: T.Mapping[str, DiscriminatorSpec]
    rollouts: T.Mapping[str, RolloutSpec]
    phases: T.Tuple[PhaseSpec, ...]
    losses: T.Tuple[LossSpec, ...]
    valid_samplers: T.Tuple[SamplerSpec, ...]
    main_generator: str
    tracked_phase: str
    buffers: T.Mapping[str, BufferSpec] = dataclasses.field(default_factory=dict)
    judges: T.Mapping[str, JudgeSpec] = dataclasses.field(default_factory=dict)
    cameras: T.Mapping[str, CameraSpec] = dataclasses.field(default_factory=dict)
    unassigned_ok: T.Tuple[str, ...] = ()

    # -- lookups ---------------------------------------------------------
    def phase(self, name: str) -> PhaseSpec:
        """Phase spec by name."""
        for p in self.phases:
            if p.name == name:
                return p
        raise SpecError(f"unknown phase {name!r}")

    def phase_index(self, name: str) -> int:
        """Execution index of a phase (0 == runs first)."""
        for i, p in enumerate(self.phases):
            if p.name == name:
                return i
        raise SpecError(f"unknown phase {name!r}")

    def losses_for_phase(self, name: str) -> T.Tuple[LossSpec, ...]:
        """All losses tagged to a phase, in declaration order."""
        return tuple(loss for loss in self.losses if loss.phase == name)

    def rollout_for_role(self, loss: LossSpec, role: str) -> T.Optional[RolloutSpec]:
        """The rollout bound to one role of one loss, or None to use the module directly.

        Per-ROLE rather than per-loss, which is what lets one loss roll out two modules
        at different step counts. There is no phase-level default to fall back to: a
        phase-wide default meant the binding was invisible at the loss, and the
        validators that tried to resolve it silently gave up when it was absent.

        Args:
            loss: The loss whose binding to read.
            role: Role name; must be one this loss declares.

        Returns:
            The ``RolloutSpec``, or None.
        """
        name = loss.roles[role].rollout
        return self.rollouts[name] if name is not None else None


# ---------------------------------------------------------------------------
# Resolution / validation
# ---------------------------------------------------------------------------


def _as_plain(obj: T.Any) -> T.Any:
    """Recursively convert OmegaConf containers to plain dict / list.

    ``resolve_training_spec`` is called with whatever ``scripts/train.py`` loaded,
    which is an ``omegaconf.DictConfig``. Converting up front means the rest of
    this module (and the frozen dataclasses it builds) never holds a live
    OmegaConf node, so interpolations are resolved exactly once and the spec is
    safe to deep-copy, pickle, and compare.

    Args:
        obj: Any config value.

    Returns:
        The same structure with plain ``dict`` / ``list`` containers.
    """
    # Imported lazily and defensively: this module must stay importable in a bare
    # environment (the unit tests pass plain dicts).
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf

        if isinstance(obj, (DictConfig, ListConfig)):
            return OmegaConf.to_container(obj, resolve=True)
    except ImportError:
        pass

    if isinstance(obj, dict):
        return {k: _as_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_as_plain(v) for v in obj]
    return obj


def _require_keys(
    raw: T.Mapping[str, T.Any],
    allowed: T.Iterable[str],
    where: str,
):
    """Reject unknown keys so a typo is a startup error, not a silent no-op.

    Args:
        raw: The config block to check.
        allowed: Permitted key names.
        where: Human-readable location for the error message.

    Raises:
        SpecError: If ``raw`` contains a key outside ``allowed``.
    """
    allowed = set(allowed)
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise SpecError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def _parse_generators(raw: T.Mapping[str, T.Any]) -> T.Dict[str, GeneratorSpec]:
    """Build ``GeneratorSpec``s and validate each in isolation.


    Args:
        raw: The ``generators`` config block.

    Returns:
        name -> GeneratorSpec.

    Raises:
        SpecError: On unknown keys, a missing config source, or unsafe overrides.
    """
    allowed = {
        "trainable",
        "init_from",
        "config",
        "config_overrides",
        "cond_view_indices",
        "cond_width_px",
        "cond_height_px",
        "cond_resize_antialias",
        "freeze_submodules",
        "allow_unsafe_overrides",
        "ema",
    }
    ema_allowed = {
        "replace_live_weights",
        "update",
        "keep",
        "start_iter",
        "update_when_phases",
        "decay",
        "decay_target",
    }
    out: T.Dict[str, GeneratorSpec] = {}
    for name, block in raw.items():
        block = block or {}
        _require_keys(block, allowed, f"generators.{name}")

        init_from = block.get("init_from", None)
        config = block.get("config", None)
        if init_from is None and config is None:
            raise SpecError(
                f"generators.{name}: needs `init_from` (config + weights from a checkpoint) "
                f"or `config` (explicit, random init). Got neither."
            )

        overrides = dict(block.get("config_overrides", {}) or {})
        allow_unsafe = bool(block.get("allow_unsafe_overrides", False))
        if not allow_unsafe:
            unsafe = sorted(set(overrides.keys()) - SAFE_OVERRIDE_KEYS)
            if unsafe:
                raise SpecError(
                    f"generators.{name}.config_overrides: {unsafe} can change parameter shapes or "
                    f"latent semantics, so they are not safe to apply on top of `init_from` weights. "
                    f"Note `latent_mean` / `latent_std` / `pretrained_model_checkpoint_url` fail "
                    f"SILENTLY (shapes still match). Set `allow_unsafe_overrides: true` if you "
                    f"really mean it."
                )
            if init_from is not None and config is not None:
                raise SpecError(
                    f"generators.{name}: giving both `config` and `init_from` means the explicit "
                    f"config wins and the checkpoint weights are loaded non-strictly. Set "
                    f"`allow_unsafe_overrides: true` to confirm."
                )

        ema_raw = block.get("ema", None) or {}
        _require_keys(ema_raw, ema_allowed, f"generators.{name}.ema")
        phases_raw = ema_raw.get("update_when_phases", None)
        ema = EmaSpec(
            replace_live_weights=bool(ema_raw.get("replace_live_weights", False)),
            update=bool(ema_raw.get("update", True)),
            keep=bool(ema_raw.get("keep", True)),
            start_iter=int(ema_raw.get("start_iter", 0)),
            update_when_phases=(tuple(str(x) for x in phases_raw) if phases_raw is not None else None),
            decay=(float(ema_raw["decay"]) if ema_raw.get("decay", None) is not None else None),
            decay_target=(float(ema_raw["decay_target"]) if ema_raw.get("decay_target", None) is not None else None),
        )

        indices = block.get("cond_view_indices", None)
        antialias = block.get("cond_resize_antialias", None)
        out[name] = GeneratorSpec(
            name=name,
            trainable=bool(block.get("trainable", True)),
            init_from=init_from,
            config=config,
            config_overrides=overrides,
            cond_view_indices=tuple(int(i) for i in indices) if indices is not None else None,
            cond_width_px=_parse_cond_px(block.get("cond_width_px", None), f"generators.{name}.cond_width_px"),
            cond_height_px=_parse_cond_px(block.get("cond_height_px", None), f"generators.{name}.cond_height_px"),
            cond_resize_antialias=bool(antialias) if antialias is not None else None,
            freeze_submodules=tuple(block.get("freeze_submodules", ()) or ()),
            allow_unsafe_overrides=allow_unsafe,
            ema=ema,
        )
    if not out:
        raise SpecError("at least one entry in `generators` is required")
    _validate_cond_resolution(out)
    return out


def _parse_cond_px(value: T.Any, loc: str) -> T.Optional[T.Union[int, T.Tuple[int, ...]]]:
    """Normalize a ``cond_width_px`` / ``cond_height_px`` entry.

    Args:
        value: None (inherit), an int, or a list of ints to sample from per iteration.
        loc: Config path, for error messages.

    Returns:
        None, an int, or a tuple of ints.

    Raises:
        SpecError: On a non-positive size or a non-int entry.
    """
    if value is None:
        return None
    if isinstance(value, bool):  # bool is an int subclass; a bool here is a mistake
        raise SpecError(f"{loc}: expected an int or a list of ints, got {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise SpecError(f"{loc}: must be positive, got {value}")
        return value
    try:
        out = tuple(int(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"{loc}: expected an int or a list of ints, got {value!r}") from exc
    if not out:
        raise SpecError(f"{loc}: an empty list means nothing; use null to inherit")
    if any(v <= 0 for v in out):
        raise SpecError(f"{loc}: every entry must be positive, got {list(out)}")
    return out


def _validate_cond_resolution(generators: T.Mapping[str, GeneratorSpec]):
    """Check the width/height declarations are usable as a pair.

    ``SpatialDinov2`` asserts ``len(width_px) == len(height_px)`` at forward time, one
    encoder forward into training. Checking here turns that into a startup error, and
    also catches declaring only one of the two -- which silently pairs an explicit
    width against whatever height the checkpoint carried.

    Args:
        generators: All parsed generator specs.

    Raises:
        SpecError: On a width/height pair that cannot be zipped, or a half-declaration.
    """
    for name, gspec in generators.items():
        width, height = gspec.cond_width_px, gspec.cond_height_px
        if (width is None) != (height is None):
            raise SpecError(
                f"generators.{name}: set both `cond_width_px` and `cond_height_px`, or neither. "
                f"Got width={width!r}, height={height!r} -- declaring one leaves the other at "
                f"whatever the checkpoint's config carried, which is not what naming a resolution "
                f"is meant to express."
            )
        if isinstance(width, tuple) != isinstance(height, tuple):
            raise SpecError(
                f"generators.{name}: `cond_width_px` and `cond_height_px` must both be scalars or "
                f"both be lists, got width={width!r}, height={height!r}"
            )
        if isinstance(width, tuple) and len(width) != len(height):
            raise SpecError(
                f"generators.{name}: `cond_width_px` has {len(width)} entries but `cond_height_px` "
                f"has {len(height)}. They are zipped index-wise into (h, w) choices."
            )


def _parse_discriminators(raw: T.Mapping[str, T.Any]) -> T.Dict[str, DiscriminatorSpec]:
    """Build ``DiscriminatorSpec``s.

    Args:
        raw: The ``discriminators`` config block (may be empty).

    Returns:
        name -> DiscriminatorSpec.
    """
    allowed = {"trunk_from", "num_blocks", "freeze_trunk", "freeze_trunk_during_warmup"}
    out: T.Dict[str, DiscriminatorSpec] = {}
    for name, block in raw.items():
        block = block or {}
        _require_keys(block, allowed, f"discriminators.{name}")
        trunk_from = block.get("trunk_from", None) or {}
        _require_keys(trunk_from, {"generator", "source"}, f"discriminators.{name}.trunk_from")
        if "generator" not in trunk_from:
            raise SpecError(f"discriminators.{name}.trunk_from: `generator` is required")
        source = trunk_from.get("source", "ema")
        if source not in {"ema", "live"}:
            raise SpecError(f"discriminators.{name}.trunk_from.source: expected 'ema' or 'live', got {source!r}")
        out[name] = DiscriminatorSpec(
            name=name,
            trunk_from_generator=trunk_from["generator"],
            trunk_from_source=source,
            num_blocks=int(block.get("num_blocks", 2)),
            freeze_trunk=bool(block.get("freeze_trunk", False)),
            freeze_trunk_during_warmup=bool(block.get("freeze_trunk_during_warmup", True)),
        )
    return out


#: Engines a rollout may request, and whether each can build an autograd graph.
#: ``imf_inst`` has no differentiable entry point in ``LiToDiTTrainer`` today
#: (``imf_instantaneous_sampling`` calls a ``@torch.no_grad`` helper internally),
#: so requesting ``with_grad`` on it is a startup error rather than a silent
#: gradient-free rollout.
_ENGINE_SUPPORTS_GRAD: T.Dict[str, bool] = {"fm": True, "imf": True, "imf_inst": False}

#: ``grad_method`` values each engine's differentiable sampler accepts.
#:
#: ``imf`` deliberately excludes ``"ode_adjoint"``: the continuous adjoint assumes
#: ``dx/dt = f(t, x)``, whereas the imf u-head returns the MEAN velocity over the
#: interval ``[t_start, t_end]``. Mean flow is not an ODE in that sense, so there is
#: nothing for a continuous reverse-solve to integrate backwards.
#:
#: ``imf_inst`` is empty because it has no differentiable sampler at all.
_ENGINE_GRAD_METHODS: T.Dict[str, T.FrozenSet[str]] = {
    "fm": frozenset({"unrolled", "per_step_grad_ckpt", "ode_adjoint"}),
    "imf": frozenset({"unrolled", "per_step_grad_ckpt"}),
    "imf_inst": frozenset(),
}

#: The sentinel a grad-free rollout carries; see ``SamplerSpec.to_rollout_spec``.
_NO_GRAD_METHOD = "none"

#: Every spelling that parses. Checked regardless of ``with_grad`` so a typo is caught
#: even where the value is inert, while a real-but-inert value (say
#: ``per_step_grad_ckpt`` on a ``with_grad: false`` rollout) stays legal -- checkpointing
#: only does anything when there is a backward to trade compute against.
_ALL_GRAD_METHODS: T.FrozenSet[str] = frozenset().union(*_ENGINE_GRAD_METHODS.values()) | {_NO_GRAD_METHOD}

#: Legal ``grad_weight_func`` spellings; see ``RolloutSpec.grad_weight_func``.
#:
#: The two closed forms are named rather than parameterized (no ``"t^k"`` plus a power knob)
#: because ``piecewise_linear`` already expresses anything else exactly -- a general power form
#: would buy nothing and add a second way to say the same thing.
#:
#: Duplicated from ``lito_dit_trainer.GRAD_WEIGHT_FUNCS`` on purpose: this module is torch-free
#: (it is imported to validate a config with no model built), and the resolver that consumes
#: these needs ``torch.linspace``. The resolver raises on an unrecognized name rather than
#: weighting by 1, so a drift between the two surfaces as an error, not as a silent default.
_GRAD_WEIGHT_FUNCS: T.FrozenSet[str] = frozenset({"t", "t^2", "piecewise_constant", "piecewise_linear"})

#: The subset of ``_GRAD_WEIGHT_FUNCS`` that reads ``grad_weight_at_t``.
_GRAD_WEIGHT_TABLE_FUNCS: T.FrozenSet[str] = frozenset({"piecewise_constant", "piecewise_linear"})


def _parse_grad_weights(
    block: T.Mapping[str, T.Any],
    where: str,
    with_grad: bool,
    grad_method: str,
) -> T.Dict[str, T.Any]:
    """Validate and normalize one rollout's ``grad_weight_func`` / ``grad_weight_at_t`` pair.

    Split out of ``_parse_rollouts`` because it is the longest validation there and every
    branch of it is a distinct way for a weighting to silently do nothing.

    Args:
        block: The rollout's raw config block.
        where: ``"rollouts.<name>"``, for error messages.
        with_grad: Whether this rollout builds a graph.
        grad_method: Already-validated grad method.

    Returns:
        dict with:
            ``grad_weight_func``: The validated name, or None.
            ``grad_weight_at_t``: ``((t, w), ...)`` or None. A tuple, not a list, because
                ``RolloutSpec`` is a frozen dataclass and therefore hashable.

    Raises:
        SpecError: On an unknown func, a func/table mismatch either way, a malformed or
            unsorted table, an out-of-range ``t``, a negative ``w``, an all-zero table, or a
            weighting on a rollout that cannot honor it.
    """
    func = block.get("grad_weight_func", None)
    raw_table = block.get("grad_weight_at_t", None)

    if func is None:
        if raw_table is not None:
            raise SpecError(
                f"{where}.grad_weight_at_t is set but `grad_weight_func` is not, so the table would be "
                f"read by nothing. Set `grad_weight_func: piecewise_constant` (or piecewise_linear), or "
                f"drop the table."
            )
        return dict(grad_weight_func=None, grad_weight_at_t=None)

    if func not in _GRAD_WEIGHT_FUNCS:
        raise SpecError(f"{where}.grad_weight_func: expected one of {sorted(_GRAD_WEIGHT_FUNCS)} or null, got {func!r}")
    if not with_grad:
        raise SpecError(
            f"{where}.grad_weight_func={func!r} on a rollout with `with_grad: false`. There is no "
            f"backward to weight, so this would silently do nothing. Drop it, or set "
            f"`with_grad: true`."
        )
    if grad_method == "ode_adjoint":
        raise SpecError(
            f"{where}.grad_weight_func={func!r} with `grad_method: 'ode_adjoint'`. Per-step weights "
            f"attach to per-step velocity evaluations, and the continuous adjoint re-solves the whole "
            f"trajectory instead -- the same reason `backprop_from_t` and `grad_probe` are unsupported "
            f"there. Use 'unrolled' or 'per_step_grad_ckpt'."
        )

    if func not in _GRAD_WEIGHT_TABLE_FUNCS:
        if raw_table is not None:
            raise SpecError(
                f"{where}.grad_weight_at_t is set with `grad_weight_func: {func!r}`, which is a closed "
                f"form and reads no table -- so the table would be silently ignored. Drop one of them."
            )
        return dict(grad_weight_func=func, grad_weight_at_t=None)

    if raw_table is None:
        raise SpecError(
            f"{where}.grad_weight_func={func!r} requires `grad_weight_at_t: [[t, w], ...]`; there is no "
            f"default table, because any default would be a guess at the shape of a measured curve."
        )

    table: T.List[T.Tuple[float, float]] = []
    for i, row in enumerate(raw_table):
        if len(row) != 2:
            raise SpecError(
                f"{where}.grad_weight_at_t[{i}]: expected a [t, w] pair, got {list(row)!r} ({len(row)} entries)"
            )
        table.append((float(row[0]), float(row[1])))

    if table[0][0] != 0.0:
        raise SpecError(
            f"{where}.grad_weight_at_t[0] must start at t=0.0, got t={table[0][0]}. The first breakpoint "
            f"defines w below every later one, so without it w is undefined on part of the grid."
        )
    for i, (t, w) in enumerate(table):
        if not 0.0 <= t < 1.0:
            raise SpecError(
                f"{where}.grad_weight_at_t[{i}]: t must be in [0, 1), got {t}. It is an ODE time "
                f"(0 = noise, 1 = data), and a breakpoint at t >= 1 would apply to no step -- the final "
                f"step's t_end is exactly 1.0 and a breakpoint takes effect AT its own t."
            )
        if w < 0.0:
            raise SpecError(
                f"{where}.grad_weight_at_t[{i}]: w must be >= 0, got {w}. A negative weight would ascend "
                f"this step's own contribution to the loss."
            )
        if i > 0 and t <= table[i - 1][0]:
            raise SpecError(
                f"{where}.grad_weight_at_t: t must be strictly increasing, got {table[i - 1][0]} then {t} at index {i}."
            )
    if all(w == 0.0 for _, w in table):
        raise SpecError(
            f"{where}.grad_weight_at_t is zero everywhere, so no integrator step would contribute any "
            f"gradient and this rollout would train nothing. Use `with_grad: false` if that is the "
            f"intent."
        )

    return dict(grad_weight_func=func, grad_weight_at_t=tuple(table))


def _parse_rollouts(raw: T.Mapping[str, T.Any]) -> T.Dict[str, RolloutSpec]:
    """Build ``RolloutSpec``s and validate engine / grad-method combinations.

    Args:
        raw: The ``rollouts`` config block (may be empty).

    Returns:
        name -> RolloutSpec.

    Raises:
        SpecError: On an unknown engine, an impossible grad request, or an
            inconsistent ``num_steps_min/max`` pair.
    """
    allowed = {
        "generator",
        "engine",
        "num_steps",
        "num_steps_min",
        "num_steps_max",
        "method",
        "with_grad",
        "grad_method",
        "use_ema",
        "cfg_scale",
        "ffn_use_grad_checkpointing",
        "backprop_from_t",
        "grad_weight_func",
        "grad_weight_at_t",
        "group_size",
        "record_trajectory",
        "stochastic",
        "save_to_buffer",
        "num_cond_views",
        "prob_drop_cond_camera",
    }
    out: T.Dict[str, RolloutSpec] = {}
    for name, block in raw.items():
        block = block or {}
        _require_keys(block, allowed, f"rollouts.{name}")
        if "generator" not in block:
            raise SpecError(f"rollouts.{name}: `generator` is required")

        engine = block.get("engine", "fm")
        if engine not in _ENGINE_SUPPORTS_GRAD:
            raise SpecError(f"rollouts.{name}.engine: expected one of {sorted(_ENGINE_SUPPORTS_GRAD)}, got {engine!r}")

        with_grad = bool(block.get("with_grad", True))
        if with_grad and not _ENGINE_SUPPORTS_GRAD[engine]:
            raise SpecError(
                f"rollouts.{name}: engine {engine!r} has no differentiable sampler, so "
                f"`with_grad: true` cannot be honored. Use engine 'imf' or 'fm'."
            )

        grad_method = block.get("grad_method", "per_step_grad_ckpt" if with_grad else _NO_GRAD_METHOD)
        # Two separate checks. First: is it a value we recognize at all? Applied even
        # when `with_grad` is False, so `grad_method: per_step_grad_chpt` is a startup
        # error rather than a silently inert typo.
        if grad_method not in _ALL_GRAD_METHODS:
            raise SpecError(
                f"rollouts.{name}.grad_method: expected one of {sorted(_ALL_GRAD_METHODS)}, got {grad_method!r}"
            )
        # Second: can THIS engine actually do it? Only meaningful under `with_grad`,
        # since without a backward every strategy is inert (which is why an inert
        # `per_step_grad_ckpt` on a grad-free rollout is left alone rather than
        # rejected). `_NO_GRAD_METHOD` is in no engine's set, so `with_grad: true`
        # paired with `grad_method: none` is caught here too.
        if with_grad and grad_method not in _ENGINE_GRAD_METHODS[engine]:
            raise SpecError(
                f"rollouts.{name}.grad_method: engine {engine!r} accepts "
                f"{sorted(_ENGINE_GRAD_METHODS[engine])} when `with_grad: true`, got {grad_method!r}"
            )

        smin = block.get("num_steps_min", None)
        smax = block.get("num_steps_max", None)
        if (smin is None) != (smax is None):
            raise SpecError(f"rollouts.{name}: set both `num_steps_min` and `num_steps_max`, or neither")
        if smin is not None and int(smin) > int(smax):
            raise SpecError(f"rollouts.{name}: num_steps_min ({smin}) > num_steps_max ({smax})")

        # `num_steps` counts integrator steps, so the only invalid value is < 1 -- which
        # would sample nothing and hand back the initial noise. That failure is silent:
        # shapes are right, the render succeeds, FID is computed on noise.
        lowest = int(smin) if smin is not None else int(block.get("num_steps", 1))
        if lowest < 1:
            raise SpecError(
                f"rollouts.{name}: num_steps must be >= 1, got {lowest}. It is a count of integrator "
                f"steps, so 0 would take none and return the initial noise unchanged -- and nothing "
                f"downstream would report it."
            )

        method = block.get("method", "euler")
        if method not in {"euler", "heun"}:
            raise SpecError(f"rollouts.{name}.method: expected 'euler' or 'heun', got {method!r}")

        if bool(block.get("use_ema", False)) and with_grad:
            raise SpecError(
                f"rollouts.{name}: `use_ema: true` with `with_grad: true` is contradictory. The EMA copy "
                f"is frozen (requires_grad=False) and is written only by ModelEmaV2.update, so a rollout "
                f"through it carries no gradient to anything trainable."
            )

        if bool(block.get("stochastic", False)):
            raise SpecError(
                f"rollouts.{name}.stochastic: not implemented yet. It exists on RolloutSpec so "
                f"RL families (which need a tractable per-step log-prob) can be added without "
                f"changing any existing signature."
            )

        group_size = int(block.get("group_size", 1))
        save_to_buffer = block.get("save_to_buffer", None)
        if save_to_buffer is not None and group_size > 1:
            raise SpecError(
                f"rollouts.{name}: `save_to_buffer` requires `group_size: 1`, got {group_size}. A grouped "
                f"rollout returns (b*g) samples against (b) conditioning views, and a buffer entry pairs "
                f"one sample with the views that produced it -- there is no consistent way to store that."
            )

        prob_drop = float(block.get("prob_drop_cond_camera", 0.0))
        if not 0.0 <= prob_drop <= 1.0:
            raise SpecError(f"rollouts.{name}.prob_drop_cond_camera must be in [0, 1], got {prob_drop}")

        backprop_from_t = block.get("backprop_from_t", None)
        if backprop_from_t is not None:
            backprop_from_t = float(backprop_from_t)
            if not 0.0 <= backprop_from_t < 1.0:
                raise SpecError(
                    f"rollouts.{name}.backprop_from_t must be in [0, 1), got {backprop_from_t}. It is an "
                    f"ODE TIME (0 = noise, 1 = data), and it must be < 1 so at least the final integrator "
                    f"step still carries gradient. Omit it for full backprop."
                )
            if not with_grad:
                raise SpecError(
                    f"rollouts.{name}.backprop_from_t={backprop_from_t} on a rollout with "
                    f"`with_grad: false`. There is no backward to truncate, so this would silently do "
                    f"nothing. Drop it, or set `with_grad: true`."
                )
            if grad_method == "ode_adjoint":
                raise SpecError(
                    f"rollouts.{name}.backprop_from_t={backprop_from_t} with "
                    f"`grad_method: 'ode_adjoint'`. The continuous adjoint re-solves the whole "
                    f"trajectory in backward rather than stepping through retained states, so it has no "
                    f"per-step boundary to truncate at -- the same reason `grad_probe` is unsupported "
                    f"there. Use 'unrolled' or 'per_step_grad_ckpt'."
                )

        rollout_views = block.get("num_cond_views", None)
        if rollout_views is not None and int(rollout_views) < 1:
            raise SpecError(
                f"rollouts.{name}.num_cond_views must be >= 1, got {rollout_views}. It counts views to "
                f"condition on; omit it to use whatever the generator would."
            )

        # Deliberately NOT rejected alongside `backprop_from_t`: the two compose. That knob
        # buys memory and compute (a truncated step retains no activations and is never
        # recomputed), this one buys conditioning, and `resolve_step_grad_weights` unions
        # their boundaries so only one number is ever reported.
        grad_weights = _parse_grad_weights(
            block=block,
            where=f"rollouts.{name}",
            with_grad=with_grad,
            grad_method=grad_method,
        )

        out[name] = RolloutSpec(
            name=name,
            generator=block["generator"],
            engine=engine,
            num_steps=int(block.get("num_steps", 1)),
            num_steps_min=int(smin) if smin is not None else None,
            num_steps_max=int(smax) if smax is not None else None,
            method=method,
            with_grad=with_grad,
            grad_method=grad_method,
            use_ema=bool(block.get("use_ema", False)),
            cfg_scale=float(block.get("cfg_scale", 1.0)),
            ffn_use_grad_checkpointing=block.get("ffn_use_grad_checkpointing", False),
            backprop_from_t=backprop_from_t,
            grad_weight_func=grad_weights["grad_weight_func"],
            grad_weight_at_t=grad_weights["grad_weight_at_t"],
            group_size=group_size,
            record_trajectory=bool(block.get("record_trajectory", False)),
            stochastic=False,
            save_to_buffer=save_to_buffer,
            num_cond_views=int(rollout_views) if rollout_views is not None else None,
            prob_drop_cond_camera=prob_drop,
        )
    return out


def _parse_buffers(raw: T.Mapping[str, T.Any]) -> T.Dict[str, BufferSpec]:
    """Build ``BufferSpec``s from the ``buffers`` block.

    Args:
        raw: The ``buffers`` config block (may be empty).

    Returns:
        name -> BufferSpec.

    Raises:
        SpecError: On an unknown key, a non-positive capacity, or a bad ``split``.
    """
    allowed = {"capacity", "min_size", "split", "clear_every_epoch"}
    out: T.Dict[str, BufferSpec] = {}
    for name, block in raw.items():
        block = block or {}
        _require_keys(block, allowed, f"buffers.{name}")
        # `capacity:` with no value parses as None, which is a plausible YAML slip and
        # would otherwise surface as a TypeError from int(None) rather than as this.
        if block.get("capacity", None) is None:
            raise SpecError(f"buffers.{name}: `capacity` is required (in SAMPLES, not batches)")

        capacity = int(block["capacity"])
        if capacity < 1:
            raise SpecError(f"buffers.{name}.capacity must be >= 1, got {capacity}")

        min_size = int(block.get("min_size", 1))
        if min_size < 1:
            raise SpecError(
                f"buffers.{name}.min_size must be >= 1, got {min_size}. It counts rows the pool must hold "
                f"before it serves; 1 means serve as soon as there is something."
            )
        if min_size > capacity:
            raise SpecError(
                f"buffers.{name}.min_size ({min_size}) exceeds capacity ({capacity}), so the pool can never "
                f"reach it and every read would silently fall back to its rollout forever. Lower min_size or "
                f"raise capacity."
            )

        split = str(block.get("split", "train"))
        if split not in ("train", "valid", "both"):
            raise SpecError(f"buffers.{name}.split: expected 'train', 'valid' or 'both', got {split!r}")

        clear_every_epoch = bool(block.get("clear_every_epoch", False))
        if clear_every_epoch and split == "train":
            raise SpecError(
                f"buffers.{name}: `clear_every_epoch` only affects a validation instance, but `split` is "
                f"'train'. An iterable-dataset run has no train-epoch boundary to clear on, so this would "
                f"silently do nothing. Use `split: 'valid'` or `split: 'both'`, or drop the key."
            )

        out[name] = BufferSpec(
            name=name,
            capacity=capacity,
            min_size=min_size,
            split=split,
            clear_every_epoch=clear_every_epoch,
        )
    return out


def _parse_judges(raw: T.Mapping[str, T.Any]) -> T.Dict[str, JudgeSpec]:
    """Build ``JudgeSpec``s from the ``judges`` block.

    Only the REFERENCE is validated here -- that a judge names something instantiable. Its
    ``params`` are the judge class's own business and are checked in its ``__init__``, where the
    message can name the offending argument; re-declaring them here would mean this torch-free
    module tracking every judge's signature.

    Args:
        raw: The ``judges`` config block (may be empty).

    Returns:
        name -> JudgeSpec.

    Raises:
        SpecError: On an unknown key or a missing / empty ``target``.
    """
    allowed = {"target", "params"}
    out: T.Dict[str, JudgeSpec] = {}
    for name, block in raw.items():
        block = block or {}
        _require_keys(block, allowed, f"judges.{name}")
        # `target:` with no value parses as None, which is a plausible YAML slip and would
        # otherwise surface from deep inside `instantiate_from_config`.
        if not block.get("target", None):
            raise SpecError(
                f"judges.{name}: `target` is required, e.g. `lito.models.clip_similarity_loss.CLIPSimilarityLoss`"
            )
        params = _as_plain(block.get("params", {})) or {}
        if not isinstance(params, dict):
            raise SpecError(f"judges.{name}.params: expected a mapping, got {type(params).__name__}")
        out[name] = JudgeSpec(name=name, config=dict(target=str(block["target"]), params=params))
    return out


def _parse_cameras(raw: T.Mapping[str, T.Any]) -> T.Dict[str, CameraSpec]:
    """Build ``CameraSpec``s from the ``cameras`` block.

    Unlike ``_parse_judges``, this DOES validate ``params`` -- per mode, against
    ``CAMERA_MODE_META[mode].param_keys``. The difference is not inconsistency: a judge's params go
    to a class whose ``__init__`` names its own bad argument, while a camera mode's params go to a
    plain builder function, so an unrecognized key here would just be dropped. And a dropped
    ``azimuth_deg_max`` is a different experiment rather than a crash, which is exactly what this
    block exists to prevent (see ``CameraSpec``).

    Args:
        raw: The ``cameras`` config block (may be empty).

    Returns:
        name -> CameraSpec, params fully defaulted from the mode.

    Raises:
        SpecError: On an unknown key, a missing / unknown ``mode``, an unknown key inside
            ``params``, or a mode whose prerequisites are not met.
    """
    allowed = {"mode", "params"}
    out: T.Dict[str, CameraSpec] = {}
    for name, block in raw.items():
        block = block or {}
        _require_keys(block, allowed, f"cameras.{name}")
        mode = block.get("mode", None)
        if not mode:
            raise SpecError(f"cameras.{name}: `mode` is required; known modes: {sorted(CAMERA_MODE_META)}")
        if mode not in CAMERA_MODE_META:
            raise SpecError(f"cameras.{name}.mode: unknown mode {mode!r}; known: {sorted(CAMERA_MODE_META)}")
        meta = CAMERA_MODE_META[mode]

        raw_params = _as_plain(block.get("params", {})) or {}
        if not isinstance(raw_params, dict):
            raise SpecError(f"cameras.{name}.params: expected a mapping, got {type(raw_params).__name__}")
        _require_keys(raw_params, set(meta.param_keys), f"cameras.{name}.params (mode={mode!r})")
        params = dict(meta.param_keys)
        params.update(raw_params)

        # NOTE `compose_in_object_coord: true` is NOT checked here. Whether the object->world
        # transform exists is a property of the DATASET MODE, which this function cannot see -- spec
        # parsing is deliberately torch-free and batch-free. `_StepContext.render_cameras` asserts it
        # on the first render, where the batch is in hand; see `CameraModeMeta` for why the old
        # per-mode `needs_object_transform` flag was the wrong shape for this.
        out[name] = CameraSpec(name=name, mode=str(mode), params=params)
    return out


def _parse_phases(raw: T.Sequence[T.Mapping[str, T.Any]]) -> T.Dict[str, T.Any]:
    """Build the ordered phases and, from their nesting, the flat loss list.

    Losses are declared INSIDE their phase, because one phase is exactly one
    optimizer and one backward on the weighted sum of its losses. The flat
    ``TrainingSpec.losses`` tuple this also returns is purely for the runtime,
    which wants to iterate losses without walking phases.

    Args:
        raw: The ``phases`` config list. Order is execution order.

    Returns:
        dict with:
            phases: Ordered ``PhaseSpec`` tuple.
            losses: Flat ``LossSpec`` tuple, in (phase order, declaration order).

    Raises:
        SpecError: On unknown keys, duplicate names, or an empty selector.
    """
    allowed = {
        "name",
        "params",
        "lr",
        "betas",
        "betas_warmup",
        "lr_warmup",
        "weight_decay",
        "grad_clip",
        "lr_scheduler_config",
        "schedule",
        "probe",
        "freeze_during_warmup",
        "losses",
    }
    sched_allowed = {"every_n_iters", "first_iter", "last_iter", "updates_per_iter"}
    probe_allowed = {"every_n_runs", "plot_every_n_runs", "loss_every_n_runs"}
    param_allowed = {"include_modules", "exclude_modules"}

    if not raw:
        raise SpecError("at least one entry in `phases` is required")

    out: T.List[PhaseSpec] = []
    all_losses: T.List[LossSpec] = []
    seen: T.Set[str] = set()
    for i, block in enumerate(raw):
        block = block or {}
        _require_keys(block, allowed, f"phases[{i}]")
        name = block.get("name", None)
        if not name:
            raise SpecError(f"phases[{i}]: `name` is required")
        if name in seen:
            raise SpecError(f"phases[{i}]: duplicate phase name {name!r}")
        seen.add(name)

        params_raw = block.get("params", None) or {}
        _require_keys(params_raw, param_allowed, f"phases[{i}].params")
        include = tuple(params_raw.get("include_modules", ()) or ())
        if not include:
            raise SpecError(
                f"phases[{i}] ({name!r}): `params.include_modules` is required and must be non-empty. "
                f"An optimizer with no parameters would silently do nothing."
            )

        sched_raw = block.get("schedule", None) or {}
        _require_keys(sched_raw, sched_allowed, f"phases[{i}].schedule")
        schedule = ScheduleSpec(
            every_n_iters=int(sched_raw.get("every_n_iters", 1)),
            first_iter=int(sched_raw.get("first_iter", 0)),
            last_iter=(int(sched_raw["last_iter"]) if sched_raw.get("last_iter", None) is not None else None),
            updates_per_iter=int(sched_raw.get("updates_per_iter", 1)),
        )
        if schedule.every_n_iters < 1:
            raise SpecError(f"phases[{i}].schedule.every_n_iters must be >= 1")
        if schedule.updates_per_iter < 1:
            raise SpecError(f"phases[{i}].schedule.updates_per_iter must be >= 1")

        probe_raw = block.get("probe", None) or {}
        _require_keys(probe_raw, probe_allowed, f"phases[{i}].probe")
        probe = ProbeSpec(
            every_n_runs=int(probe_raw.get("every_n_runs", 0)),
            plot_every_n_runs=int(probe_raw.get("plot_every_n_runs", 0)),
            loss_every_n_runs=int(probe_raw.get("loss_every_n_runs", 0)),
        )
        for field, value in dataclasses.asdict(probe).items():
            if value < 0:
                raise SpecError(
                    f"phases[{i}].probe.{field} must be >= 0 (0 disables), got {value}. It counts "
                    f"this phase's UPDATES, so the period in iterations is "
                    f"{field} * schedule.every_n_iters."
                )

        all_losses.extend(
            _parse_losses(
                raw=block.get("losses", None) or [],
                phase_name=name,
                where=f"phases[{i}] ({name!r})",
            )
        )

        betas = tuple(block.get("betas", (0.9, 0.999)))
        betas_warmup = block.get("betas_warmup", None)
        out.append(
            PhaseSpec(
                name=name,
                params=ParamSelector(
                    include_modules=include,
                    exclude_modules=tuple(params_raw.get("exclude_modules", ()) or ()),
                ),
                lr=float(block.get("lr", 1e-5)),
                betas=(float(betas[0]), float(betas[1])),
                betas_warmup=(float(betas_warmup[0]), float(betas_warmup[1])) if betas_warmup else None,
                lr_warmup=float(block["lr_warmup"]) if block.get("lr_warmup", None) is not None else None,
                weight_decay=float(block.get("weight_decay", 0.01)),
                grad_clip=(float(block["grad_clip"]) if block.get("grad_clip", None) is not None else None),
                lr_scheduler_config=block.get("lr_scheduler_config", None),
                schedule=schedule,
                probe=probe,
                freeze_during_warmup=tuple(block.get("freeze_during_warmup", ()) or ()),
            )
        )
    return dict(phases=tuple(out), losses=tuple(all_losses))


#: ``losses[]`` keys handled by the parser itself; everything else is either a
#: declared role or a ``param_keys`` entry for that loss type. Note ``phase`` is
#: absent: it comes from the nesting, so accepting it as a field would let a config
#: contradict its own structure.
_LOSS_RESERVED_KEYS: T.FrozenSet[str] = frozenset({"name", "loss_type", "weight", "weight_schedule", "judge"})


def _parse_losses(
    raw: T.Sequence[T.Mapping[str, T.Any]],
    phase_name: str,
    where: str,
) -> T.Tuple[LossSpec, ...]:
    """Build the ``LossSpec``s declared inside one phase.

    Called from ``_parse_phases``: a loss lives inside the phase whose optimizer
    updates it, so ``phase`` is supplied by the caller rather than read from the
    block. That removes the whole class of dangling-phase-reference error a flat
    ``losses:`` block needs a validator for.

    Args:
        raw: The phase's ``losses`` list.
        phase_name: Owning phase, stamped onto every produced spec.
        where: Human-readable location prefix for error messages.

    Returns:
        Loss specs in declaration order.

    Raises:
        SpecError: On an unknown loss type, a missing required role, an unknown key,
            or a duplicate loss name within this phase.
    """
    if not raw:
        raise SpecError(
            f"{where}: at least one entry in `losses` is required. A phase with no losses would build "
            f"an optimizer that never steps."
        )

    out: T.List[LossSpec] = []
    seen: T.Set[str] = set()
    for i, block in enumerate(raw):
        block = block or {}
        loc = f"{where}.losses[{i}]"

        loss_type = block.get("loss_type", None)
        if not loss_type:
            raise SpecError(f"{loc}: `loss_type` is required")
        if loss_type not in LOSS_META:
            raise SpecError(f"{loc}.loss_type: unknown loss type {loss_type!r}; known: {sorted(LOSS_META)}")
        meta = LOSS_META[loss_type]

        # Names need only be unique WITHIN a phase: metrics are logged under
        # `{phase}/{name}/...`, so two phases may each have a `img_recon`.
        name = block.get("name", loss_type)
        if name in seen:
            raise SpecError(
                f"{loc}: duplicate loss name {name!r} within phase {phase_name!r}. Give one of them an "
                f"explicit `name` so their metrics do not collide."
            )
        seen.add(name)

        allowed = set(_LOSS_RESERVED_KEYS) | {"roles"} | set(meta.param_keys)
        if "phase" in block:
            raise SpecError(
                f"{loc}: `phase` is not a loss field -- a loss is declared inside the phase that owns it, "
                f"so the nesting already says which one. Remove it."
            )
        _require_keys(block, allowed, f"{loc} (loss_type={loss_type!r})")

        # Every role this loss type declares must be bound, explicitly. There is no
        # fallback to `main_generator`: a loss operating on a model it never named is how
        # a multi-generator recipe silently trains the wrong one.
        roles_raw = _as_plain(block.get("roles", {})) or {}
        if not isinstance(roles_raw, dict):
            raise SpecError(
                f"{loc}.roles: expected a mapping of role -> {{module, ...}}, got {type(roles_raw).__name__}"
            )
        unknown = sorted(set(roles_raw) - set(meta.roles))
        if unknown:
            raise SpecError(
                f"{loc}.roles: unknown role(s) {unknown} for loss_type={loss_type!r}; declared: {sorted(meta.roles)}"
            )
        missing = sorted(set(meta.roles) - set(roles_raw))
        if missing:
            raise SpecError(f"{loc}.roles: missing role(s) {missing} for loss_type={loss_type!r}")

        roles: T.Dict[str, RoleBinding] = {}
        for rname, rblock in roles_raw.items():
            if not isinstance(rblock, dict):
                raise SpecError(f'{loc}.roles.{rname}: expected a mapping, e.g. {{module: "student"}}')
            _require_keys(
                rblock,
                {
                    "module",
                    "rollout",
                    "use_ema",
                    "buffer",
                    "prob_from_buffer",
                    "first_iter_from_buffer",
                    "buffer_draw_synced",
                },
                f"{loc}.roles.{rname}",
            )
            if "module" not in rblock:
                raise SpecError(f"{loc}.roles.{rname}: `module` is required")

            buffer = str(rblock["buffer"]) if rblock.get("buffer", None) is not None else None
            prob_from_buffer = float(rblock.get("prob_from_buffer", 0.0))
            if not 0.0 <= prob_from_buffer <= 1.0:
                raise SpecError(f"{loc}.roles.{rname}.prob_from_buffer must be in [0, 1], got {prob_from_buffer}")
            if prob_from_buffer > 0.0 and buffer is None:
                raise SpecError(
                    f"{loc}.roles.{rname}: prob_from_buffer={prob_from_buffer} but no `buffer` is named, so "
                    f"there is nothing to read from."
                )

            first_iter_from_buffer = int(rblock.get("first_iter_from_buffer", 0))
            if first_iter_from_buffer < 0:
                raise SpecError(
                    f"{loc}.roles.{rname}.first_iter_from_buffer must be >= 0, got "
                    f"{first_iter_from_buffer}. It is the iteration replay may begin; 0 means no gate."
                )
            if first_iter_from_buffer > 0 and buffer is None:
                raise SpecError(
                    f"{loc}.roles.{rname}: first_iter_from_buffer={first_iter_from_buffer} but no `buffer` is "
                    f"named, so there is nothing it could gate."
                )
            if buffer is not None and rblock.get("rollout", None) is None:
                raise SpecError(
                    f"{loc}.roles.{rname}: `buffer` requires `rollout` on the same role. A buffer can always "
                    f"come up short -- it is empty until something writes to it -- so the live rollout is the "
                    f"fallback, not an alternative."
                )

            roles[rname] = RoleBinding(
                module=str(rblock["module"]),
                rollout=(str(rblock["rollout"]) if rblock.get("rollout", None) is not None else None),
                use_ema=bool(rblock.get("use_ema", False)),
                buffer=buffer,
                prob_from_buffer=prob_from_buffer,
                first_iter_from_buffer=first_iter_from_buffer,
                buffer_draw_synced=bool(rblock.get("buffer_draw_synced", True)),
            )

        if meta.needs_rollout and not any(b.rollout is not None for b in roles.values()):
            raise SpecError(
                f"{loc} (loss_type={loss_type!r}) operates on a GENERATED sample, so at least one role must "
                f"be bound with a `rollout:`. Roles given: {sorted(roles)}"
            )

        # Required iff the loss scores with a frozen model, and rejected otherwise. The second
        # half matters as much as the first: a stray `judge:` would keep a multi-GB model
        # resident, in every frozen-module check and in every checkpoint-stripping pass, for a
        # loss that never looks at it.
        judge = str(block["judge"]) if block.get("judge", None) is not None else None
        if meta.needs_judge and judge is None:
            raise SpecError(
                f"{loc} (loss_type={loss_type!r}) scores its sample with a frozen model, so it must name one "
                f"in `judge:`. Declare it in the top-level `judges:` block first."
            )
        if judge is not None and not meta.needs_judge:
            raise SpecError(
                f"{loc}.judge: loss_type={loss_type!r} does not use a judge, so {judge!r} would be ignored. "
                f"Remove the key."
            )

        params = dict(meta.param_keys)
        params.update({k: block[k] for k in meta.param_keys if k in block})

        ws_raw = block.get("weight_schedule", None)
        if ws_raw is not None:
            _require_keys(
                ws_raw,
                {"start_iter", "end_iter", "start_weight", "end_weight"},
                f"{loc}.weight_schedule",
            )
            weight_schedule = WeightSchedule(
                start_iter=int(ws_raw["start_iter"]),
                end_iter=int(ws_raw["end_iter"]),
                start_weight=float(ws_raw["start_weight"]),
                end_weight=float(ws_raw["end_weight"]),
            )
        else:
            weight_schedule = None

        out.append(
            LossSpec(
                name=name,
                loss_type=loss_type,
                phase=phase_name,
                weight=float(block.get("weight", 1.0)),
                weight_schedule=weight_schedule,
                roles=roles,
                judge=judge,
                params=params,
            )
        )
    return tuple(out)


def _parse_samplers(raw: T.Sequence[T.Mapping[str, T.Any]]) -> T.Tuple[SamplerSpec, ...]:
    """Build ``SamplerSpec``s.

    Args:
        raw: The ``valid_samplers`` config list (may be empty).

    Returns:
        Sampler specs in declaration order.
    """
    allowed = {
        "name",
        "generator",
        "engine",
        "method",
        "steps",
        "use_ema",
        "cfg_scale",
        "every_n_val",
        "view_indices",
        "init_coord_src",
    }
    out: T.List[SamplerSpec] = []
    seen: T.Set[str] = set()
    for i, block in enumerate(raw or ()):
        block = block or {}
        _require_keys(block, allowed, f"valid_samplers[{i}]")
        for key in ("name", "generator"):
            if key not in block:
                raise SpecError(f"valid_samplers[{i}]: `{key}` is required")
        if block["name"] in seen:
            raise SpecError(f"valid_samplers[{i}]: duplicate sampler name {block['name']!r}")
        seen.add(block["name"])
        engine = block.get("engine", "fm")
        if engine not in _ENGINE_SUPPORTS_GRAD:
            raise SpecError(
                f"valid_samplers[{i}].engine: expected one of {sorted(_ENGINE_SUPPORTS_GRAD)}, got {engine!r}"
            )
        steps = int(block.get("steps", 1))
        # Same rule as rollouts. Worse here if it slipped through -- FID over pure noise
        # still produces a number, so the metric would read as merely bad rather than
        # meaningless.
        if steps < 1:
            raise SpecError(
                f"valid_samplers[{i}] ({block['name']!r}): steps must be >= 1, got {steps}. It is a count "
                f"of integrator steps, so 0 would take none and the 'sample' would be the initial noise."
            )
        out.append(
            SamplerSpec(
                name=block["name"],
                generator=block["generator"],
                engine=engine,
                method=block.get("method", "euler"),
                steps=steps,
                use_ema=bool(block.get("use_ema", True)),
                cfg_scale=float(block.get("cfg_scale", 1.0)),
                every_n_val=int(block.get("every_n_val", 1)),
                view_indices=(
                    tuple(int(v) for v in block["view_indices"])
                    if block.get("view_indices", None) is not None
                    else None
                ),
                init_coord_src=block.get("init_coord_src", "voxel_decoder"),
            )
        )
    return tuple(out)


def _validate_references(
    generators: T.Mapping[str, GeneratorSpec],
    discriminators: T.Mapping[str, DiscriminatorSpec],
    rollouts: T.Mapping[str, RolloutSpec],
    buffers: T.Mapping[str, BufferSpec],
    judges: T.Mapping[str, JudgeSpec],
    cameras: T.Mapping[str, CameraSpec],
    phases: T.Sequence[PhaseSpec],
    losses: T.Sequence[LossSpec],
    samplers: T.Sequence[SamplerSpec],
):
    """Assert every cross-reference names something declared (startup assert #1).

    Catches a typo'd name at process start instead of at iteration 5000.

    Raises:
        SpecError: On any dangling reference.
    """
    phase_names = {p.name for p in phases}

    for dspec in discriminators.values():
        if dspec.trunk_from_generator not in generators:
            raise SpecError(
                f"discriminators.{dspec.name}.trunk_from.generator: unknown generator "
                f"{dspec.trunk_from_generator!r}; declared: {sorted(generators)}"
            )

    for rspec in rollouts.values():
        if rspec.generator not in generators:
            raise SpecError(
                f"rollouts.{rspec.name}.generator: unknown generator {rspec.generator!r}; "
                f"declared: {sorted(generators)}"
            )
        if rspec.save_to_buffer is not None and rspec.save_to_buffer not in buffers:
            raise SpecError(
                f"rollouts.{rspec.name}.save_to_buffer: unknown buffer {rspec.save_to_buffer!r}; "
                f"declared: {sorted(buffers)}"
            )

    #: rollout name -> (loss name, role, read policy), for the agreement check below.
    read_policy: T.Dict[str, T.Tuple[str, str, T.Tuple[T.Any, ...]]] = {}

    for loss in losses:
        # `loss.phase` cannot dangle: it is stamped on from the nesting rather than
        # written by hand. Asserted anyway, cheaply, as an internal invariant.
        assert loss.phase in phase_names, f"internal: loss {loss.name!r} has unknown phase {loss.phase!r}"
        if loss.judge is not None and loss.judge not in judges:
            raise SpecError(f"losses[{loss.name!r}].judge: unknown judge {loss.judge!r}; declared: {sorted(judges)}")
        # Validated here rather than in the adapter so a typo costs a startup error instead of a
        # crash after the first rollout of the first step.
        reference = loss.params.get("reference", None)
        if reference is not None and reference not in ("gt", "render"):
            raise SpecError(
                f"losses[{loss.name!r}].reference: expected 'gt' (the input photograph) or 'render' (our own "
                f"render at the reference pose), got {reference!r}"
            )
        prompt_source = loss.params.get("prompt_source", None)
        if prompt_source is not None and prompt_source not in ("fixed", "sample"):
            raise SpecError(
                f"losses[{loss.name!r}].prompt_source: expected 'fixed' (one `fixed_prompt` for every "
                f"sample) or 'sample' (the sample's own caption), got {prompt_source!r}"
            )
        # `prompt_source: "sample"` is now plumbed (dataset -> rollout record -> replay buffer), so it
        # is NOT rejected here. What cannot be checked from the spec alone is whether the DATASET is
        # configured to deliver captions -- that lives in the data config, which this function never
        # sees, and is no longer checked anywhere before the first step: an uncaptioned dataset fails
        # in `_hpsv3_from_context` the first time the loss reads `rollout(...)["text"]`.
        resample_mode = loss.params.get("resample_mode", None)
        if resample_mode is not None and resample_mode not in ("bilinear", "bicubic"):
            raise SpecError(
                f"losses[{loss.name!r}].resample_mode: expected 'bicubic' (matches HPSv3's own PIL eval "
                f"path) or 'bilinear' (the vendored default), got {resample_mode!r}"
            )
        # Keyed on the PARAM, like the two checks above, so any future judge inherits it. Literals
        # rather than an import: this module has NO intra-repo imports, which is what makes
        # `resolve_training_spec` runnable before torch exists. The canonical vocabulary is mirrored
        # in `models/clip_similarity_loss.py::VIEW_REDUCTIONS`,
        # `models/hpsv3_loss.py::VIEW_REDUCTIONS` and `models/pickscore_loss.py::VIEW_REDUCTIONS`,
        # and `test_spec.py` pins the copies to each other so a divergence is a test failure rather
        # than a runtime surprise.
        #
        # There was NO check here before the rename, so a bad value fell through to a judge assert at
        # the first step -- after a 16.6 GB checkpoint download and a 20-step rollout.
        #
        # THE ALIAS MAP IS KEYED BY LOSS TYPE, and that is the load-bearing part: `"min"` stays valid
        # on the judges that reduce a per-view SCORE (where a lower value IS the worse view, so the
        # spelling is unambiguous), and is REJECTED on any judge not listed. A new judge gets no alias
        # unless someone adds it here on purpose -- and there are now TWO reasons a judge is missing
        # from the map, which the rejection message below distinguishes:
        #   * it reduces a per-view LOSS (`paired_hps` / `paired_pickscore`), where `"min"` would
        #     select the BEST view -- the trap the rename closes; or
        #   * it reduces a SCORE but is new (`clip_similarity_same_view`), so there is no pre-rename
        #     config to stay compatible with and nothing to be gained by carrying the old spelling.
        view_reduction_aliases = {
            "clip_similarity": {"min": "worst_view"},
            "hpsv3": {"min": "worst_view"},
            # New, and given the alias ON PURPOSE (the comment above says a new judge gets none
            # otherwise): this loss reduces a per-view SCORE, so it is on the same side of the
            # inversion as its two siblings and `"min"` is unambiguous here. `PairedHPSv3Loss` is the
            # one that must NOT have it.
            "pickscore": {"min": "worst_view"},
        }.get(loss.loss_type, {})
        # Which unaliased loss types reduce a per-view LOSS, so `"min"`/`"max"` would select the
        # OPPOSITE view there rather than merely being an outdated spelling. Anything else missing from
        # the alias map reduces a score and is simply new.
        reduces_a_per_view_loss = loss.loss_type in ("paired_hps", "paired_pickscore")
        view_reduction = loss.params.get("view_reduction", None)
        if view_reduction is not None and view_reduction not in ("mean", "worst_view", "best_view"):
            if view_reduction in view_reduction_aliases:
                pass  # the pre-rename spelling; the judge normalizes it
            elif view_reduction in ("min", "max") and reduces_a_per_view_loss:
                raise SpecError(
                    f"losses[{loss.name!r}] (loss_type={loss.loss_type!r}).view_reduction: "
                    f"{view_reduction!r} is REJECTED for this loss type. It reduces a per-view LOSS, "
                    f"not a score, so {view_reduction!r} would select the "
                    f"{'BEST' if view_reduction == 'min' else 'WORST'} view -- the opposite of what it "
                    f"means on `clip_similarity` / `hpsv3` / `pickscore`, where it is still accepted as a "
                    f"legacy spelling. Write 'mean', 'worst_view' or 'best_view'."
                )
            elif view_reduction in ("min", "max"):
                renamed_to = "worst_view" if view_reduction == "min" else "best_view"
                raise SpecError(
                    f"losses[{loss.name!r}] (loss_type={loss.loss_type!r}).view_reduction: "
                    f"{view_reduction!r} is not accepted on this loss type. It reduces a per-view SCORE, "
                    f"so {view_reduction!r} would mean what you expect -- but the alias exists only to "
                    f"keep PRE-RENAME configs working and this loss type is newer than the rename, so "
                    f"there are none. Write {renamed_to!r}."
                )
            else:
                raise SpecError(
                    f"losses[{loss.name!r}].view_reduction: expected 'mean', 'worst_view' or "
                    f"'best_view', got {view_reduction!r}. NOTE 'min' was RENAMED to 'worst_view': the "
                    f"judges reduce different quantities -- `clip_similarity` / `hpsv3` / `pickscore` "
                    f"reduce a per-view SCORE while `paired_hps` / `paired_pickscore` reduce a "
                    f"per-view LOSS -- so min/max meant opposite things in two losses in one phase."
                )
        # ---- WHICH VIEWS: exactly one of `view_indices` / `cameras` ------------------------------
        # Keyed on the PARAM, not the loss type, so any future loss gaining a `cameras` key inherits
        # all three checks. `img_recon` deliberately has neither key in this sense: it has
        # `view_indices` (where None legally means "the first num_cond_views") and NO `cameras`, which
        # is what stops a pixel loss from naming a synthesized pose that carries no ground truth.
        if "cameras" in loss.params:
            camera_name = loss.params["cameras"]
            has_indices = loss.params.get("view_indices", None) is not None
            if camera_name is None and not has_indices:
                raise SpecError(
                    f"losses[{loss.name!r}] (loss_type={loss.loss_type!r}): set exactly ONE of "
                    f"`view_indices` (delivered views, by index) or `cameras` (a named entry in the "
                    f"top-level `cameras` block -- SYNTHESIZED poses). Neither is set, and there is no "
                    f"default: this judge is reference-free, so unlike `clip_similarity` it has no "
                    f"second view set to take a complement of. Declared camera sets: {sorted(cameras)}"
                )
            if camera_name is not None and has_indices:
                raise SpecError(
                    f"losses[{loss.name!r}]: `view_indices`={list(loss.params['view_indices'])} AND "
                    f"`cameras`={camera_name!r} are both set, so which views to score is ambiguous. "
                    f"Synthesized poses are not a superset of delivered ones -- they carry NO ground "
                    f"truth and no `view_indices` to report -- so this cannot be resolved by preferring "
                    f"one. Remove whichever you did not mean."
                )
            if camera_name is not None and camera_name not in cameras:
                raise SpecError(
                    f"losses[{loss.name!r}].cameras: unknown camera set {camera_name!r}; declared: "
                    f"{sorted(cameras)}. Add it to the top-level `cameras` block."
                )
        elif (
            loss.loss_type in ("hpsv3", "pickscore", "paired_hps", "paired_pickscore", "clip_similarity_same_view")
            and loss.params.get("view_indices", None) is None
        ):
            # For `hpsv3` / `pickscore` this is reachable only if `cameras` is ever dropped from their
            # `param_keys`; kept so the requirement does not silently vanish with it. For the two
            # PAIRED losses and `clip_similarity_same_view` it is the LIVE path: none of the three has
            # a `cameras` key at all, because a synthesized pose carries no ground truth and therefore
            # no reference to compare against.
            raise SpecError(
                f"losses[{loss.name!r}] (loss_type={loss.loss_type!r}): `view_indices` is required. "
                f"There is no complement default -- unlike `clip_similarity`, this loss has no second "
                f"view set to partition the delivered views against."
                + (
                    " And unlike `hpsv3` it cannot take `cameras` instead: `render_cameras` carries no "
                    "ground truth, so a synthesized pose has nothing to be compared against."
                    if loss.loss_type == "paired_hps"
                    else ""
                )
                + (
                    " This loss scores each render against the ground truth AT THE SAME POSE, so name "
                    "the delivered views that have one -- and note they may legally include the "
                    "conditioning views, unlike `clip_similarity` where the two sets must be disjoint."
                    if loss.loss_type == "clip_similarity_same_view"
                    else ""
                )
            )
        # ---- RealUID's alpha / beta ---------------------------------------------------------------
        # Keyed on the PARAMS, not the loss type, so any future loss gaining them inherits the
        # checks -- the same convention the four checks above follow.
        if "alpha" in loss.params and "beta" in loss.params:
            alpha = loss.params["alpha"]
            beta = loss.params["beta"]
            for key, value in (("alpha", alpha), ("beta", beta)):
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not (0.0 < float(value) <= 1.0):
                    raise SpecError(
                        f"losses[{loss.name!r}].{key}: RealUID requires {key} in (0, 1], got {value!r}. "
                        f"0 would delete the term it weights; > 1 makes the complementary weight "
                        f"negative, which is not a loss."
                    )
            # At alpha == 1 the real-data term does not exist: `(1 - alpha)` is its weight and
            # `(1 - beta) / (1 - alpha)` its target scale, so the reference implementation skips the
            # whole term (`if alpha != 1.0`). A beta < 1 alongside it would then silently do nothing
            # but rescale the GENERATED target -- and the paper reports beta < alpha == 1 unstable
            # because of out-of-domain samples. Refuse it rather than let a config look like it
            # enabled real-data supervision.
            if float(alpha) == 1.0 and float(beta) != 1.0:
                raise SpecError(
                    f"losses[{loss.name!r}]: alpha == 1 drops the real-data term entirely, so "
                    f"beta={beta!r} would only rescale the generated-data target -- it does NOT turn "
                    f"real data on, and the paper reports beta < alpha == 1 unstable. Either set "
                    f"alpha < 1 (real data on) or beta = 1 (the FGM / dmd_fake_flow_matching baseline)."
                )
            # A POLICY, so a warning: the paper says a zero difference "means only the generator's
            # domain is considered" and that even alpha == beta < 1 has no or negative effect. But
            # alpha == beta == 1 is the documented FGM reduction and the intended baseline arm, so it
            # is exempt -- warning on it would train people to ignore the warning.
            if float(alpha) == float(beta) and float(alpha) != 1.0:
                warnings.warn(
                    f"losses[{loss.name!r}]: alpha == beta == {alpha!r}. RealUID's real-data term is "
                    f"weighted by the DIFFERENCE between them, so this considers only the generator's "
                    f"own domain -- the paper reports it as having no or negative effect. Set alpha != "
                    f"beta to actually use real data, or alpha = beta = 1 for the FGM baseline.",
                    stacklevel=2,
                )
        # ---- RealUID's reference must not be trainable-and-live -----------------------------------
        # `dmd_kl` documents this hazard and does not check it (docs §10); this loss does. The
        # estimator differentiates a distance to `f*` treating it as a function of x alone, so a
        # trainable p read LIVE lets the objective be driven down by moving the reference instead of
        # the student. `use_ema: true` is the legitimate exception -- a mean-teacher setup where p is
        # q's own EMA, which is frozen by `_setup_ema` whatever the generator's `trainable` says.
        if loss.loss_type == "realuid_distill":
            teacher = loss.roles.get("teacher", None)
            if teacher is not None and teacher.module in generators:
                gspec = generators[teacher.module]
                if gspec.trainable and not teacher.use_ema:
                    raise SpecError(
                        f"losses[{loss.name!r}].roles.teacher: generator {teacher.module!r} is "
                        f"`trainable: true` and read LIVE, so this loss could be minimized by moving "
                        f"the reference rather than the student. Set `trainable: false` on it, or bind "
                        f"the role with `use_ema: true` if you meant a mean-teacher setup."
                    )
        # ---- RealUID's two halves see different camera conditioning ------------------------------
        # The generated half is conditioned on the SAMPLE's own conditioning (which honours the
        # rollout's `prob_drop_cond_camera`) while the real half goes through the non-rollout path,
        # which `_BatchCache.cond_camera_drop` documents as dropping nothing. Both halves are
        # correctly paired with their own conditioning, so this is legal -- but it means the fake
        # model is fitted under two camera regimes at once, which is almost certainly not intended.
        # A warning, not an error: it is a modelling choice, and the shipped recipes use 0.0.
        if loss.loss_type == "realuid_fake" and float(loss.params.get("alpha", 1.0)) < 1.0:
            data = loss.roles.get("data", None)
            if data is not None and data.rollout in rollouts:
                prob_drop = rollouts[data.rollout].prob_drop_cond_camera
                if prob_drop > 0.0:
                    warnings.warn(
                        f"losses[{loss.name!r}]: rollout {data.rollout!r} has "
                        f"prob_drop_cond_camera={prob_drop}, but the REAL-data half of this loss drops "
                        f"nothing (the non-rollout conditioning path never does). The fake model would "
                        f"be fitted under two camera-conditioning regimes at once. Set it to 0.0 unless "
                        f"you mean that.",
                        stacklevel=2,
                    )
        for role, binding in loss.roles.items():
            if binding.module not in generators:
                raise SpecError(
                    f"losses[{loss.name!r}].roles.{role}.module: unknown generator {binding.module!r}; "
                    f"declared: {sorted(generators)}"
                )
            if binding.buffer is not None and binding.buffer not in buffers:
                raise SpecError(
                    f"losses[{loss.name!r}].roles.{role}.buffer: unknown buffer {binding.buffer!r}; "
                    f"declared: {sorted(buffers)}"
                )
            if binding.rollout is None:
                continue
            if binding.rollout not in rollouts:
                raise SpecError(
                    f"losses[{loss.name!r}].roles.{role}.rollout: unknown rollout {binding.rollout!r}; "
                    f"declared: {sorted(rollouts)}"
                )
            # The rollout already names what it rolls out, so a disagreement means one of
            # the two is wrong -- and the loss would then evaluate a different model than
            # the role says.
            rolled = rollouts[binding.rollout].generator
            if rolled != binding.module:
                raise SpecError(
                    f"losses[{loss.name!r}].roles.{role}: module is {binding.module!r} but rollout "
                    f"{binding.rollout!r} rolls out {rolled!r}. They must agree."
                )

            if binding.buffer is not None and rollouts[binding.rollout].with_grad:
                raise SpecError(
                    f"losses[{loss.name!r}].roles.{role}: `buffer` cannot be read for rollout "
                    f"{binding.rollout!r}, which has `with_grad: true`. A buffered sample carries no graph, "
                    f"so serving one where a gradient is expected would train nothing through it -- and "
                    f"under DDP, ranks taking different paths would give different parameters a gradient. "
                    f"Read from a `with_grad: false` rollout of the same recipe instead."
                )

            # `_StepContext.rollout` promises that every loss naming one rollout gets the
            # same tensor object, and the read decision is drawn once per ROLLOUT NAME so
            # that promise survives. Two roles disagreeing about the policy would make
            # that draw ambiguous -- and would also lose the saving, since the rollout
            # would run for whichever role declined the buffer.
            policy = (
                binding.buffer,
                binding.prob_from_buffer,
                binding.first_iter_from_buffer,
                binding.buffer_draw_synced,
            )
            prior = read_policy.get(binding.rollout, None)
            if prior is None:
                read_policy[binding.rollout] = (loss.name, role, policy)
            elif prior[2] != policy:
                raise SpecError(
                    f"losses[{loss.name!r}].roles.{role} and losses[{prior[0]!r}].roles.{prior[1]} both name "
                    f"rollout {binding.rollout!r} but disagree on its buffer read policy "
                    f"(buffer, prob_from_buffer, first_iter_from_buffer, buffer_draw_synced): {policy} vs "
                    f"{prior[2]}. The decision is drawn once per rollout so both roles keep sharing one "
                    f"sample; make them agree."
                )

    for sspec in samplers:
        if sspec.generator not in generators:
            raise SpecError(
                f"valid_samplers[{sspec.name!r}].generator: unknown generator {sspec.generator!r}; "
                f"declared: {sorted(generators)}"
            )


def _validate_judge_exclusivity(losses: T.Sequence[LossSpec]):
    """Assert no two losses name a judge that one of them MUTATES.

    Sharing one judge is the normal case and the whole reason the ``judges`` block is
    name-keyed: two ``clip_similarity`` losses with different ``view_reduction``s should hold
    one 400M-parameter encoder between them. That is only sound because such a judge is a pure
    function of its inputs.

    ``fd`` is not: ``FDLoss.forward`` advances 2*K running ``FeatureQueue``s as a side effect
    (``models/fd_loss.py``), so a second loss on the same instance would update the statistics
    twice per iteration -- halving the effective EMA window and counting each sample twice --
    and would measure its own FD against a reference the first loss had already moved. Nothing
    raises, the curves look healthy, and the number means something other than what it says.

    Checked on the LOSS TYPE rather than on the judge's class so this module stays torch-free.

    Args:
        losses: Every declared loss, across all phases.

    Raises:
        SpecError: If a loss whose type sets ``exclusive_judge`` shares its judge.
    """
    by_judge: T.Dict[str, T.List[LossSpec]] = {}
    for loss in losses:
        if loss.judge is not None:
            by_judge.setdefault(loss.judge, []).append(loss)

    for judge_name, sharers in sorted(by_judge.items()):
        if len(sharers) < 2:
            continue
        exclusive = [loss for loss in sharers if LOSS_META[loss.loss_type].exclusive_judge]
        if not exclusive:
            continue
        raise SpecError(
            f"judge {judge_name!r} is named by {len(sharers)} losses "
            f"{[loss.name for loss in sharers]}, but loss type "
            f"{exclusive[0].loss_type!r} MUTATES its judge: `forward` advances the running feature "
            f"statistics. Two losses naming it would update those statistics twice per iteration, and "
            f"the second would measure against a reference the first already moved. Declare a second "
            f"`judges:` entry -- the encoder weights are deduplicated at construction "
            f"(`share_judge_encoders`), but the QUEUES must be separate. This is also why an rgb and an "
            f"alpha `fd` loss cannot share one judge: they are two different image distributions."
        )


def _validate_frozen_not_optimized(
    generators: T.Mapping[str, GeneratorSpec],
    phases: T.Sequence[PhaseSpec],
):
    """Assert no phase claims a ``trainable: false`` generator.

    Its parameters have ``requires_grad=False``, so AdamW would hold optimizer
    state for tensors that never receive a gradient — and the intent (train it? or
    not?) is genuinely ambiguous, so this is an error rather than a warning.

    Ordered BEFORE the "nothing declared is unused" check on purpose: if someone
    declares a frozen teacher and also puts it in an optimizer, "a frozen module
    cannot be optimized" is far more actionable than "this generator is unused".

    Raises:
        SpecError: If a frozen generator appears in a phase's selector.
    """
    for pspec in phases:
        for path in pspec.params.include_modules:
            for name, gspec in generators.items():
                if gspec.trainable:
                    continue
                if is_under(path, gspec.module_path):
                    raise SpecError(
                        f"phases[{pspec.name!r}].params.include_modules contains {path!r}, but generator "
                        f"{name!r} is `trainable: false`. A frozen module cannot be optimized."
                    )


def _validate_all_declared_are_used(
    generators: T.Mapping[str, GeneratorSpec],
    discriminators: T.Mapping[str, DiscriminatorSpec],
    rollouts: T.Mapping[str, RolloutSpec],
    buffers: T.Mapping[str, BufferSpec],
    judges: T.Mapping[str, JudgeSpec],
    cameras: T.Mapping[str, CameraSpec],
    phases: T.Sequence[PhaseSpec],
    losses: T.Sequence[LossSpec],
    samplers: T.Sequence[SamplerSpec],
):
    """Assert nothing declared is unused (startup assert #2).

    An unused generator costs GPU memory *and* checkpoint bytes every save while
    contributing nothing, and is almost always a half-finished edit.

    Raises:
        SpecError: If a declared generator, discriminator, rollout, buffer, or judge is
            unreachable.
    """
    used_rollouts: T.Set[str] = set()
    used_rollouts |= {b.rollout for loss in losses for b in loss.roles.values() if b.rollout is not None}

    used_discriminators: T.Set[str] = set()  # no loss type declares one yet

    # A buffer counts as used when something WRITES to it or a role READS from it. Both
    # halves matter and neither implies the other: a write-only buffer is dead weight, and
    # a read-only one can never fill, so either alone is the half-finished edit this
    # check exists to catch.
    used_buffers: T.Set[str] = {r.save_to_buffer for r in rollouts.values() if r.save_to_buffer is not None}
    used_buffers |= {b.buffer for loss in losses for b in loss.roles.values() if b.buffer is not None}

    # A judge is used when a loss names it. There is no write side, unlike buffers -- a judge is
    # read-only by construction -- so this one direction is the whole check.
    used_judges: T.Set[str] = {loss.judge for loss in losses if loss.judge is not None}

    # Same shape for cameras, read off the `cameras` PARAM rather than a dedicated field: a camera
    # set is named by whichever losses want synthesized poses, and nothing writes to one. An unused
    # entry costs no memory (unlike a judge) but is still a half-finished edit -- and the likely one
    # is renaming a camera set and updating only the block, leaving the loss on delivered views while
    # the config reads as though it had been switched over.
    used_cameras: T.Set[str] = {
        loss.params["cameras"] for loss in losses if loss.params.get("cameras", None) is not None
    }

    used_generators: T.Set[str] = set()
    for loss in losses:
        used_generators |= {b.module for b in loss.roles.values()}
    used_generators |= {rollouts[r].generator for r in used_rollouts}
    used_generators |= {s.generator for s in samplers}
    used_generators |= {d.trunk_from_generator for n, d in discriminators.items() if n in used_discriminators}
    for kind, declared, used in (
        ("generators", set(generators), used_generators),
        ("discriminators", set(discriminators), used_discriminators),
        ("rollouts", set(rollouts), used_rollouts),
        ("buffers", set(buffers), used_buffers),
        ("judges", set(judges), used_judges),
        ("cameras", set(cameras), used_cameras),
    ):
        unused = sorted(declared - used)
        if unused:
            raise SpecError(
                f"{kind}: {unused} declared but referenced by no loss / sampler. This costs memory and "
                f"checkpoint size for nothing — delete it, or reference it."
            )


def _validate_sampler_view_sets(samplers: T.Sequence[SamplerSpec]):
    """Require every validation sampler to score the same view set.

    ``_run_valid_samplers`` records ONE shared ground-truth bucket, from the first
    active sampler's render, so that ``valid/fid_a`` and ``valid/fid_b`` are measured
    against an identical reference set -- the entire reason the evaluation protocol is
    declared rather than derived. A sampler rendering a different number of views would
    produce estimates whose shape does not match that bucket.

    Caught here rather than at epoch end, because the runtime failure is nasty: the
    shape assert lives on the rank-0 branch, so rank 0 would raise while every other
    rank walked on into ``dist.broadcast`` and hung.

    Args:
        samplers: All sampler specs.

    Raises:
        SpecError: If two samplers disagree about ``view_indices``.
    """
    if len(samplers) < 2:
        return
    first = samplers[0]
    for sspec in samplers[1:]:
        if sspec.view_indices != first.view_indices:
            raise SpecError(
                f"valid_samplers {first.name!r} and {sspec.name!r} declare different view_indices "
                f"({first.view_indices!r} vs {sspec.view_indices!r}). Every sampler is scored against ONE "
                f"shared ground-truth bucket -- that is what makes valid/fid_* comparable across samplers "
                f"-- so they must all render the same views. Give them the same view_indices, or drop one."
            )


def _validate_ema(
    generators: T.Mapping[str, GeneratorSpec],
    phases: T.Sequence[PhaseSpec],
    losses: T.Sequence[LossSpec],
    rollouts: T.Mapping[str, RolloutSpec],
    samplers: T.Sequence[SamplerSpec] = (),
):
    """Check the EMA declarations against what actually reads EMA weights.

    Scope: the PRIMARY EMA slot, and only the readers that declare themselves --
    rollouts and validation samplers with ``use_ema: true``. The second slot
    (``velocity_estimator_ema_target``, read by the ``tvm`` math itself) is NOT
    checked here; that precondition is asserted where the slot is read, because
    it is a property of the generator rather than something a loss declares.

    Two ways to get this wrong that are otherwise silent:
      - ``keep: false`` on a generator something samples EMA weights from: the
        module would be gone at the first read.
      - ``update: false`` while something samples EMA weights: legal (a frozen
        reference copy is a real thing) but almost never intended, so it is
        reported as an error you must silence with ``update: true`` if deliberate.

    Args:
        generators: All generator specs.
        phases: All phase specs (for sampler-independent rollout defaults).
        losses: All loss specs, flattened.
        rollouts: All rollout specs.

    Raises:
        SpecError: On a contradiction between ``ema`` and its readers.
    """
    # Generators whose PRIMARY ema is read by a rollout or a validation sampler.
    ema_readers: T.Dict[str, T.List[str]] = {}
    for rspec in rollouts.values():
        if rspec.use_ema:
            ema_readers.setdefault(rspec.generator, []).append(f"rollouts.{rspec.name}")
    for sspec in samplers:
        if sspec.use_ema:
            ema_readers.setdefault(sspec.generator, []).append(f"valid_samplers.{sspec.name}")
    # `tvm` reads the SECOND ema slot (`velocity_estimator_ema_target`) inside its own
    # math -- `imf` does NOT, despite an earlier comment here saying both did. That is a
    # precondition on the GENERATOR (`ema.decay_target` must be set), not something a
    # loss declares, so it is asserted in `tvm_compute_loss` where the slot is read.
    # See docs §10.
    _ = phases, losses

    for name, gspec in generators.items():
        readers = ema_readers.get(name, [])

        if not gspec.ema.keep and readers:
            raise SpecError(
                f"generators.{name}.ema.keep is false, but {readers} read its EMA (`use_ema: true`). "
                f"Either keep the EMA or set `use_ema: false` on those."
            )
        if not gspec.ema.update and readers:
            raise SpecError(
                f"generators.{name}.ema.update is false, so its EMA never advances, but {readers} sample "
                f"`use_ema: true` -- they would read whatever the EMA was initialized to. Set "
                f"`update: true`, or set `use_ema: false`."
            )


def _resolve_main_generator(
    generators: T.Mapping[str, GeneratorSpec],
    explicit: T.Optional[str],
) -> str:
    """Pick the generator that owns the "primary" weights.

    This matters beyond convenience: it is the prefix target when remapping a bare
    ``LiToDiTTrainer`` state dict during a cross-recipe finetune, and the target of
    the ``velocity_estimator`` property alias.

    Args:
        generators: All generator specs.
        explicit: ``main_generator`` from config, or None to auto-derive.

    Returns:
        The main generator's name.

    Raises:
        SpecError: If ``explicit`` is unknown, or if auto-derivation is ambiguous.
    """
    if explicit is not None:
        if explicit not in generators:
            raise SpecError(f"main_generator: unknown generator {explicit!r}; declared: {sorted(generators)}")
        return explicit

    trainable = sorted(n for n, g in generators.items() if g.trainable)
    if len(trainable) == 1:
        return trainable[0]
    raise SpecError(
        f"main_generator must be set explicitly: found {len(trainable)} trainable generators {trainable}, "
        f"so it cannot be derived. It decides which generator a bare LiToDiTTrainer checkpoint is "
        f"remapped into on finetune, so guessing would be dangerous."
    )


def _resolve_tracked_phase(
    phases: T.Sequence[PhaseSpec],
    explicit: T.Optional[str],
) -> str:
    """Pick the phase whose ``optimizer.step()`` advances Lightning's ``global_step``.

    Under manual optimization every phase's step increments it, so an N-phase run runs
    the counter ~Nx per iteration -- and that counter is the x-axis of checkpoint
    filenames, the period of ``every_n_train_steps`` and the budget for ``max_steps``,
    none of which can be redirected. Counting exactly one phase restores "one per
    iteration".

    The phase must step on EVERY iteration, or the counter stalls whenever it does not:
    ``every_n_iters == 1``, no ``first_iter`` warmup, no ``last_iter`` stop, and exactly
    one update per iteration.

    Args:
        phases: All phase specs, in execution order.
        explicit: ``tracked_phase`` from config, or None to derive.

    Returns:
        The phase name to count.

    Raises:
        SpecError: On an unknown name, a phase that does not step every iteration, or
            an ambiguous / impossible derivation.
    """

    def _steps_every_iteration(pspec: PhaseSpec) -> bool:
        sched = pspec.schedule
        return (
            sched.every_n_iters == 1
            and sched.first_iter == 0
            and sched.last_iter is None
            and sched.updates_per_iter == 1
        )

    by_name = {p.name: p for p in phases}
    if explicit is not None:
        if explicit not in by_name:
            raise SpecError(f"tracked_phase: unknown phase {explicit!r}; declared: {[p.name for p in phases]}")
        # Naming one is the escape hatch, so a schedule that does not step every
        # iteration is ACCEPTED here rather than rejected -- global_step then counts that
        # phase's steps, which is a coherent thing to ask for (and the only option when
        # no phase is unconditional). It is not silent: `_report_tracked_phase` says so at
        # startup.
        return explicit

    # One phase: nothing to disambiguate, and global_step already counts exactly its
    # steps. Requiring `tracked_phase` here would be friction with no decision behind it,
    # even when that phase is scheduled -- there is no other phase to inflate the count.
    if len(phases) == 1:
        return phases[0].name

    # Prefer a phase that genuinely steps on every iteration; several qualifying is
    # normal (the common two-phase recipe), so take the first in declaration order rather
    # than refusing to choose -- any of them counts once per iteration, which is the whole
    # requirement.
    unconditional = [p.name for p in phases if _steps_every_iteration(p)]
    if unconditional:
        return unconditional[0]

    # Nothing is fully unconditional. Fall back to `every_n_iters == 1`, which still
    # steps every iteration once past its `first_iter` warmup -- global_step stalls
    # during that warmup, which is visible in the logs rather than silently wrong.
    periodic = [p.name for p in phases if p.schedule.every_n_iters == 1]
    if periodic:
        return periodic[0]

    raise SpecError(
        "tracked_phase must be set explicitly: no phase has `every_n_iters: 1` "
        f"({[(p.name, p.schedule.every_n_iters) for p in phases]}), so no phase steps on every "
        "iteration and global_step cannot track the iteration count. Either give one phase "
        "`every_n_iters: 1`, or name one anyway and accept that global_step counts ITS steps."
    )


def _validate_probes(
    phases: T.Sequence[PhaseSpec],
    losses: T.Sequence[LossSpec],
    rollouts: T.Mapping[str, RolloutSpec],
):
    """Reject a ``probe`` block that could never produce anything.

    Every gradient probe measures a backward pass THROUGH AN INTEGRATOR, so all of them
    need the phase to reach a rollout with ``with_grad: true``. A phase whose rollouts are
    all grad-free has nothing to hook, and would emit no ``dLdx_*``, no figure and no
    ``grad_x1_norm`` -- indistinguishable, from the dashboard, from a probe that ran and
    found zero.

    That silence is exactly what this schema turns into startup errors elsewhere, and it is
    the failure mode the previous ``optim_config``-based cadences had built in (see
    ``ProbeSpec`` on why ``train_iter``-based gating could be unsatisfiable). Checked here
    because it needs the phase, its losses AND the rollout table, none of which
    ``_parse_phases`` has together.

    ``{phase}/grad_norm`` and ``{phase}/clipped`` are deliberately NOT covered: they need
    only ``grad_clip`` and are logged unconditionally, so they work for any phase.

    Args:
        phases: All phase specs.
        losses: All loss specs, flattened.
        rollouts: All rollout specs.

    Raises:
        SpecError: If a phase declares a probe cadence but reaches no ``with_grad`` rollout.
    """
    by_phase: T.Dict[str, T.List[LossSpec]] = {}
    for lspec in losses:
        by_phase.setdefault(lspec.phase, []).append(lspec)

    for pspec in phases:
        if not pspec.probe.any_enabled:
            continue
        bound = {
            binding.rollout
            for lspec in by_phase.get(pspec.name, [])
            for binding in lspec.roles.values()
            if binding.rollout is not None
        }
        if any(rollouts[name].with_grad for name in bound):
            continue
        detail = (
            f"its losses reach rollouts {sorted(bound)}, none of which set `with_grad: true`"
            if bound
            else "its losses name no rollout at all"
        )
        raise SpecError(
            f"phases[{pspec.name!r}].probe declares a cadence "
            f"(every_n_runs={pspec.probe.every_n_runs}, plot_every_n_runs={pspec.probe.plot_every_n_runs}, "
            f"loss_every_n_runs={pspec.probe.loss_every_n_runs}) but {detail}. Every gradient probe "
            f"measures a backward through an INTEGRATOR, so with no differentiable rollout it would "
            f"silently emit nothing -- which reads on a dashboard exactly like a probe that found zero. "
            f"Drop the `probe` block from this phase, or give one of its losses a rollout with "
            f"`with_grad: true`."
        )


def resolve_training_spec(
    generators: T.Mapping[str, T.Any],
    phases: T.Sequence[T.Mapping[str, T.Any]],
    discriminators: T.Optional[T.Mapping[str, T.Any]] = None,
    rollouts: T.Optional[T.Mapping[str, T.Any]] = None,
    buffers: T.Optional[T.Mapping[str, T.Any]] = None,
    judges: T.Optional[T.Mapping[str, T.Any]] = None,
    cameras: T.Optional[T.Mapping[str, T.Any]] = None,
    valid_samplers: T.Optional[T.Sequence[T.Mapping[str, T.Any]]] = None,
    main_generator: T.Optional[str] = None,
    tracked_phase: T.Optional[str] = None,
    unassigned_ok: T.Optional[T.Sequence[str]] = None,
) -> TrainingSpec:
    """Validate raw config into a ``TrainingSpec``.

    Pure: no torch, no I/O, no checkpoint access. Every failure raises
    ``SpecError`` at startup with the offending config key named.

    Runs startup asserts #1 (references resolve), #2 (nothing declared is unused),
    and #5 (phase ordering). Asserts #3 (every trainable parameter claimed by
    exactly one phase) and #4 (declared-frozen really is frozen) need constructed
    modules and therefore live on the trainer.

    Args:
        generators: The ``generators`` block; see ``GeneratorSpec``.
        phases:
            The ``phases`` list, in execution order; see ``PhaseSpec``. Each entry
            declares its own nested ``losses`` list -- there is no top-level
            ``losses`` block, because one phase is exactly one optimizer and one
            backward on the weighted sum of the losses declared inside it.
        discriminators: The ``discriminators`` block, or None.
        rollouts: The ``rollouts`` block, or None.
        buffers: The ``buffers`` block, or None; see ``BufferSpec``.
        judges: The ``judges`` block, or None; see ``JudgeSpec``.
        valid_samplers: The ``valid_samplers`` list, or None.
        main_generator: Explicit main generator name, or None to auto-derive.
        unassigned_ok:
            Module paths whose trainable parameters are deliberately owned by no
            optimizer (exempt from assert #3).

    Returns:
        A validated ``TrainingSpec``.

    Raises:
        SpecError: On any invalid or inconsistent configuration.
    """
    gen_specs = _parse_generators(_as_plain(generators) or {})
    disc_specs = _parse_discriminators(_as_plain(discriminators) or {})
    rollout_specs = _parse_rollouts(_as_plain(rollouts) or {})
    buffer_specs = _parse_buffers(_as_plain(buffers) or {})
    judge_specs = _parse_judges(_as_plain(judges) or {})
    camera_specs = _parse_cameras(_as_plain(cameras) or {})
    parsed_phases = _parse_phases(_as_plain(phases) or [])
    phase_specs = parsed_phases["phases"]
    loss_specs = parsed_phases["losses"]
    sampler_specs = _parse_samplers(_as_plain(valid_samplers) or [])

    _validate_references(
        generators=gen_specs,
        discriminators=disc_specs,
        rollouts=rollout_specs,
        buffers=buffer_specs,
        judges=judge_specs,
        cameras=camera_specs,
        phases=phase_specs,
        losses=loss_specs,
        samplers=sampler_specs,
    )
    _validate_frozen_not_optimized(generators=gen_specs, phases=phase_specs)
    _validate_judge_exclusivity(losses=loss_specs)
    _validate_all_declared_are_used(
        generators=gen_specs,
        discriminators=disc_specs,
        rollouts=rollout_specs,
        buffers=buffer_specs,
        judges=judge_specs,
        cameras=camera_specs,
        phases=phase_specs,
        losses=loss_specs,
        samplers=sampler_specs,
    )
    _validate_sampler_view_sets(samplers=sampler_specs)
    _validate_ema(
        generators=gen_specs,
        phases=phase_specs,
        losses=loss_specs,
        rollouts=rollout_specs,
        samplers=sampler_specs,
    )
    _validate_probes(phases=phase_specs, losses=loss_specs, rollouts=rollout_specs)

    main = _resolve_main_generator(generators=gen_specs, explicit=main_generator)
    tracked = _resolve_tracked_phase(phases=phase_specs, explicit=tracked_phase)

    return TrainingSpec(
        generators=gen_specs,
        discriminators=disc_specs,
        rollouts=rollout_specs,
        buffers=buffer_specs,
        judges=judge_specs,
        cameras=camera_specs,
        phases=phase_specs,
        losses=loss_specs,
        valid_samplers=sampler_specs,
        main_generator=main,
        tracked_phase=tracked,
        unassigned_ok=tuple(unassigned_ok or ()),
    )
