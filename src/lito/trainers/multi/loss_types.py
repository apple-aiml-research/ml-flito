#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Loss implementations for ``LiToDiTMultiTrainer``.
#
# A loss type is declared inside a phase (with a weight) in config, and it is
# INDEPENDENT of every other loss: nothing here knows what else is running. That is the
# one good property of the old ``mode`` design, preserved — adding a loss type means
# adding one entry to ``spec.LOSS_META`` and one pair of functions here, and touching
# nothing else.
#
# TWO LAYERS PER LOSS, and the split is the point of this file's shape:
#
#   compute_<name>_loss(...)     the actual objective. Explicit, typed arguments —
#                                tensors, models, scalars — so its signature IS the
#                                answer to "what does this loss read?". Directly
#                                callable and directly unit-testable with no
#                                ``_StepContext`` anywhere in sight.
#
#   _<name>_from_context(ctx, lspec)   the registered adapter. Pulls those arguments
#                                out of the context and the loss spec, and does
#                                nothing else. Decorated with ``@register(name)``.
#
# The adapters all share the shape ``fn(ctx, lspec) -> dict(loss=..., **metrics)``
# because ``_run_phases`` calls them uniformly, but that signature hides what a loss
# actually consumes — which is why the objective lives one layer down. Read the
# ``compute_*`` function to understand a loss; read the adapter only to see where its
# inputs come from.
#
# Contract for a ``compute_*`` function:
#   - Return a dict whose ``"loss"`` key is a scalar tensor to backprop. Every other
#     key is a metric, logged under ``{split}/{phase}/{loss_name}/{key}``. Metrics
#     must be detached (or plain floats); ``_run_phases`` does not detach for you.
#
# Contract for an adapter:
#   - Request grad-carrying cond tokens iff this loss should train that generator's
#     patch encoder. Ownership is not cross-checked at startup any more: the phase
#     whose optimizer holds the encoder is the one that trains it, and
#     ``_assert_every_owned_param_got_gradient`` catches a phase whose params get no
#     gradient at all.
#   - Declare the loss's ``roles`` in ``LOSS_META``, plus ``needs_rollout`` /
#     ``needs_grad_in_valid`` / ``param_keys``. That set is deliberately small: the
#     earlier fields describing what a loss backprops through, which EMA slot it
#     reads, and which role holds a fixed reference were all removed once the
#     validators built on them proved unnecessary (see spec.py's design notes).
#   - Pull from ``ctx`` to share expensive work (rollouts, decodes, renders), or
#     compute it yourself when sharing does not apply. The context is an optimization,
#     not a contract.
#
# See documentation/multi-trainer-design.md §7.

import contextlib
import typing as T

import torch
import torch.utils.checkpoint

from lito.models import dit_imf, dmd_loss as dmd_loss_mod
from lito.trainers.multi import spec as spec_mod
from lito.trainers.multi.context import _StepContext

if T.TYPE_CHECKING:  # pragma: no cover - type hints only; keeps this module cheap to import
    from lito.trainers.lito_dit_trainer import LiToDiTTrainer
    from lito.trainers.lito_trainer import LightTokenizationTrainer

#: Signature every registered adapter satisfies.
LossFn = T.Callable[[_StepContext, spec_mod.LossSpec], T.Dict[str, T.Any]]

#: loss type name -> adapter. Populated by the ``register`` decorator.
LOSS_REGISTRY: T.Dict[str, LossFn] = {}


def register(name: str) -> T.Callable[[LossFn], LossFn]:
    """Register a loss adapter under ``name``.

    Also asserts that ``name`` has a ``spec.LOSS_META`` entry. Loss knowledge is
    split across two modules on purpose — metadata in ``spec.py`` so config
    validation stays torch-free and unit-testable, implementations here — and this
    check is what stops that split from silently drifting.

    Args:
        name: Loss type name; must match a key in ``spec_mod.LOSS_META``.

    Returns:
        A decorator that registers the function and returns it unchanged.

    Raises:
        AssertionError: If ``name`` has no metadata entry or is already registered.
    """

    def _wrap(fn: LossFn) -> LossFn:
        assert name in spec_mod.LOSS_META, (
            f"loss type {name!r} has no spec.LOSS_META entry. Add one so resolve_training_spec can "
            f"validate its roles and params without importing torch."
        )
        assert name not in LOSS_REGISTRY, f"loss type {name!r} registered twice"
        LOSS_REGISTRY[name] = fn
        return fn

    return _wrap


def get_loss_fn(name: str) -> LossFn:
    """Look up a loss adapter.

    Args:
        name: Loss type name.

    Returns:
        The registered adapter.

    Raises:
        KeyError: If the loss type has metadata but no implementation.
    """
    if name not in LOSS_REGISTRY:
        raise KeyError(
            f"loss type {name!r} is declared in spec.LOSS_META but has no implementation in "
            f"loss_types.py. Known: {sorted(LOSS_REGISTRY)}"
        )
    return LOSS_REGISTRY[name]


def assert_registry_complete():
    """Assert metadata and implementations cover the same loss types.

    Called once from ``LiToDiTMultiTrainer.__init__`` so a half-added loss type
    fails at startup rather than at the first step of the phase that uses it.

    Raises:
        AssertionError: If any ``LOSS_META`` entry lacks an implementation.
    """
    missing = sorted(set(spec_mod.LOSS_META) - set(LOSS_REGISTRY))
    assert not missing, (
        f"loss types declared in spec.LOSS_META but not implemented: {missing}. "
        f"Either implement them or remove the metadata entry."
    )


# ---------------------------------------------------------------------------
# Shared helpers: used by the adapters, never by a compute_* function
# ---------------------------------------------------------------------------


def _role_module(lspec: spec_mod.LossSpec, role: str = "generator") -> str:
    """The generator name bound to ``role``.

    A one-line accessor, but named rather than inlined because it is the single place
    that answers "which model does this role mean". There is deliberately no fallback to
    ``main_generator``: a loss operating on a model it never named is how a
    multi-generator recipe silently trains the wrong one.

    Args:
        lspec: The loss being computed.
        role: Role name; must be declared by this loss type.

    Returns:
        The generator name.
    """
    assert role in lspec.roles, (
        f"loss {lspec.name!r} ({lspec.loss_type}) has no role {role!r}; declared: {sorted(lspec.roles)}"
    )
    return lspec.roles[role].module


def _latent_loss_inputs(
    ctx: _StepContext,
    lspec: spec_mod.LossSpec,
) -> T.Dict[str, T.Any]:
    """Gather the two inputs every latent-space loss needs.

    All of ``fm`` / ``imf`` / ``imf_v2`` / ``tvm`` / ``af`` are "noise the real latent
    at a random t, ask the model to predict something, compare" — they differ only in
    the prediction target. So their adapters share this preamble.

    Cond tokens are requested WITH grad: these losses are the generator's primary
    objective, so the patch encoder should learn from them. Whether that gradient is
    actually applied is decided by which phase's optimizer owns the encoder, not by
    any declaration here.

    Args:
        ctx: Step context.
        lspec: The loss being computed.

    Returns:
        dict with:
            gen:         The ``LiToDiTTrainer`` whose loss to compute.
            x:           (b, nl, dl) normalized, detached real latent.
            cond_tokens: (b, m, d) live conditioning tokens.
    """
    name = _role_module(lspec=lspec)
    return dict(
        gen=ctx.gen(name),
        x=ctx.real_latent(generator=name)["latent"],  # (b, nl, dl)
        cond_tokens=ctx.compute_cond_tokens(generator=name, grad=True)["tokens"],  # (b, m, d)
    )


def _keep_scalars(out: T.Mapping[str, T.Any]) -> T.Dict[str, T.Any]:
    """Keep ``loss`` plus only the scalar metrics, detaching tensors.

    The ``LiToDiTTrainer`` loss methods return debugging tensors alongside their
    scalars (e.g. ``compute_velocity_loss`` returns ``est_ut`` of shape ``(b, m, d)``
    and ``t`` of shape ``(b,)``). Passing those through would pin activation memory
    for the whole phase and break ``self.log``, which wants scalars. So filter here,
    once, rather than in every loss.

    Args:
        out: A raw ``LiToDiTTrainer`` loss dict.

    Returns:
        dict with ``loss`` (undetached, still needs backprop) plus detached scalar
        metrics. Non-scalar and None entries are dropped.
    """
    kept: T.Dict[str, T.Any] = dict(loss=out["loss"])
    for key, val in out.items():
        if key == "loss" or val is None:
            continue
        if isinstance(val, torch.Tensor):
            if val.numel() == 1:
                kept[key] = val.detach()
        elif isinstance(val, (int, float)):
            kept[key] = val
        # Anything else (a str like `alpha_mode`, a multi-element tensor) is dropped:
        # it is not loggable as a scalar.
    return kept


# ---------------------------------------------------------------------------
# Latent-space losses: one real latent, one conditioning tensor, no render
# ---------------------------------------------------------------------------


def compute_fm_loss(
    gen: "LiToDiTTrainer",
    x: torch.Tensor,
    cond_tokens: torch.Tensor,
    ffn_use_grad_checkpointing: T.Union[bool, int] = False,
) -> T.Dict[str, T.Any]:
    """Standard flow-matching velocity loss.

    Samples ``t ~ U(t_eps, 1 - t_eps)``, forms ``x_t`` on the linear path from noise
    to the real latent, and MSEs the predicted velocity against ``x_1 - x_0``.
    Equivalent to ``LiToDiTTrainer`` with ``mode="flow_matching"``.

    Args:
        gen:
            The generator whose velocity estimator to train. Passed as the model
            rather than as weights because the loss math is a method on it.
        x:
            (b, nl, dl), real latent, NORMALIZED and detached.
        cond_tokens:
            (b, m, d), image conditioning. Carries a graph into the patch encoder, so
            this loss trains it.
        ffn_use_grad_checkpointing:
            Recompute each transformer block's FFN in backward to save activation
            memory. bool, or an every-n-layers int.

    Returns:
        dict with ``loss`` (,) plus detached scalar metrics.
    """
    return _keep_scalars(
        gen.compute_velocity_loss(
            x=x,  # (b, nl, dl) normalized
            cond_tokens=cond_tokens,  # (b, m, d)
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        )
    )


def compute_af_loss(
    gen: "LiToDiTTrainer",
    x: torch.Tensor,
    cond_tokens: torch.Tensor,
) -> T.Dict[str, T.Any]:
    """Alpha-flow loss (``LiToDiTTrainer`` ``mode="af"``).

    Requires a ``MultiHeadFullSelfDiffusionTransformer`` velocity estimator; the
    delegate asserts that.

    Args:
        gen: The generator whose velocity estimator to train.
        x: (b, nl, dl), real latent, normalized and detached.
        cond_tokens: (b, m, d), image conditioning, carrying a graph.

    Returns:
        dict with ``loss`` (,) plus detached scalar metrics (``alpha``,
        ``loss_u_raw``, ``dudt_*``, ...). The non-scalar ``alpha_mode`` string is
        dropped by ``_keep_scalars``; validation samplers no longer depend on it
        because the sampling protocol is declared in config rather than inferred from
        the training mode.
    """
    return _keep_scalars(
        gen.af_compute_loss(
            x=x,  # (b, nl, dl) normalized
            cond_tokens=cond_tokens,  # (b, m, d)
        )
    )


def compute_imf_loss(
    gen: "LiToDiTTrainer",
    x: torch.Tensor,
    cond_tokens: torch.Tensor,
) -> T.Dict[str, T.Any]:
    """Improved mean-flow loss (``LiToDiTTrainer`` ``mode="imf"``).

    The instantaneous-velocity target comes from ``imf_inst_v_target`` on the
    generator (``"itself"`` or ``"pretrained_dit"``). Despite what this docstring
    claimed previously, it does NOT read ``velocity_estimator_ema_target`` — that is
    ``tvm`` only — so no ``ema.decay_target`` is required here.

    Args:
        gen: The generator whose velocity estimator to train.
        x: (b, nl, dl), real latent, normalized and detached.
        cond_tokens: (b, m, d), image conditioning, carrying a graph.

    Returns:
        dict with ``loss`` (,) plus detached scalar metrics.
    """
    return _keep_scalars(
        gen.imf_compute_loss(
            x=x,  # (b, nl, dl) normalized
            cond_tokens=cond_tokens,  # (b, m, d)
        )
    )


def compute_imf_v2_loss(
    gen: "LiToDiTTrainer",
    x: torch.Tensor,
    cond_tokens: torch.Tensor,
) -> T.Dict[str, T.Any]:
    """``imf_compute_loss_v2`` variant, exposed as its own loss type.

    Kept separate from ``imf`` rather than hidden behind a flag: they are different
    objectives, and having both nameable means an A/B is a config edit.

    Args:
        gen: The generator whose velocity estimator to train.
        x: (b, nl, dl), real latent, normalized and detached.
        cond_tokens: (b, m, d), image conditioning, carrying a graph.

    Returns:
        dict with ``loss`` (,) plus detached scalar metrics.
    """
    return _keep_scalars(
        gen.imf_compute_loss_v2(
            x=x,  # (b, nl, dl) normalized
            cond_tokens=cond_tokens,  # (b, m, d)
        )
    )


def compute_tvm_loss(
    gen: "LiToDiTTrainer",
    x: torch.Tensor,
    cond_tokens: torch.Tensor,
) -> T.Dict[str, T.Any]:
    """Terminal-velocity-matching loss (``LiToDiTTrainer`` ``mode="tvm"``).

    Reads the generator's ``velocity_estimator_ema_target`` slot internally, so that
    generator MUST set ``ema.decay_target`` (otherwise the slot is None) and must not
    set ``ema.keep: false``. Neither is checked at startup — ``LOSS_META`` carries no
    ``reads_ema_target`` flag — but ``tvm_compute_loss`` asserts the slot exists
    before reading it.

    Args:
        gen: The generator whose velocity estimator to train.
        x: (b, nl, dl), real latent, normalized and detached.
        cond_tokens: (b, m, d), image conditioning, carrying a graph.

    Returns:
        dict with ``loss`` (,) plus detached scalar metrics.
    """
    return _keep_scalars(
        gen.tvm_compute_loss(
            x=x,  # (b, nl, dl) normalized
            cond_tokens=cond_tokens,  # (b, m, d)
        )
    )


@register("fm")
def _fm_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_fm_loss``.

    Args:
        ctx: Step context.
        lspec: Loss spec. Params: ``ffn_use_grad_checkpointing``.

    Returns:
        See ``compute_fm_loss``.
    """
    inputs = _latent_loss_inputs(ctx=ctx, lspec=lspec)
    return compute_fm_loss(
        gen=inputs["gen"],
        x=inputs["x"],  # (b, nl, dl)
        cond_tokens=inputs["cond_tokens"],  # (b, m, d)
        ffn_use_grad_checkpointing=lspec.params["ffn_use_grad_checkpointing"],
    )


@register("af")
def _af_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_af_loss``.

    Args:
        ctx: Step context.
        lspec: Loss spec (no extra params).

    Returns:
        See ``compute_af_loss``.
    """
    inputs = _latent_loss_inputs(ctx=ctx, lspec=lspec)
    return compute_af_loss(
        gen=inputs["gen"],
        x=inputs["x"],  # (b, nl, dl)
        cond_tokens=inputs["cond_tokens"],  # (b, m, d)
    )


@register("imf")
def _imf_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_imf_loss``.

    Args:
        ctx: Step context.
        lspec: Loss spec (no extra params).

    Returns:
        See ``compute_imf_loss``.
    """
    inputs = _latent_loss_inputs(ctx=ctx, lspec=lspec)
    return compute_imf_loss(
        gen=inputs["gen"],
        x=inputs["x"],  # (b, nl, dl)
        cond_tokens=inputs["cond_tokens"],  # (b, m, d)
    )


@register("imf_v2")
def _imf_v2_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_imf_v2_loss``.

    Args:
        ctx: Step context.
        lspec: Loss spec (no extra params).

    Returns:
        See ``compute_imf_v2_loss``.
    """
    inputs = _latent_loss_inputs(ctx=ctx, lspec=lspec)
    return compute_imf_v2_loss(
        gen=inputs["gen"],
        x=inputs["x"],  # (b, nl, dl)
        cond_tokens=inputs["cond_tokens"],  # (b, m, d)
    )


@register("tvm")
def _tvm_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_tvm_loss``.

    Args:
        ctx: Step context.
        lspec: Loss spec (no extra params).

    Returns:
        See ``compute_tvm_loss``.
    """
    inputs = _latent_loss_inputs(ctx=ctx, lspec=lspec)
    return compute_tvm_loss(
        gen=inputs["gen"],
        x=inputs["x"],  # (b, nl, dl)
        cond_tokens=inputs["cond_tokens"],  # (b, m, d)
    )


# ---------------------------------------------------------------------------
# Render-based loss: two (est, gt) image pairs and a weight mix
# ---------------------------------------------------------------------------


def compute_img_recon_loss(
    tokenizer: "LightTokenizationTrainer",
    est_rgb: torch.Tensor,
    gt_rgb: torch.Tensor,
    est_alpha: torch.Tensor,
    gt_alpha: torch.Tensor,
    loss_weight_rgb: float = 1.0,
    loss_weight_rgb_l1: float = 1.0,
    loss_weight_rgb_ssim: float = 0.0,
    loss_weight_rgb_lpips: float = 0.2,
    loss_weight_alpha: float = 1.0,
    loss_weight_alpha_l1: float = 1.0,
    loss_weight_alpha_ssim: float = 0.0,
    loss_weight_alpha_lpips: float = 0.2,
) -> T.Dict[str, T.Any]:
    """Image-space reconstruction of rendered views against their ground truth.

    A pure function of two (estimate, target) image pairs and a weight mix — no
    rollout, no camera, no generator. The rendering is the caller's problem; see
    ``_img_recon_from_context``.

    NOT limited to the conditioning views, which is why this is no longer called
    ``cond_view``. The caller's ``view_indices`` decide what is supervised, and pointing
    it at views the encoder never saw is a different and better-constrained objective:
    ``[0]`` alone means "reproduce the input image", which a billboard can satisfy, while
    ``[0, 1, 2, 3]`` penalizes that failure directly. The views the ENCODER consumes are a
    separate setting (``generators.<name>.cond_view_indices``) and the two need not agree.

    WHY THIS EXISTS ALONGSIDE A DISTRIBUTIONAL LOSS. A latent-space objective (flow
    matching, adversarial, DMD) constrains the *distribution* of latents and does NOT
    pin the rendered view to the input image -- ``LiToDiTGanTrainer`` documents exactly
    that gap. This closes it from the other side. Conversely, on its own it would let
    the latent collapse to something that renders correctly from one camera and is
    meaningless from any other, which is what a KL / adversarial term is for. The two
    are complements.

    THE WEIGHT MIX is two levels, and both matter. The OUTER ``loss_weight_rgb`` /
    ``loss_weight_alpha`` scale a whole half, and a value <= 1e-8 skips it entirely --
    the metrics are not even computed, which is the only way to make a disabled half
    free. The INNER ``_l1`` / ``_ssim`` / ``_lpips`` weights are passed to
    ``compute_loss_recon`` and mix within a half.

    Args:
        tokenizer:
            The frozen tokenizer, for ``compute_loss_recon`` (l1 / SSIM / LPIPS and
            PSNR). Taken as the tokenizer rather than the generator because that is
            all this loss touches.
        est_rgb:
            (b, q, h, w, 3), rendered rgb in [0, 1], premultiplied on black.
        gt_rgb:
            (b, q, h, w, 3), ground-truth rgb in [0, 1], premultiplied and
            dtype-matched to ``est_rgb``.
        est_alpha:
            (b, q, h, w, 1), rendered alpha in [0, 1]. Expanded to 3 channels
            internally because SSIM / LPIPS want an image-shaped tensor.
        gt_alpha:
            (b, q, h, w, 1), ground-truth alpha in [0, 1].
        loss_weight_rgb / loss_weight_alpha:
            Outer weight per half; <= 1e-8 disables that half completely.
        loss_weight_rgb_l1 / _ssim / _lpips:
            Inner mix for the rgb half.
        loss_weight_alpha_l1 / _ssim / _lpips:
            Inner mix for the alpha half.

    Returns:
        dict with:
            loss:
                (,) the weighted sum over enabled halves.
            rgb_* / alpha_*:
                Detached ``psnr`` / ``l1_loss`` / ``l_ssim`` / ``l_lpips`` scalars, for
                whichever halves ran.

    Raises:
        AssertionError: If both outer weights are zero, so the loss computes nothing.
    """
    halves = (
        (
            "rgb",
            float(loss_weight_rgb),
            est_rgb,  # (b, q, h, w, 3)
            gt_rgb,  # (b, q, h, w, 3)
            (loss_weight_rgb_l1, loss_weight_rgb_ssim, loss_weight_rgb_lpips),
        ),
        (
            "alpha",
            float(loss_weight_alpha),
            est_alpha.expand(-1, -1, -1, -1, 3),  # (b, q, h, w, 3)
            gt_alpha.expand(-1, -1, -1, -1, 3),  # (b, q, h, w, 3)
            (loss_weight_alpha_l1, loss_weight_alpha_ssim, loss_weight_alpha_lpips),
        ),
    )

    out: T.Dict[str, T.Any] = {}
    total: T.Optional[torch.Tensor] = None
    for tag, outer_weight, est, tgt, (w_l1, w_ssim, w_lpips) in halves:
        if outer_weight <= 1e-8:
            continue  # a disabled half costs nothing -- do not even run the metrics
        d = tokenizer.compute_loss_recon(
            est=est,  # (b, q, h, w, 3) [0, 1]
            tgt=tgt,  # (b, q, h, w, 3) [0, 1]
            loss_weight_l1=float(w_l1),
            loss_weight_ssim=float(w_ssim),
            loss_weight_lpips=float(w_lpips),
            compute_psnr=True,
        )
        term = outer_weight * d["loss"]
        total = term if total is None else total + term
        for metric in ("psnr", "l1_loss", "l_ssim", "l_lpips"):
            val = d.get(metric, None)
            if isinstance(val, torch.Tensor):
                out[f"{tag}_{metric}"] = val.detach()

    assert total is not None, (
        "img_recon has both loss_weight_rgb and loss_weight_alpha at zero, so it computes nothing. "
        "Remove the loss, or give one of them a weight."
    )
    out["loss"] = total
    return out


@register("img_recon")
def _img_recon_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_img_recon_loss``: rolls out, decodes and renders.

    The rollout, decode and render all come from ``ctx``, so several losses in one phase
    (this plus a DMD term, say) share ONE rollout -- the dominant cost when the rollout is
    15-30 ODE steps. Concretely, this adapter usually TRIGGERS the sampling
    (``render`` -> ``decode`` -> ``rollout``) and a later ``dmd_kl`` in the same phase gets
    the identical tensor back, graph included. See ``_StepContext.rollout``.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout (its own or its phase's default). Params:
            ``view_indices`` (None -> the first ``num_cond_views``),
            ``init_coord_src``, ``width_px`` / ``height_px``, and the eight
            ``loss_weight_*`` entries forwarded to ``compute_img_recon_loss``.

    Returns:
        See ``compute_img_recon_loss``, plus ``num_views``.
    """
    params = lspec.params
    gen_name = _role_module(lspec=lspec)
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")

    rendered = ctx.render(
        rollout_name=rollout_name,
        view_indices=params["view_indices"],
        init_coord_src=params["init_coord_src"],
        width_px=params["width_px"],
        height_px=params["height_px"],
    )

    out = compute_img_recon_loss(
        tokenizer=ctx.gen(gen_name).pretrained_tokenizer,
        est_rgb=rendered["premultiplied_rgb"],  # (b, q', h, w, 3)
        gt_rgb=rendered["gt_rgb"],  # (b, q', h, w, 3)
        est_alpha=rendered["alpha"],  # (b, q', h, w, 1)
        gt_alpha=rendered["gt_alpha"],  # (b, q', h, w, 1)
        loss_weight_rgb=params["loss_weight_rgb"],
        loss_weight_rgb_l1=params["loss_weight_rgb_l1"],
        loss_weight_rgb_ssim=params["loss_weight_rgb_ssim"],
        loss_weight_rgb_lpips=params["loss_weight_rgb_lpips"],
        loss_weight_alpha=params["loss_weight_alpha"],
        loss_weight_alpha_l1=params["loss_weight_alpha_l1"],
        loss_weight_alpha_ssim=params["loss_weight_alpha_ssim"],
        loss_weight_alpha_lpips=params["loss_weight_alpha_lpips"],
    )
    out["num_views"] = float(len(rendered["view_indices"]))
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


#: Loss names whose resolved view sets have already been printed, so the report is once per
#: process rather than once per step. The resolved sets cannot be logged as metrics (they are
#: tuples, and `_compute_phase_loss` forwards every returned key to `self.log`), and they are not
#: derivable from the config either: `view_indices: null` resolves through the generator's
#: `num_cond_views`, which arrives from its `init_from` checkpoint. Same log-once shape as the
#: trainer's `_cond_resolution_warned`.
_REPORTED_JUDGE_VIEWS: T.Set[T.Tuple[str, str]] = set()


def _judge_render_size(lspec: spec_mod.LossSpec, judge: T.Any) -> T.Tuple[int, int, int]:
    """Resolve the render size for a judge whose ``width_px`` / ``height_px`` default to its own size.

    Shared by every judge adapter that renders AT the judge's resolution (``clip_similarity``,
    ``hpsv3``, ``pickscore``) rather than at the batch's (``fd``, ``paired_hps``, whose two sides must
    agree with each other instead). Extracted because the assert below is the contract that stops a
    config from paying a splat for detail it then invents, and three copies of a contract drift.

    Args:
        lspec: The loss being computed; reads ``params["width_px"]`` / ``params["height_px"]``.
        judge: The constructed judge, which must advertise an integer ``target_size``.

    Returns:
        ``(width_px, height_px, target_size)``, all ints.

    Raises:
        AssertionError: The judge advertises no integer ``target_size``, or the resolved size would
            upsample into it.
    """
    target_size = getattr(judge, "target_size", None)
    assert isinstance(target_size, int), (
        f"judge {lspec.judge!r} ({type(judge).__name__}) does not advertise an integer "
        f"`target_size`. Every judge must, so a config cannot silently upsample into it; see "
        f"JudgeSpec's conventions."
    )
    w_px = int(lspec.params["width_px"]) if lspec.params["width_px"] is not None else target_size
    h_px = int(lspec.params["height_px"]) if lspec.params["height_px"] is not None else target_size
    assert w_px >= target_size and h_px >= target_size, (
        f"loss {lspec.name!r} renders at {w_px}x{h_px} but judge {lspec.judge!r} resizes its input "
        f"up to {target_size}x{target_size}, so this UPSAMPLES into the judge and pays a splat for "
        f"detail that is invented. Render at >= {target_size}."
    )
    return w_px, h_px, target_size


def _render_for_judge(
    ctx: _StepContext,
    lspec: spec_mod.LossSpec,
    rollout_name: str,
    width_px: int,
    height_px: int,
) -> T.Tuple[T.Dict[str, torch.Tensor], int, str]:
    """Render the views a REFERENCE-FREE judge scores: delivered indices, or a synthesized camera set.

    Shared by ``hpsv3`` and ``pickscore``, which resolve their view set identically. NOT usable by
    ``clip_similarity`` (its two view sets must partition the delivered ones, so it has a complement
    default this does not) nor by ``paired_hps`` / ``fd`` (both need the ground truth that
    ``render_cameras`` does not carry, which is why those two have no ``cameras`` key at all).

    Args:
        ctx: Step context.
        lspec: The loss being computed; reads ``view_indices``, ``cameras``, ``init_coord_src``.
        rollout_name: The rollout to render from.
        width_px: Render width.
        height_px: Render height.

    Returns:
        ``(rendered, num_views, view_desc)`` -- the render dict, the per-sample view count, and a
        human-readable description of the view set for the once-per-process startup report.

    Raises:
        AssertionError: Neither or both of ``view_indices`` / ``cameras`` are set, which
            ``resolve_training_spec`` should already have rejected.
    """
    params = lspec.params
    # Exactly one of the two, enforced at startup by `_validate_references`, so this is an internal
    # invariant rather than a user-facing check -- kept because the adapter must not silently render
    # the wrong thing if that validation is ever loosened.
    scored_idx = params["view_indices"]
    camera_name = params["cameras"]
    assert (scored_idx is None) != (camera_name is None), (
        f"internal: loss {lspec.name!r} reached the adapter with view_indices={scored_idx!r} and "
        f"cameras={camera_name!r}; resolve_training_spec should have rejected that."
    )

    if camera_name is not None:
        # SYNTHESIZED poses: a different novel viewpoint every iteration, so there is no finite set
        # of views for the generator to satisfy. The render carries no `gt_rgb`/`gt_alpha`, which is
        # fine for a judge that scores an image against a PROMPT -- it never wanted a target.
        rendered = ctx.render_cameras(
            rollout_name=rollout_name,
            camera_name=camera_name,
            init_coord_src=params["init_coord_src"],
            width_px=width_px,
            height_px=height_px,
        )
        num_views = int(rendered["premultiplied_rgb"].shape[1])
        desc = f"synthesized set {camera_name!r} ({num_views} pose(s) per sample, redrawn each step)"
        return rendered, num_views, desc

    scored_idx = tuple(int(i) for i in scored_idx)
    # Range-checked against the sample's OWN delivered views by `ctx._view_indices`, which is correct
    # for a replayed sample too -- so no bounds check here.
    rendered = ctx.render(
        rollout_name=rollout_name,
        view_indices=scored_idx,
        init_coord_src=params["init_coord_src"],
        width_px=width_px,
        height_px=height_px,
    )
    return rendered, len(scored_idx), f"delivered views {list(scored_idx)}"


def _resolve_prompts(
    ctx: _StepContext,
    lspec: spec_mod.LossSpec,
    rollout_name: str,
    num_samples: int,
) -> T.List[str]:
    """The caption each rendered sample is scored against, one per SAMPLE (length ``b*g``).

    Shared by ``hpsv3`` and ``pickscore``. ONE prompt per sample, NOT per view: a caption describes
    an object, not a viewpoint, and each judge expands over its own view axis in the flatten order it
    uses.

    THE REPLAY CORRECTNESS ARGUMENT is the reason this is a function and not four inline lines. The
    record's ``text`` is read from the SAME rollout record the render came from, so a REPLAYED sample
    is scored against the caption it was GENERATED under rather than this batch's -- the same bug
    class ``compute_dmd_fake_flow_matching_loss`` warns about, and one that neither crashes nor shows
    up in a loss curve.

    Args:
        ctx: Step context.
        lspec: The loss being computed; reads ``prompt_source`` and ``fixed_prompt``.
        rollout_name: The rollout the render came from.
        num_samples: Leading dim of the render, i.e. ``b*group_size``.

    Returns:
        Length ``num_samples`` list of captions.

    Raises:
        RuntimeError: ``prompt_source="sample"`` but the rollout carries no captions.
        NotImplementedError: An unknown ``prompt_source`` that ``resolve_training_spec`` let through.
        AssertionError: The render is not a whole group multiple of the caption count.
    """
    prompt_source = lspec.params["prompt_source"]
    if prompt_source == "fixed":
        return [str(lspec.params["fixed_prompt"])] * num_samples
    if prompt_source != "sample":
        raise NotImplementedError(
            f"loss {lspec.name!r}: prompt_source={prompt_source!r} is not implemented; "
            f"resolve_training_spec should have rejected it."
        )

    # The record's `text` is (b,) -- per SAMPLE, unexpanded -- while the render is (b*g, ...),
    # exactly as `cond` and `rgbd` are. `ctx.rollout` is memoized under the rollout name, so this is
    # the same dict `ctx.render` used, buffer draw included.
    texts = ctx.rollout(rollout_name)["text"]  # (b,) list of str, or None
    if texts is None:
        raise RuntimeError(
            f"loss {lspec.name!r}: prompt_source='sample' but rollout {rollout_name!r} carries no "
            f"`text`. The released dataset loader (lito.datasets.obj_wdset) delivers no captions, so "
            f"use prompt_source='fixed' (as every released recipe does), or add a `text` field to "
            f"your own dataset's samples."
        )
    group_size, remainder = divmod(num_samples, len(texts))
    assert remainder == 0, (
        f"loss {lspec.name!r}: rollout {rollout_name!r} rendered {num_samples} samples from "
        f"{len(texts)} caption(s), which is not a whole group multiple. `text` must be (b,) while "
        f"the render is (b*group_size,)."
    )
    # `repeat_interleave` order, matching how `rollout` expands `cond_tokens` -- NOT tiling. A tile
    # would pair every prompt with the wrong sample at group_size > 1, silently.
    return [str(text) for text in texts for _ in range(group_size)]


@register("clip_similarity")
def _clip_similarity_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``CLIPSimilarityLoss``: resolves two view sets, then scores one against the other.

    Everything that knows about rollouts, cameras and config lives here; the judge itself sees
    only tensors. See documentation/reward-loss-design.md §1.

    THE SAME-POSE VARIANT IS A DIFFERENT LOSS TYPE: ``clip_similarity_same_view``, which scores each
    render against the ground truth at THAT camera instead of against the input photograph. It uses
    the same judge class (``pairing="same_view"``) and may name the same ``judges:`` entry, but every
    view-set statement below is inverted there -- see that adapter, and ``LOSS_META`` for why it is a
    sibling rather than a flag here.

    THE TWO VIEW SETS PARTITION THE DELIVERED VIEWS, and their defaults are the INVERSE of
    ``img_recon``'s -- which is the one thing about this loss a reader is likely to assume wrongly,
    so both resolved sets are printed once at startup:

      * ``reference_view_indices=None`` -> the views the SAMPLE was conditioned on, read from its
        own ``cond`` record rather than from ``ctx.cond_view_indices``. That distinction is
        load-bearing for replay: a buffered sample carries the indices IT was generated with, and
        ``cond_view_indices`` would describe the CURRENT batch instead -- scoring one object's
        render against another object's conditioning.
      * ``view_indices=None`` -> the complement, i.e. every delivered view the generator did NOT
        see. Those are exactly the views with no usable ground truth, which is why this loss
        exists.

    RESOLUTION. The scored views are rendered at the judge's own ``target_size`` by default, not
    at ``img_recon``'s size. No render is shareable here (``img_recon`` owns view ``[0]``, this owns
    the complement), so the second splat is irreducible either way and its cost is ~quadratic in
    resolution. The GT reference is taken at the batch's NATIVE resolution and NOT resized:
    ``_resize_views`` is bilinear without antialias, while the judge's own preprocessing is bicubic
    WITH antialias, so deferring the downsample to the judge is strictly better -- and free, since
    the reference costs no splat.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout on the ``generator`` role and a ``judge``. Params:
            ``reference``, ``reference_view_indices``, ``view_indices``, ``init_coord_src``,
            ``width_px`` / ``height_px``, and the three forwarded to the judge's ``forward``
            (``view_reduction``, ``margin``, ``use_grad_checkpointing``).

    Returns:
        The judge's dict (``loss`` plus detached scalars), plus ``num_views`` /
        ``num_reference_views``.
    """
    params = lspec.params
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    judge = ctx.judge(lspec.judge)

    w_px, h_px, target_size = _judge_render_size(lspec=lspec, judge=judge)

    # ---- resolve the two view sets -------------------------------------------
    sample = ctx.rollout(rollout_name)
    num_delivered = int(sample["rgbd"]["rgb"].size(1))
    # The sample's OWN conditioning selection; correct for a replayed sample too.
    cond_idx = tuple(int(i) for i in sample["cond"]["view_indices"])

    ref_idx = params["reference_view_indices"]
    ref_idx = cond_idx if ref_idx is None else tuple(int(i) for i in ref_idx)
    scored_idx = params["view_indices"]
    if scored_idx is None:
        cond_set = set(cond_idx)
        scored_idx = tuple(i for i in range(num_delivered) if i not in cond_set)
    else:
        scored_idx = tuple(int(i) for i in scored_idx)

    assert scored_idx, (
        f"loss {lspec.name!r} has no views to score: the generator conditions on {list(cond_idx)} and the "
        f"dataloader delivers {num_delivered} view(s), so the complement is empty. Raise "
        f"`num_cond_views` / `num_sphere_views` in the data config so there are unseen views to "
        f"score, or set `view_indices` explicitly to overlap the conditioning ones."
    )
    assert ref_idx, f"loss {lspec.name!r} has no reference views; `reference_view_indices` resolved to empty."

    if ctx.trainer.global_rank == 0:
        report_key = (lspec.phase, lspec.name)
        if report_key not in _REPORTED_JUDGE_VIEWS:
            _REPORTED_JUDGE_VIEWS.add(report_key)
            print(
                f"[multi] {lspec.phase}/{lspec.name} ({lspec.loss_type}): reference={params['reference']} "
                f"views {list(ref_idx)} vs scored views {list(scored_idx)} of {num_delivered} delivered, "
                f"rendered at {w_px}x{h_px} for judge {lspec.judge!r} (target_size={target_size})",
                flush=True,
            )

    # ---- the scored side: a render that carries gradient ----------------------
    rendered = ctx.render(
        rollout_name=rollout_name,
        view_indices=scored_idx,
        init_coord_src=params["init_coord_src"],
        width_px=w_px,
        height_px=h_px,
    )

    # ---- the reference side -----------------------------------------------
    if params["reference"] == "gt":
        # The input photograph, at native resolution: no splat, no resize. See the docstring.
        # `gt_views` returns STRAIGHT rgb because premultiplying is one-way, so premultiply here
        # -- the judge wants premultiplied rgb + alpha, which is stable at the object edge where
        # dividing back out would not be.
        gt = ctx.gt_views(rollout_name=rollout_name, view_indices=ref_idx)
        ref_rgb = gt["straight_rgb"] * gt["alpha"]  # (b*g, qa, h, w, 3) premultiplied, no grad
        ref_alpha = gt["alpha"]  # (b*g, qa, h, w, 1)
    elif params["reference"] == "render":
        # Our own render at the reference pose, so both sides live in the SPLAT domain and the
        # cross-domain style penalty cancels. DETACHED, and that is not an optimization: both
        # sides are otherwise functions of the same latent, so the loss could be reduced by
        # moving the ANCHOR toward the scored views instead of the scored views toward the
        # anchor -- collapsing every view onto a mutually-agreeing but arbitrary appearance.
        # Detaching makes the anchor a fixed target, which is what "reference" means.
        ref = ctx.render(
            rollout_name=rollout_name,
            view_indices=ref_idx,
            init_coord_src=params["init_coord_src"],
            width_px=w_px,
            height_px=h_px,
        )
        ref_rgb = ref["premultiplied_rgb"].detach()  # (b*g, qa, h, w, 3)
        ref_alpha = ref["alpha"].detach()  # (b*g, qa, h, w, 1)
    else:
        raise NotImplementedError(
            f"reference must be 'gt' or 'render', got {params['reference']!r} "
            f"(resolve_training_spec should have rejected that)"
        )

    out = judge(
        premultiplied_rgb_ref=ref_rgb,  # (b*g, qa, h, w, 3)
        alpha_ref=ref_alpha,  # (b*g, qa, h, w, 1)
        premultiplied_rgb=rendered["premultiplied_rgb"],  # (b*g, qb, h, w, 3) grad-carrying
        alpha=rendered["alpha"],  # (b*g, qb, h, w, 1)
        # The judge's own default, passed explicitly so this adapter and
        # `_clip_similarity_same_view_from_context` state their difference in the same place. Not a
        # config key on either: a loss type IS a pairing, since the two want opposite things of
        # `view_indices` / `reference*` / `width_px` -- see `LOSS_META["clip_similarity_same_view"]`.
        pairing="cross_view",
        # Hard-coded, deliberately not a config key: `_compute_phase_loss` forwards every returned
        # key to `self.log`, so a `per_sample` (b,) loss would break logging. The judge keeps the
        # mode for a future best-of-k / GRPO adapter.
        reduction="mean",
        view_reduction=params["view_reduction"],
        margin=params["margin"],
        use_grad_checkpointing=params["use_grad_checkpointing"],
    )
    out = _keep_scalars(out)
    out["num_views"] = float(len(scored_idx))
    out["num_reference_views"] = float(len(ref_idx))
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


@register("hpsv3")
def _hpsv3_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``HPSv3Loss``: renders a view set and scores it against a text prompt.

    Structurally ``_clip_similarity_from_context`` with the entire reference side removed and
    prompt resolution added. See documentation/reward-loss-design.md §1 for the three-layer shape, and §5
    for why the two judges' ``forward`` signatures are deliberately NOT unified.

    NO CONDITIONING VIEWS ARE READ. ``clip_similarity`` resolves the sample's own ``cond`` record
    because its two view sets must PARTITION the delivered views -- otherwise it compares a view to
    itself and scores ~1.0. HPSv3 is reference-free, so nothing here needs to know what the
    generator conditioned on: scoring a conditioning view is meaningful, just less useful than
    scoring one with no ground truth. Hence ``view_indices`` is REQUIRED rather than defaulting to
    the complement, and it is ``resolve_training_spec`` that rejects a missing one, so the error
    arrives at startup instead of after the first rollout.

    WHAT THIS COSTS. A third splat in the shipped recipe. ``ctx.render``'s memo key is
    ``(rollout, init_coord_src, view_indices, w, h)``, and this loss renders at the judge's 448
    while ``img_recon`` owns view [0] at 518 and ``clip_similarity`` owns the complement at 252 --
    three distinct keys. ``{phase}/num_renders`` reports it, and going 2 -> 3 there is expected, not
    a bug.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout on the ``generator`` role and a ``judge``. Params:
            ``view_indices`` (required), ``init_coord_src``, ``width_px`` / ``height_px``,
            ``prompt_source`` / ``fixed_prompt``, and the six forwarded to the judge's ``forward``
            (``view_reduction``, ``margin``, ``resample_mode``, ``antialias``,
            ``use_per_layer_grad_checkpoint``, ``use_forward_grad_checkpoint``).

    Returns:
        The judge's dict (``loss`` plus detached scalars), plus ``num_views``.
    """
    params = lspec.params
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    judge = ctx.judge(lspec.judge)

    w_px, h_px, target_size = _judge_render_size(lspec=lspec, judge=judge)
    rendered, num_views, view_desc = _render_for_judge(
        ctx=ctx,
        lspec=lspec,
        rollout_name=rollout_name,
        width_px=w_px,
        height_px=h_px,
    )

    # (b*g,): `ctx.render` already expanded the conditioning by `group_size`, so a per-SAMPLE prompt
    # list is this long. One prompt per sample, NOT per view -- the judge expands over its own view
    # axis, matching the flatten order it uses.
    num_samples = int(rendered["premultiplied_rgb"].shape[0])
    prompts = _resolve_prompts(ctx=ctx, lspec=lspec, rollout_name=rollout_name, num_samples=num_samples)
    prompt_source = params["prompt_source"]

    if ctx.trainer.global_rank == 0:
        report_key = (lspec.phase, lspec.name)
        if report_key not in _REPORTED_JUDGE_VIEWS:
            _REPORTED_JUDGE_VIEWS.add(report_key)
            print(
                f"[multi] {lspec.phase}/{lspec.name} ({lspec.loss_type}): scoring {view_desc} "
                f"rendered at {w_px}x{h_px} for judge {lspec.judge!r} (target_size={target_size}), "
                f"prompt_source={prompt_source!r} ({num_samples} prompt(s))",
                flush=True,
            )
    out = judge(
        premultiplied_rgb=rendered["premultiplied_rgb"],  # (b*g, q, h, w, 3) grad-carrying
        alpha=rendered["alpha"],  # (b*g, q, h, w, 1)
        prompts=prompts,  # (b*g,)
        # Hard-coded, deliberately not a config key: `_compute_phase_loss` forwards every returned
        # key to `self.log`, so a `per_sample` (b,) loss would break logging. The judge keeps the
        # mode for a future best-of-k / GRPO adapter.
        reduction="mean",
        view_reduction=params["view_reduction"],
        margin=params["margin"],
        resample_mode=params["resample_mode"],
        antialias=params["antialias"],
        use_per_layer_grad_checkpoint=params["use_per_layer_grad_checkpoint"],
        use_forward_grad_checkpoint=params["use_forward_grad_checkpoint"],
    )
    out = _keep_scalars(out)
    out["num_views"] = float(num_views)
    # Walks the 7B judge, unlike every other caller of this helper -- see its docstring. A probe
    # iteration therefore costs the judge ~3x a normal one.
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


@register("pickscore")
def _pickscore_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``PickScoreLoss``: renders a view set and scores it against a text prompt.

    ``_hpsv3_from_context`` with a different judge signature, and deliberately nothing more: the two
    losses resolve their views and their prompts through the SAME three helpers
    (``_judge_render_size`` / ``_render_for_judge`` / ``_resolve_prompts``), so the replay-correct
    caption pairing and the no-upsample contract cannot drift between them. What differs is only what
    the judge's ``forward`` takes -- one checkpointing knob instead of two, and no ``resample_mode`` /
    ``antialias``, because PickScore resizes with a fixed bicubic+antialias rather than through a
    vendored preprocessor whose default aliases.

    REFERENCE-FREE, like ``hpsv3``: no conditioning views are read, ``view_indices`` is REQUIRED
    (there is no complement to default to), and ``cameras`` is available because a prompt needs no
    ground truth.

    WHAT THIS COSTS relative to ``hpsv3``: 1.84 GiB of resident bf16 weights instead of ~16.6, and an
    image tower over ``b*q`` 224px images instead of a 7B trunk over ``b*q`` ~900-token sequences.
    The SPLAT is the same price either way, and is usually the larger term once the judge is this
    small -- so if this loss and ``clip_similarity`` agree on ``(view_indices, width_px, height_px,
    init_coord_src)`` they share one render, and it is worth arranging that they do.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout on the ``generator`` role and a ``judge``. Params:
            ``view_indices`` (or ``cameras``), ``init_coord_src``, ``width_px`` / ``height_px``,
            ``prompt_source`` / ``fixed_prompt``, and the three forwarded to the judge's ``forward``
            (``view_reduction``, ``margin``, ``use_grad_checkpointing``).

    Returns:
        The judge's dict (``loss`` plus detached ``pickscore_*`` scalars), plus ``num_views``.
    """
    params = lspec.params
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    judge = ctx.judge(lspec.judge)

    w_px, h_px, target_size = _judge_render_size(lspec=lspec, judge=judge)
    rendered, num_views, view_desc = _render_for_judge(
        ctx=ctx,
        lspec=lspec,
        rollout_name=rollout_name,
        width_px=w_px,
        height_px=h_px,
    )

    # (b*g,) -- one prompt per SAMPLE, not per view; the judge expands over its own view axis.
    num_samples = int(rendered["premultiplied_rgb"].shape[0])
    prompts = _resolve_prompts(ctx=ctx, lspec=lspec, rollout_name=rollout_name, num_samples=num_samples)

    if ctx.trainer.global_rank == 0:
        report_key = (lspec.phase, lspec.name)
        if report_key not in _REPORTED_JUDGE_VIEWS:
            _REPORTED_JUDGE_VIEWS.add(report_key)
            print(
                f"[multi] {lspec.phase}/{lspec.name} ({lspec.loss_type}): scoring {view_desc} "
                f"rendered at {w_px}x{h_px} for judge {lspec.judge!r} (target_size={target_size}), "
                f"prompt_source={params['prompt_source']!r} ({num_samples} prompt(s))",
                flush=True,
            )

    out = judge(
        premultiplied_rgb=rendered["premultiplied_rgb"],  # (b*g, q, h, w, 3) grad-carrying
        alpha=rendered["alpha"],  # (b*g, q, h, w, 1)
        prompts=prompts,  # (b*g,)
        # Hard-coded, deliberately not a config key: `_compute_phase_loss` forwards every returned
        # key to `self.log`, so a `per_sample` (b,) loss would break logging. The judge keeps the
        # mode for a future best-of-k / GRPO adapter.
        reduction="mean",
        view_reduction=params["view_reduction"],
        margin=params["margin"],
        use_grad_checkpointing=params["use_grad_checkpointing"],
    )
    out = _keep_scalars(out)
    out["num_views"] = float(num_views)
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


def _render_paired_for_judge(
    ctx: _StepContext,
    lspec: spec_mod.LossSpec,
    judge: T.Any,
    rollout_name: str,
) -> T.Tuple[T.Dict[str, torch.Tensor], T.Tuple[int, ...], int, int, int]:
    """Render the views a PAIRED judge scores, with the matched ground truth, at the BATCH's size.

    Shared by ``paired_hps``, ``paired_pickscore`` and ``clip_similarity_same_view``, which resolve
    their render identically. "PAIRED" here means only "our render and the ground truth at the SAME
    camera" -- what each loss then does with the two sides differs (a Bradley-Terry difference of two
    preference scores for the first two, a cosine similarity for the third).

    ONE ``ctx.render`` CALL GIVES BOTH SIDES, and that is the whole reason a paired loss is cheap
    enough to run: ``render`` already returns ``gt_rgb`` / ``gt_alpha`` **premultiplied and
    dtype-matched** alongside the estimate, at the same cameras and the same size. So unlike
    ``_clip_similarity_from_context`` -- whose reference views are a DIFFERENT set from its scored
    views, forcing a separate ``ctx.gt_views`` call and a manual premultiply -- this reaches for
    nothing extra and pays exactly one splat. Same camera means same memo key.

    RESOLUTION IS THE INVERSE OF THE ABSOLUTE JUDGES', deliberately. ``width_px: null`` here means the
    BATCH's resolution, not the judge's ``target_size``: at the judge's size the GT would be
    bilinear-downsampled by ``_resize_views`` with NO antialias (``gt_resize_antialias`` defaults
    false) while our render rasterizes natively, so the REFERENCE is the aliased image, its score is
    biased DOWN on exactly the axis a preference model reads (and its EMBEDDING is displaced on
    exactly the axis a similarity judge measures), and the loss is systematically too easy with a
    perfectly plausible curve. At native resolution ``gt_views`` skips the resize entirely and both
    sides reach the judge through its own bicubic+antialias.

    NO ``cameras`` BRANCH, unlike ``_render_for_judge``: ``render_cameras`` omits
    ``gt_rgb``/``gt_alpha``, so there is no reference at a synthesized pose. Enforced by the absence of
    the key from both losses' ``param_keys``, which makes it a startup error rather than a runtime one.

    Args:
        ctx: Step context.
        lspec: The loss being computed; reads ``view_indices``, ``init_coord_src``, ``width_px`` /
            ``height_px``.
        judge: The constructed judge, which must advertise an integer ``target_size``.
        rollout_name: The rollout to render from.

    Returns:
        ``(rendered, scored_idx, target_size, rendered_width, rendered_height)``.

    Raises:
        AssertionError: The judge advertises no integer ``target_size``, ``view_indices`` is missing,
            or the resolved render would upsample into the judge.
    """
    params = lspec.params
    target_size = getattr(judge, "target_size", None)
    assert isinstance(target_size, int), (
        f"judge {lspec.judge!r} ({type(judge).__name__}) does not advertise an integer "
        f"`target_size`. Every judge must, so a config cannot silently upsample into it; see "
        f"JudgeSpec's conventions."
    )
    # None -> the BATCH's resolution (what `ctx.render` does with None), NOT the judge's target_size.
    w_px = int(params["width_px"]) if params["width_px"] is not None else None
    h_px = int(params["height_px"]) if params["height_px"] is not None else None

    scored_idx = params["view_indices"]
    assert scored_idx is not None, (
        f"internal: loss {lspec.name!r} reached the adapter with view_indices=None; "
        f"resolve_training_spec should have rejected that."
    )
    scored_idx = tuple(int(i) for i in scored_idx)

    # Range-checked against the sample's OWN delivered views by `ctx._view_indices`, which is correct
    # for a replayed sample too -- so no bounds check here.
    rendered = ctx.render(
        rollout_name=rollout_name,
        view_indices=scored_idx,
        init_coord_src=params["init_coord_src"],
        width_px=w_px,
        height_px=h_px,
    )
    est_rgb = rendered["premultiplied_rgb"]  # (b*g, q, h, w, 3) grad-carrying
    # The assert AFTER the render, unlike the absolute judges': with `width_px: null` the resolved size
    # is not knowable until the batch has been seen, so this is a first-step check rather than a
    # config-time one. Both directions bias the reference rather than merely wasting a splat -- an
    # upsampled GT is interpolated (soft) while the render rasterizes real detail, so the reference's
    # score falls.
    rendered_w, rendered_h = int(est_rgb.shape[-2]), int(est_rgb.shape[-3])
    assert rendered_w >= target_size and rendered_h >= target_size, (
        f"loss {lspec.name!r} renders at {rendered_w}x{rendered_h} but judge {lspec.judge!r} resizes "
        f"its input up to {target_size}x{target_size}. That UPSAMPLES into the judge, and here it does "
        f"more than waste a splat: the ground-truth reference is interpolated by `_resize_views` while "
        f"our render is rasterized natively, so the REFERENCE loses detail and its score is biased "
        f"down -- a systematically too-easy loss with a plausible curve. Raise the dataloader's "
        f"`target_width_px` / `target_height_px` to >= {target_size}, or set this loss's `width_px` / "
        f"`height_px` explicitly if you accept that bias."
    )
    return rendered, scored_idx, target_size, rendered_w, rendered_h


@register("paired_hps")
def _paired_hps_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``PairedHPSv3Loss``: renders a view set and scores it against the GT at the SAME camera.

    ONE ``ctx.render`` CALL GIVES BOTH SIDES, and that is the whole reason this loss is cheap enough
    to run: ``render`` already returns ``gt_rgb`` / ``gt_alpha`` **premultiplied and dtype-matched**
    alongside the estimate, at the same cameras and the same size. So unlike
    ``_clip_similarity_from_context`` -- whose reference views are a DIFFERENT set from its scored
    views, forcing a separate ``ctx.gt_views`` call and a manual premultiply -- this adapter reaches
    for nothing extra and pays exactly one splat. Same camera means same memo key.

    Two properties fall out of that for free:

      * ``group_size > 1`` works and is meaningful. ``gt_views`` repeat_interleaves the GT by ``g``,
        so copy ``j`` of sample ``i`` is paired against sample ``i``'s own GT, and all ``g`` copies
        share one reference -- a group-relative comparison against a common baseline.
      * A REPLAYED sample is paired correctly. ``gt_views`` takes cameras and images from the
        SAMPLE's own ``rgbd`` bundle, so a buffered latent is scored against the ground truth of the
        object it encodes rather than the current batch's.

    RESOLUTION IS THE INVERSE OF ``hpsv3``'s, deliberately -- see ``LOSS_META["paired_hps"]``. The
    default renders at the batch's native resolution so that BOTH sides reach the judge's 448 through
    the judge's own bicubic+antialias resize. Asking for 448 here instead would have ``gt_views``
    bilinear-downsample the GT with no antialias while the render rasterizes natively, biasing
    ``miu_ref`` down on exactly the axis HPSv3 scores.

    NO ``cameras`` BRANCH, unlike ``_hpsv3_from_context``: ``render_cameras`` omits
    ``gt_rgb``/``gt_alpha``, so there is no reference at a synthesized pose. Enforced by the absence
    of the key from ``param_keys``, which makes it a startup error rather than a runtime one.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout on the ``generator`` role and a ``judge``. Params:
            ``view_indices`` (required), ``init_coord_src``, ``width_px`` / ``height_px``,
            ``prompt_source`` / ``fixed_prompt``, and the eight forwarded to the judge's ``forward``.

    Returns:
        The judge's dict (``loss`` plus detached ``paired_hps_*`` scalars), plus ``num_views``.
    """
    params = lspec.params
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    judge = ctx.judge(lspec.judge)

    rendered, scored_idx, target_size, rendered_w, rendered_h = _render_paired_for_judge(
        ctx=ctx,
        lspec=lspec,
        judge=judge,
        rollout_name=rollout_name,
    )
    est_rgb = rendered["premultiplied_rgb"]  # (b*g, q, h, w, 3) grad-carrying

    # ---- prompts -------------------------------------------------------------
    # ONE list, passed to BOTH sides. Not two: HPSv3 was trained on pairs sharing a prompt, so the
    # difference of two miu's is a calibrated preference only under one caption -- and the judge
    # asserts the two lists are equal, so this is the code that keeps that true rather than a
    # coincidence. (b*g,) because `ctx.render` already expanded by `group_size`.
    num_samples = int(est_rgb.shape[0])
    prompt_source = params["prompt_source"]
    if prompt_source == "fixed":
        prompts = [str(params["fixed_prompt"])] * num_samples
    else:
        # `prompt_source: "sample"` is rejected by resolve_training_spec. Note it is doubly unsafe on
        # THIS loss: per-object captions are fine against a paired GT reference, but the moment the
        # reference becomes an unrelated image they force either a reference penalized on Text
        # Alignment or two different prompts, which leaves the Bradley-Terry regime entirely.
        raise NotImplementedError(
            f"loss {lspec.name!r}: prompt_source={prompt_source!r} is not implemented; "
            f"resolve_training_spec should have rejected it."
        )

    if ctx.trainer.global_rank == 0:
        report_key = (lspec.phase, lspec.name)
        if report_key not in _REPORTED_JUDGE_VIEWS:
            _REPORTED_JUDGE_VIEWS.add(report_key)
            print(
                f"[multi] {lspec.phase}/{lspec.name} ({lspec.loss_type}): scoring delivered views "
                f"{list(scored_idx)} against the GT at the SAME cameras, rendered at "
                f"{rendered_w}x{rendered_h} for judge {lspec.judge!r} (target_size={target_size}), "
                f"prompt_source={prompt_source!r} ({num_samples} prompt(s))",
                flush=True,
            )

    out = judge(
        # The GT at the same cameras and the same size, straight out of the one render. Already
        # premultiplied and dtype-matched by `ctx.render`, so nothing to do here.
        premultiplied_rgb_ref=rendered["gt_rgb"],  # (b*g, q, h, w, 3) no grad
        alpha_ref=rendered["gt_alpha"],  # (b*g, q, h, w, 1)
        prompts_ref=prompts,  # (b*g,) the SAME list -- see above
        premultiplied_rgb=est_rgb,  # (b*g, q, h, w, 3) grad-carrying
        alpha=rendered["alpha"],  # (b*g, q, h, w, 1)
        prompts=prompts,  # (b*g,)
        # Hard-coded, deliberately not a config key: `_compute_phase_loss` forwards every returned
        # key to `self.log`, so a `per_sample` (b,) loss would break logging. The judge keeps the
        # mode for a future best-of-k / GRPO adapter.
        reduction="mean",
        view_reduction=params["view_reduction"],
        margin=params["margin"],
        beta=params["beta"],
        resample_mode=params["resample_mode"],
        antialias=params["antialias"],
        use_per_layer_grad_checkpoint=params["use_per_layer_grad_checkpoint"],
        use_forward_grad_checkpoint=params["use_forward_grad_checkpoint"],
    )
    out = _keep_scalars(out)
    out["num_views"] = float(len(scored_idx))
    # Walks the 7B judge, like `hpsv3` -- but only the SCORED side, since the reference contributes no
    # graph for the backward to walk.
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


@register("paired_pickscore")
def _paired_pickscore_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``PairedPickScoreLoss``: PickScore's own pairwise objective against the GT render.

    ``_paired_hps_from_context`` with a different judge signature, and nothing more: both resolve
    their render through ``_render_paired_for_judge``, so the one-splat-gives-both-sides property, the
    native-resolution default and the reference-bias assert cannot drift between them. See that helper
    for why ``width_px: null`` means the BATCH's resolution here and the judge's ``target_size`` on the
    ABSOLUTE ``pickscore``.

    ONE DIFFERENCE FROM ``paired_hps`` THAT IS DELIBERATE: ``prompt_source: "sample"`` is SUPPORTED
    here, through the shared ``_resolve_prompts``. Per-object captions are safe for a paired
    comparison -- both sides are scored under the SAME caption (one list, passed twice), so the
    arbitrary per-prompt offset that makes an absolute preference score uncomparable across objects
    cancels exactly in the difference. ``PairedHPSv3Loss``'s own docstring anticipates this ("what
    makes per-object captions safe here"); that adapter simply never wired it up.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout on the ``generator`` role and a ``judge``. Params:
            ``view_indices`` (required), ``init_coord_src``, ``width_px`` / ``height_px``,
            ``prompt_source`` / ``fixed_prompt``, and the three forwarded to the judge's ``forward``
            (``view_reduction``, ``target_preference``, ``use_grad_checkpointing``).

    Returns:
        The judge's dict (``loss`` plus detached ``paired_pickscore_*`` scalars), plus ``num_views``.
    """
    params = lspec.params
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    judge = ctx.judge(lspec.judge)

    rendered, scored_idx, target_size, rendered_w, rendered_h = _render_paired_for_judge(
        ctx=ctx,
        lspec=lspec,
        judge=judge,
        rollout_name=rollout_name,
    )
    est_rgb = rendered["premultiplied_rgb"]  # (b*g, q, h, w, 3) grad-carrying

    # ONE list, passed to BOTH sides. Not two: the two-way softmax compares two images under ONE
    # prompt, so this is the code that keeps the judge's `prompts_ref == prompts` assert true rather
    # than a coincidence. (b*g,) because `ctx.render` already expanded by `group_size`.
    num_samples = int(est_rgb.shape[0])
    prompts = _resolve_prompts(ctx=ctx, lspec=lspec, rollout_name=rollout_name, num_samples=num_samples)

    if ctx.trainer.global_rank == 0:
        report_key = (lspec.phase, lspec.name)
        if report_key not in _REPORTED_JUDGE_VIEWS:
            _REPORTED_JUDGE_VIEWS.add(report_key)
            print(
                f"[multi] {lspec.phase}/{lspec.name} ({lspec.loss_type}): scoring delivered views "
                f"{list(scored_idx)} against the GT at the SAME cameras, rendered at "
                f"{rendered_w}x{rendered_h} for judge {lspec.judge!r} (target_size={target_size}), "
                f"prompt_source={params['prompt_source']!r} ({num_samples} prompt(s)), "
                f"target_preference={params['target_preference']}",
                flush=True,
            )

    out = judge(
        # The GT at the same cameras and the same size, straight out of the one render. Already
        # premultiplied and dtype-matched by `ctx.render`, so nothing to do here.
        premultiplied_rgb_ref=rendered["gt_rgb"],  # (b*g, q, h, w, 3) no grad
        alpha_ref=rendered["gt_alpha"],  # (b*g, q, h, w, 1)
        prompts_ref=prompts,  # (b*g,) the SAME list -- see above
        premultiplied_rgb=est_rgb,  # (b*g, q, h, w, 3) grad-carrying
        alpha=rendered["alpha"],  # (b*g, q, h, w, 1)
        prompts=prompts,  # (b*g,)
        # Hard-coded, deliberately not a config key: `_compute_phase_loss` forwards every returned
        # key to `self.log`, so a `per_sample` (b,) loss would break logging. The judge keeps the
        # mode for a future best-of-k / GRPO adapter.
        reduction="mean",
        view_reduction=params["view_reduction"],
        target_preference=params["target_preference"],
        use_grad_checkpointing=params["use_grad_checkpointing"],
    )
    out = _keep_scalars(out)
    out["num_views"] = float(len(scored_idx))
    # The SCORED side only, since the reference contributes no graph for the backward to walk.
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


@register("clip_similarity_same_view")
def _clip_similarity_same_view_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``CLIPSimilarityLoss`` with ``pairing="same_view"``: render vs GT at the SAME camera.

    THE SAME JUDGE CLASS AS ``clip_similarity``, asking the opposite question, so read that adapter
    first and then invert every view-set statement in it. There the two sides are DISJOINT (the input
    photograph anchors views with no ground truth); here they are the SAME poses, and the whole point
    is the ground truth those poses carry. A recipe running both may point them at ONE ``judges:``
    entry -- one 400M-1B encoder, no ``_SHAREABLE_JUDGE_MODULES`` entry required, because it is
    literally one class.

    STRUCTURALLY ``_paired_pickscore_from_context`` WITH THE PROMPTS REMOVED, which is why it resolves
    its render through ``_render_paired_for_judge`` rather than through ``_judge_render_size`` +
    ``ctx.render`` + ``ctx.gt_views`` the way ``clip_similarity`` does. That buys four properties, and
    all four are the helper's rather than this function's:

      * ONE splat, giving both sides at the same cameras, premultiplied and dtype-matched.
      * The BATCH's native resolution by default, so neither side is pre-resized before the encoder's
        own bicubic+antialias. Asking for the judge's ``target_size`` instead would alias the GT and
        nothing else -- a reference displaced in embedding space, and a silently too-easy loss.
      * A REPLAYED sample is paired against the ground truth of the object it encodes, not this
        batch's, because ``gt_views`` reads the sample's own ``rgbd`` bundle.
      * ``group_size > 1`` works: the GT is repeat_interleaved, so all ``g`` copies of a sample share
        one reference.

    NO ``.detach()`` DECISION HERE, unlike ``clip_similarity``'s ``reference: "render"`` branch. The
    reference is data, so it carries no graph at all and ``CLIPSimilarityLoss._embed`` routes it
    through ``no_grad`` on its own -- the anchor cannot be dragged toward the scored views because
    there is nothing to drag.

    WHAT THIS OVERLAPS. At views with ground truth ``img_recon`` is already supervising, and its LPIPS
    term is the sharper perceptual signal; see ``LOSS_META["clip_similarity_same_view"]`` for why this
    is an ablation partner for that term rather than an addition to it. If both are in one phase over
    the same views, note they share the render only when their sizes agree -- ``img_recon``'s
    ``width_px`` defaults to the batch's too, so by default they do.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout on the ``generator`` role and a ``judge``. Params:
            ``view_indices`` (required), ``init_coord_src``, ``width_px`` / ``height_px``, and the
            three forwarded to the judge's ``forward`` (``view_reduction``, ``margin``,
            ``use_grad_checkpointing``).

    Returns:
        The judge's dict (``loss`` plus detached ``similarity*`` scalars), plus ``num_views``.
    """
    params = lspec.params
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    judge = ctx.judge(lspec.judge)

    rendered, scored_idx, target_size, rendered_w, rendered_h = _render_paired_for_judge(
        ctx=ctx,
        lspec=lspec,
        judge=judge,
        rollout_name=rollout_name,
    )

    if ctx.trainer.global_rank == 0:
        report_key = (lspec.phase, lspec.name)
        if report_key not in _REPORTED_JUDGE_VIEWS:
            _REPORTED_JUDGE_VIEWS.add(report_key)
            print(
                f"[multi] {lspec.phase}/{lspec.name} ({lspec.loss_type}): scoring delivered views "
                f"{list(scored_idx)} against the GT at the SAME cameras, pairwise, rendered at "
                f"{rendered_w}x{rendered_h} for judge {lspec.judge!r} (target_size={target_size})",
                flush=True,
            )

    out = judge(
        # The GT at the same cameras and the same size, straight out of the one render. Already
        # premultiplied and dtype-matched by `ctx.render`, so nothing to do here -- and in the same
        # view ORDER as the estimate, which is what makes the diagonal the right pairing.
        premultiplied_rgb_ref=rendered["gt_rgb"],  # (b*g, q, h, w, 3) no grad
        alpha_ref=rendered["gt_alpha"],  # (b*g, q, h, w, 1)
        premultiplied_rgb=rendered["premultiplied_rgb"],  # (b*g, q, h, w, 3) grad-carrying
        alpha=rendered["alpha"],  # (b*g, q, h, w, 1)
        # THE ONE LINE THAT DISTINGUISHES THIS LOSS FROM `clip_similarity`. Hard-coded rather than a
        # config key: a loss type IS a pairing here, and making it settable would recreate the
        # four-keys-flip-on-a-fifth problem `LOSS_META` explains at length.
        pairing="same_view",
        # Hard-coded, deliberately not a config key: `_compute_phase_loss` forwards every returned
        # key to `self.log`, so a `per_sample` (b,) loss would break logging. The judge keeps the
        # mode for a future best-of-k / GRPO adapter.
        reduction="mean",
        view_reduction=params["view_reduction"],
        margin=params["margin"],
        use_grad_checkpointing=params["use_grad_checkpointing"],
    )
    out = _keep_scalars(out)
    out["num_views"] = float(len(scored_idx))
    # The SCORED side only, since the reference contributes no graph for the backward to walk.
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


#: `(phase, loss)` pairs whose resolved render size has already been warned about, so an
#: upsample-into-the-encoder is reported once per process rather than once per step. Same
#: log-once shape as `_REPORTED_JUDGE_VIEWS`, kept separate because it is a WARNING rather than a
#: report and the two fire under different conditions.
_REPORTED_FD_UPSAMPLE: T.Set[T.Tuple[str, str]] = set()


@register("fd")
def _fd_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``FDLoss``: renders a view set and matches its feature distribution to the GT's.

    The DISTRIBUTIONAL term. It asks that the SET of rendered views have the same feature-space
    mean and covariance as the SET of ground-truth renders -- no per-sample target, which is what
    separates it from ``img_recon``, from ``clip_similarity`` (input view vs novel view of the same
    object) and from ``hpsv3`` (human preference on one image).

    ONE ``ctx.render`` CALL GIVES BOTH SIDES. That is not just convenient: ``fd_loss.py``'s
    reference is recomputed every step from the SAME cameras and the same conditioning precisely to
    cancel camera-distribution drift, so taking the ground truth from anywhere else would put a
    pose difference into a loss that is supposed to measure appearance.

    EVERY VIEW IS ONE SAMPLE OF THE DISTRIBUTION. The ``(b, q) -> (b*q)`` flatten below IS the
    reduction, so at ``batch_size: 1`` with 4 views this contributes 4 rows per rank per step
    against a ``d = 1024-2048`` covariance -- ``FeatureQueue``'s running EMA carries the rest of the
    estimate, and ``ema_beta`` is therefore the real window on this loss.

    NO ``compute_*`` HELPER, unlike the latent losses: for a judge loss the objective already lives
    one layer down in an ``nn.Module`` (``documentation/reward-loss-design.md`` 1), so all that is left here
    is a reshape and a channel pick -- the same shape as ``_clip_similarity_from_context`` and
    ``_hpsv3_from_context``.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires a rollout WITH gradient on the ``generator`` role and a ``judge``.
            Params: ``channels``, ``view_indices``, ``init_coord_src``, ``width_px`` /
            ``height_px``, ``use_grad_checkpointing``.

    Returns:
        The judge's dict (``loss`` plus detached per-layer FDs), plus ``num_views`` and
        ``gen_queue_count``.
    """
    params = lspec.params
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    judge = ctx.judge(lspec.judge)

    rspec = ctx.rollout_spec(rollout_name)
    assert rspec.with_grad, (
        f"loss {lspec.name!r} (fd) needs a rollout with `with_grad: true` -- its gradient reaches the "
        f"generator only through the render, so a detached rollout would train nothing. (This is also "
        f"why `fd` can never read from a replay buffer: `buffer` is rejected on a grad-carrying "
        f"rollout.)"
    )
    # `FDLoss.weight` multiplies its own returned loss, and the phase multiplies again by the loss
    # declaration's `weight` -- so a non-unit constructor weight is applied twice. Caught here
    # rather than documented, because the symptom is a silently mis-scaled term.
    judge_weight = float(getattr(judge, "weight", 1.0))
    assert abs(judge_weight - 1.0) < 1e-12, (
        f"judge {lspec.judge!r} was constructed with weight={judge_weight}, but the phase already "
        f"applies loss {lspec.name!r}'s own `weight` -- the two would multiply. Leave the judge's "
        f"`weight` at 1.0 and set the multiplier on the loss."
    )

    channels = params["channels"]
    assert channels in ("rgb", "alpha"), (
        f"loss {lspec.name!r}: channels must be 'rgb' or 'alpha', got {channels!r} "
        f"(resolve_training_spec should have rejected that)"
    )

    rendered = ctx.render(
        rollout_name=rollout_name,
        view_indices=params["view_indices"],
        init_coord_src=params["init_coord_src"],
        # None -> the batch's delivered resolution, and every encoder then downsamples to its own
        # `target_size` internally. Deliberately NOT the judge's `target_size`: N `fd` losses over
        # one view set share ONE splat only while they agree on the size, and each encoder wants a
        # different one. See LOSS_META["fd"].
        width_px=params["width_px"],
        height_px=params["height_px"],
    )

    # A shared render may be below some encoder's target_size, which is legal -- both sides are
    # upsampled identically, so the comparison stays like-for-like -- but it pays encoder cost for
    # invented detail, so say so once. A warning rather than the assert `clip_similarity` uses:
    # there the size is chosen per judge, here it is shared by construction and a hard failure
    # would make a mixed-resolution ensemble unconfigurable.
    target_size = getattr(judge, "target_size", None)
    h_rendered, w_rendered = rendered["premultiplied_rgb"].shape[-3:-1]
    if isinstance(target_size, int) and min(h_rendered, w_rendered) < target_size:
        report_key = (lspec.phase, lspec.name)
        if ctx.trainer.global_rank == 0 and report_key not in _REPORTED_FD_UPSAMPLE:
            _REPORTED_FD_UPSAMPLE.add(report_key)
            print(
                f"[multi] WARNING {lspec.phase}/{lspec.name} (fd): rendering at "
                f"{w_rendered}x{h_rendered} but judge {lspec.judge!r} resizes UP to "
                f"{target_size}x{target_size}, so the encoder sees interpolated detail. Both sides "
                f"are treated identically so the FD is still well defined; raise the dataloader's "
                f"resolution or this loss's `width_px` to stop paying for it.",
                flush=True,
            )

    if ctx.trainer.global_rank == 0:
        report_key = (lspec.phase, lspec.name)
        if report_key not in _REPORTED_JUDGE_VIEWS:
            _REPORTED_JUDGE_VIEWS.add(report_key)
            print(
                f"[multi] {lspec.phase}/{lspec.name} (fd): matching the {channels} distribution over "
                f"views {list(rendered['view_indices'])} rendered at {w_rendered}x{h_rendered} against "
                f"their ground truth, judge {lspec.judge!r} (target_size={target_size})",
                flush=True,
            )

    # ---- the two sides ------------------------------------------------------
    # Resolved independently on purpose. They happen to come from one `ctx.render` call today
    # because the reference IS the paired ground truth, but nothing below assumes it: a future
    # `reference:` mode (novel poses, or an external image set -- FD needs no pairing, only two
    # distributions) replaces the `ref_*` lines and leaves the rest untouched.
    if channels == "rgb":
        gen_views = rendered["premultiplied_rgb"]  # (b*g, q', h, w, 3) [0, 1] black bg, grad on
        ref_views = rendered["gt_rgb"]  # (b*g, q', h, w, 3) [0, 1] premultiplied, dtype-matched
    else:
        # Encoders take 3 channels, so the silhouette is broadcast -- exactly what
        # `LiToDiTTrainer._render_and_compute_image_loss` does.
        gen_views = rendered["alpha"].expand(-1, -1, -1, -1, 3)  # (b*g, q', h, w, 3)
        ref_views = rendered["gt_alpha"].expand(-1, -1, -1, -1, 3)  # (b*g, q', h, w, 3)

    def _to_judge(views: torch.Tensor) -> torch.Tensor:
        """Flatten the view axis into the batch and go channels-first.

        ``FDLoss`` predates the judge convention and takes ``(n, 3, h, w)``; the flatten is what
        makes every VIEW an independent sample of the distribution.

        Args:
            views: (b*g, q', h, w, 3) in [0, 1].

        Returns:
            (b*g*q', 3, h, w) in [0, 1], contiguous (``.expand`` above leaves a zero stride, and
            the encoder's ``interpolate`` wants real memory).
        """
        return views.flatten(start_dim=0, end_dim=1).permute(0, 3, 1, 2).contiguous()

    gen_imgs = _to_judge(gen_views)  # (b*g*q', 3, h, w)
    ref_imgs = _to_judge(ref_views)  # (b*g*q', 3, h, w)

    # A grouped rollout draws g samples per conditioning, so `gt_views` repeat_interleaves the
    # ground truth to match -- rows laid out as [s0, s0, s1, s1, ...]. Those g copies are
    # identical, so feeding them all would advance the reference queue g times faster on the same
    # information; take one per sample. The GENERATED rows are g genuinely different samples and
    # are kept whole.
    g = int(rspec.group_size)
    if g > 1:
        num_views = ref_views.shape[1]
        ref_imgs = ref_imgs.reshape(-1, g, num_views, *ref_imgs.shape[-3:])[:, 0]  # (b, q', 3, h, w)
        ref_imgs = ref_imgs.reshape(-1, *ref_imgs.shape[-3:])  # (b*q', 3, h, w)

    out = judge(
        gen_images=gen_imgs,  # (b*g*q', 3, h, w)
        ref_images=ref_imgs,  # (b*q', 3, h, w)
        # TRAINING ONLY. This judge's forward MUTATES its running statistics, and `_run_phases`
        # evaluates every loss during validation too -- so an unguarded validation pass would
        # advance the TRAINING reference by a whole validation epoch. The returned loss is
        # identical either way. `ctx.optimize` rather than `ctx.split`: it means "this is a real
        # update", which is the actual condition.
        update_queues=ctx.optimize,
        # Trade one encoder recompute for its activations, on the GENERATED side only -- the
        # reference side is already a `no_grad` forward. Per LOSS, not per judge, which is what
        # makes it usable on an ensemble: the gate is read at FORWARD time, so N `fd` losses over
        # one shared render can each choose independently. Same shape as `paired_hps`'s
        # `use_per_layer_grad_checkpoint`.
        use_grad_checkpointing=params["use_grad_checkpointing"],
    )
    out = _keep_scalars(out)
    out["num_views"] = float(len(rendered["view_indices"]))
    # How warm the reference is, so the cold-start transient after a fresh run or a resume that
    # lost the queues (see `FDLoss.persistent_state_prefixes`) is visible rather than inferred
    # from a spiky gradient. A buffer, so no CPU sync.
    out["gen_queue_count"] = judge.gen_queues[0].count.detach().float()
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out


def _add_grad_x1_norm(
    ctx: _StepContext,
    out: T.Dict[str, T.Any],
    rollout_name: str,
):
    """Record ``||d loss / d x1||`` for a render-based loss, when probing is on.

    THE number that makes a KL weight tunable rather than guessed. ``dmd_kl`` reports its
    own ``grad_x1_norm`` analytically (``DMDLoss`` already holds the gradient), so with this
    one the two terms competing for the same sample are finally on one scale. Both are
    BEFORE the phase's configured ``weight``, which is logged separately as
    ``{phase}/{loss}/weight``.

    ``x1`` is the cut point, so this backward walks only LPIPS -> SSIM/L1 -> the splat
    render -> the gaussian decoder. It does NOT touch the 15-25 step ODE. It is still one
    extra backward of the render path -- call it 5-15% of the phase, and ``retain_graph``
    pins that subgraph until the real backward -- which is why it has its OWN cadence
    (``grad_probe_loss_every_iters``) rather than sharing the near-free per-step probe's.

    A no-op outside a probe iteration, and outside training (``x1`` carries no graph under
    ``no_grad``), so the metric key is present exactly when ``grad_probe_loss_enabled`` is
    -- a rank-uniform predicate, as ``sync_dist`` logging requires.

    Args:
        ctx: Step context.
        out: The loss's return dict, mutated in place.
        rollout_name: The rollout whose sample this loss was computed from.
    """
    if not ctx.grad_probe_loss_enabled:
        return
    x1 = ctx.rollout(rollout_name)["x1"]  # (b, nl, dl)
    if not x1.requires_grad:
        return
    grad = torch.autograd.grad(
        outputs=out["loss"],
        inputs=x1,
        retain_graph=True,  # the real backward still has to run on this graph
        allow_unused=True,  # None rather than raising if a weight mix disconnected it
    )[0]  # (b, nl, dl) or None
    out["grad_x1_norm"] = grad.detach().norm() if grad is not None else 0.0


# ---------------------------------------------------------------------------
# DMD: reverse-KL regularization toward a reference
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _eval_mode(module: torch.nn.Module):
    """Run a block with ``module`` in eval mode, restoring whatever it was in.

    ONLY SAFE UNDER ``no_grad``, which is the one caller: ``make_score_denoiser``. Any
    backward that happens after this context exits would see a different mode than its
    forward did. Concretely, that is why ``e2e_sample_latent_with_grad`` does NOT do
    this for the differentiable rollout -- its ``per_step_grad_ckpt`` recompute runs
    during ``.backward()``, long after any context manager here would have unwound, and
    a train/eval mismatch there silently corrupts gradients. The rollout instead needs
    ``drop_path: 0.0`` set on the model.

    Restores with ``train(was_training)`` rather than ``train()``, and callers pass the
    ``velocity_estimator`` rather than the whole generator, so this cannot un-pin a
    frozen submodule that ``LiToDiTMultiTrainer.train`` is responsible for keeping in
    eval.

    Args:
        module: Module to switch to eval for the duration of the block.

    Yields:
        None.
    """
    was_training = module.training
    try:
        module.eval()
        yield
    finally:
        module.train(was_training)


def _velocity_module(gen: "LiToDiTTrainer", use_ema: bool) -> torch.nn.Module:
    """The velocity estimator a read will actually run.

    One accessor, because the choice has to be made identically in three places: the
    ``isinstance`` dispatch in ``estimate_velocity_at``, the eval-pin in
    ``make_score_denoiser``, and the stochastic-depth check in
    ``_assert_no_stochastic_depth``. Picking the module in one place and the dispatch in
    another is how an EMA read ends up dispatched on the live estimator's type.

    Args:
        gen: The generator to read.
        use_ema: Read its EMA copy rather than its live weights.

    Returns:
        The ``nn.Module`` that will be forwarded.

    Raises:
        AssertionError: If ``use_ema`` is set but the generator has no EMA slot. Note
            ``hasattr`` is NOT sufficient: ``_setup_ema`` implements ``ema.keep: false``
            by assigning ``None``, which ``hasattr`` reports as present.
    """
    if not use_ema:
        return gen.velocity_estimator
    ema = getattr(gen, "velocity_estimator_ema", None)
    assert ema is not None, (
        "use_ema was requested but this generator has no `velocity_estimator_ema`. Its "
        '`ema.keep` dropped the slot; set `ema.keep: true`, or select "live" weights.'
    )
    return ema.module


def estimate_velocity_at(
    gen: "LiToDiTTrainer",
    x_t: torch.Tensor,
    t: torch.Tensor,
    cond_tokens: torch.Tensor,
    cfg_scale: T.Union[torch.Tensor, float] = 1.0,
    use_ema: bool = False,
    ffn_use_grad_checkpointing: T.Union[bool, int] = False,
) -> torch.Tensor:
    """Instantaneous velocity at ``(x_t, t)``, dispatched on the estimator family.

    THE single place that answers "what is this generator's velocity here", for both
    estimator families: an IMF head predicts a MEAN velocity and has to be queried with
    ``t_end = t_start`` to act as an instantaneous one, while a plain DiT is read through
    ``_e2e_estimate_velocity`` (the only entry point that applies classifier-free
    guidance; with ``cfg_scale == 1`` it delegates straight to ``estimate_velocity``).

    GRADIENT-TRANSPARENT, and that is the reason this is a function rather than staying
    inlined in ``make_score_denoiser``. Whatever graph ``x_t`` and ``cond_tokens`` carry is
    preserved. A caller wanting a detached read wraps this in ``no_grad`` itself -- which is
    what ``make_score_denoiser`` does, and what ``compute_realuid_distill_loss`` must NOT
    do, because its whole gradient is ``dv/dx_t``.

    It also does NOT set eval mode. ``make_score_denoiser`` adds ``_eval_mode`` on top,
    which is safe there because it runs under ``no_grad``; a caller that backpropagates
    cannot use it (the backward would run after the context unwound) and must instead
    guarantee determinism -- see ``_assert_no_stochastic_depth``.

    Args:
        gen: The generator to read.
        x_t:
            (n, nl, dl), noised latent in NORMALIZED space.
        t:
            (n,), time in [0, 1]. 0 is noise, 1 is data.
        cond_tokens:
            (n, m, d), conditioning, row-aligned with ``x_t``.
        cfg_scale:
            Classifier-free guidance scale; 1.0 disables guidance. A python scalar is
            broadcast by the IMF path.
        use_ema: Read the generator's EMA copy rather than its live weights.
        ffn_use_grad_checkpointing:
            Recompute each block's FFN in backward. Inert under ``no_grad``.

    Returns:
        (n, nl, dl), instantaneous velocity in the generator's normalized latent space.
    """
    module = _velocity_module(gen=gen, use_ema=use_ema)
    if isinstance(module, dit_imf.MultiHeadFullSelfDiffusionTransformer):
        return gen.imf_compute_inst_velocity(
            xr=x_t,  # (n, nl, dl)
            t_start=t,  # (n,)
            cfg_scale=cfg_scale,
            cond_tokens=cond_tokens,  # (n, m, d)
            cond_drop_mask=None,
            use_ema=use_ema,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        )  # (n, nl, dl)
    # `_e2e_estimate_velocity` / `estimate_velocity` assert the estimator type themselves,
    # so an unsupported module still fails loudly, one frame in.
    return gen._e2e_estimate_velocity(
        t=t,  # (n,)
        x=x_t,  # (n, nl, dl)
        cond_tokens=cond_tokens,  # (n, m, d)
        cfg_scale=cfg_scale,
        ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        use_ema=use_ema,
    )  # (n, nl, dl)


#: ``(id(module), module.training)`` for every velocity module already checked by
#: ``_assert_no_stochastic_depth``. Process-level, so the module walk costs once per
#: (module, mode) rather than once per step.
#:
#: THE MODE IS PART OF THE KEY, and that is load-bearing rather than tidy. The check only
#: fires in train mode (see the function), and Lightning runs a SANITY-CHECK VALIDATION pass
#: before the first training step -- during which every module is in eval. Keyed on the module
#: alone, that pass would satisfy the memo permanently and the train-mode check would never
#: run. That is not hypothetical: it is what the first version did.
_STOCHASTIC_DEPTH_CHECKED: T.Set[T.Tuple[int, bool]] = set()


def _assert_no_stochastic_depth(gen: "LiToDiTTrainer", use_ema: bool, where: str):
    """Assert a module read WITH gradient cannot apply dropout or stochastic depth.

    ``_eval_mode`` is the usual answer to "make this read deterministic", but its contract
    is ``no_grad``-only: it restores the previous mode when the block exits, and a loss's
    backward runs long afterwards. So for ``compute_realuid_distill_loss`` -- which
    backpropagates through both networks -- the mode cannot be managed *by the loss*, and the
    determinism has to already hold.

    WHAT THE HAZARD ACTUALLY IS, stated precisely because the first version of this check got
    it wrong and rejected a correct config. It is **statistical**, not a
    forward/backward-consistency bug: a train-mode ``drop_path`` makes the read the velocity of
    a randomly THINNED network rather than of the model, so the anchor/fake disagreement this
    loss minimizes picks up a term that has nothing to do with the student. (Consistency is
    already safe either way -- a non-checkpointed forward saves its mask in the graph, and the
    checkpointed path passes ``preserve_rng_state=True`` so the recompute redraws the same one.)

    SO THE CONDITION IS ``module.training AND p > 0``, NOT ``p > 0``. A module that is pinned to
    eval has inert ``DropPath``s however they were configured, and that is the normal case for a
    frozen reference: ``trainable: false`` makes ``_build_generator`` call ``gen.freeze()`` and
    register the path in ``_frozen_module_paths``, which ``LiToDiTMultiTrainer.train`` re-pins to
    eval after every epoch and every validation loop. Which is exactly why the shipped DMD
    recipes set ``drop_path: 0.0`` on the student and the fake model but deliberately NOT on the
    anchor -- the anchor does not need it, and requiring it there would be a false alarm.

    The trainable fake model is the real target: it IS in train mode during training, LiTo's DiT
    configs ship ``drop_path: 0.1``, and nothing else would catch it.

    Reading ``module.training`` at loss time is sound for the backward too: no phase flips a
    module's mode between ``_compute_phase_loss`` and ``manual_backward``. ``dmd_kl``'s
    ``_eval_mode`` fully unwinds inside ``dmd_kl``, so a combined phase sees the same mode at
    both ends.

    Args:
        gen: The generator about to be read.
        use_ema: Whether the EMA copy is the one being read.
        where: Caller description, for the message.

    Raises:
        AssertionError: If the module is in train mode and any submodule has a nonzero drop
            probability.
    """
    module = _velocity_module(gen=gen, use_ema=use_ema)
    key = (id(module), bool(module.training))
    if key in _STOCHASTIC_DEPTH_CHECKED:
        return
    _STOCHASTIC_DEPTH_CHECKED.add(key)

    # Eval-pinned: every DropPath / Dropout below is a no-op, so how they were configured
    # cannot affect this read. Checked before the walk, so the common case costs nothing.
    if not module.training:
        return

    # `timm`'s DropPath keeps its rate on `drop_prob`; `nn.Dropout` on `p`. Both are read
    # generically rather than by class so a future block type is covered without an edit --
    # `DiTBlock` builds `nn.Identity()` when drop_path is 0, which has neither attribute.
    offenders = []
    for name, sub in module.named_modules():
        prob = getattr(sub, "drop_prob", None)
        if prob is None and isinstance(sub, torch.nn.Dropout):
            prob = sub.p
        if prob is not None and float(prob) > 0.0:
            offenders.append(f"{name or '<root>'}({type(sub).__name__}, p={float(prob)})")
    assert not offenders, (
        f"{where}: this loss backpropagates THROUGH the network, so the read must be the model's "
        f"velocity -- but this module is in TRAIN mode and {len(offenders)} submodule(s) have an "
        f"active drop probability, so it would return a randomly thinned network's prediction. "
        f"`_eval_mode` cannot help (its contract is no_grad-only; the backward runs after it "
        f"unwinds). Either set `drop_path: 0.0` in this generator's `config_overrides` -- what "
        f"every shipped DMD recipe does for the student and the fake model -- or make it "
        f"`trainable: false`, which eval-pins it and makes the drop inert. "
        f"First few: {offenders[:5]}"
    )


def make_score_denoiser(
    gen: "LiToDiTTrainer",
    cond_tokens: torch.Tensor,
    cfg_scale: float = 1.0,
    use_ema: bool = False,
) -> T.Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Adapt a LiTo generator into the ``(x_t, t) -> E[x_1|x_t]`` callable DMD wants.

    Three conversions happen here, and keeping them in the adapter is what lets
    ``DMDLoss`` stay model-agnostic:

    1. **Velocity -> denoised prediction**, via ``x1_from_velocity``. Exact for the
       linear path, and path-specific -- which is why it lives next to the model that
       defines the path rather than inside the loss.
    2. **Batch expansion.** ``DMDLoss`` with ``num_t_samples=k`` calls the denoiser
       with ``(k*b, ...)`` while ``cond_tokens`` is ``(b, m, d)``. It builds that batch
       with ``x1.repeat(k, 1, 1)``, so index ``i*b + j`` is draw ``i`` of sample ``j``;
       the conditioning is expanded with the SAME ``repeat`` so the two stay aligned.
       ``repeat_interleave`` here would silently pair each latent with another sample's
       conditioning.
    3. **Eval mode**, via ``_eval_mode``. A score has to be the score of the MODEL, so
       every stochastic training-time behavior has to be off. ``_e2e_estimate_velocity``
       already forces an all-False ``cond_drop_ids`` so a train-mode
       ``ConditionEmbedder`` cannot randomly drop the conditioning, but that covers only
       conditioning dropout -- not stochastic depth or ordinary dropout, which
       ``requires_grad=False`` does not disable either. LiTo's DiT configs ship
       ``drop_path: 0.1``, so a TRAINABLE score net (DMD's fake score) left in train
       mode returns a randomly THINNED network's prediction while the frozen reference
       -- eval-pinned by ``LiToDiTMultiTrainer.train`` -- returns the full network's.
       DMD reads their difference as model disagreement, so that gap would enter the KL
       gradient with nothing to do with q vs p: at iteration 0, where all generators
       start from one checkpoint and the KL should be exactly 0, it would not be.

    The network call itself is ``estimate_velocity_at``, shared with the RealUID losses so
    the DiT-vs-IMF dispatch exists once. Everything above is what this function adds on top.

    Args:
        gen: The generator whose score to evaluate.
        cond_tokens: (b, m, d) conditioning, detached.
        cfg_scale: Classifier-free guidance scale; 1.0 disables guidance.
        use_ema:
            Read the generator's EMA copy rather than its live weights. Safe only
            because this runs under ``no_grad`` -- the EMA is frozen, so a gradient
            path through it would reach nothing.

    Returns:
        A callable ``(x_t, t) -> E[x_1|x_t]``. ``DMDLoss`` invokes it under
        ``no_grad``, so no checkpointing is requested.
    """
    # Fail at denoiser CONSTRUCTION rather than at the first call, so the message arrives
    # before a rollout has been paid for. `_velocity_module` re-checks on every read; this
    # is the early copy, not the only one. (It used to test `hasattr`, which is True even
    # for the `ema.keep: false` case that assigns None -- so the intended error was
    # unreachable and an AttributeError arrived instead.)
    _velocity_module(gen=gen, use_ema=use_ema)

    def _denoise(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Denoised prediction at ``(x_t, t)``.

        Args:
            x_t: (k*b, nl, dl) noised latent.
            t: (k*b,) time in [0, 1].

        Returns:
            (k*b, nl, dl) denoised prediction.
        """
        reps = x_t.shape[0] // cond_tokens.shape[0]
        assert reps * cond_tokens.shape[0] == x_t.shape[0], (
            f"cannot align conditioning of batch {cond_tokens.shape[0]} with a denoiser batch of "
            f"{x_t.shape[0]}; DMDLoss expands by an integer number of timestep draws."
        )
        cond = cond_tokens.repeat(reps, 1, 1) if reps > 1 else cond_tokens  # (k*b, m, d)
        # Eval-pin whichever copy is actually being read. The EMA copies are already
        # eval-pinned by `_setup_ema`, so this only matters for the live one -- but
        # picking the same module the forward uses keeps the two from drifting apart.
        with _eval_mode(_velocity_module(gen=gen, use_ema=use_ema)):
            v = estimate_velocity_at(
                gen=gen,
                x_t=x_t,  # (k*b, nl, dl)
                t=t,  # (k*b,)
                cond_tokens=cond,  # (k*b, m, d)
                cfg_scale=cfg_scale,
                use_ema=use_ema,
                ffn_use_grad_checkpointing=False,  # called under no_grad
            )  # (k*b, nl, dl)
        return dmd_loss_mod.x1_from_velocity(x_t=x_t, t=t, v=v)  # (k*b, nl, dl)

    return _denoise


def compute_dmd_fake_flow_matching_loss(
    score_gen: "LiToDiTTrainer",
    x1: torch.Tensor,
    cond_tokens: torch.Tensor,
    cfg_scale: T.Union[torch.Tensor, float] = 1,
    ffn_use_grad_checkpointing: T.Union[bool, int] = False,
    num_t_samples: int = 1,
    max_t_chunk_size: int = -1,
) -> T.Dict[str, T.Any]:
    """Fit a score model to the generator's own samples (DMD's ``L_denoise``).

    The other half of the DMD pair: ``compute_dmd_kl_loss`` needs the score of ``q``,
    and ``q`` is an implicit distribution with no tractable density, so the score has
    to be *learned* from ``q``'s samples. Which makes this literally a standard
    flow-matching objective whose "data" is the generator's output -- hence the same
    ``compute_velocity_loss`` delegate as ``compute_fm_loss``, and hence
    ``cond_tokens`` carrying a graph so the score net's own patch encoder trains too.

    WHY THE SCORE NET USES ITS OWN CONDITIONING, since an earlier version borrowed
    ``q``'s (via a ``cond_from`` field on the generator, documented as required). What
    the KL estimator needs is ``s_fake ~ grad log q_t(. | y)`` -- conditioned on the
    IMAGE. How ``s_fake`` encodes ``y`` is architecture internal to it, not part of the
    objective: for any deterministic encoder that retains enough of ``y`` to identify
    it, ``q_t(. | E(y)) == q_t(. | y)``. Text-to-image DMD is the precedent -- the
    fake-score net takes the same PROMPT and runs its own text-encoder path; nobody
    threads the student's embedding into it. It also starts from the same checkpoint as
    ``q``, so at iteration 0 the two encoders are identical and the KL is exactly 0.

    ``compute_dmd_kl_loss`` evaluates this net on the same encoder, so train and eval
    conditioning match. Getting that pair out of step would be silent.

    Both score-net families are supported, dispatched on the estimator type rather than
    on ``score_gen.mode`` (a string that says ``"flow_matching"``, not ``"fm"``, and is
    easy to confuse with the multi framework's engine names). An IMF net predicts a MEAN
    velocity, so ``imf_compute_velocity_loss`` queries it at ``t_end = t_start``; the
    path, the ``t`` distribution and the objective are otherwise identical, which is
    what keeps this loss and ``compute_dmd_kl_loss`` in one parameterization.

    WHY ``num_t_samples`` EXISTS. The delegates draw exactly ONE ``t`` and one noise
    vector per row, so at ``batch_size: 1`` the whole gradient is conditioned on a
    single noise level -- and flow-matching loss magnitude varies by orders of magnitude
    across ``t``. Meanwhile the sample ``x1`` cost a rollout, and a rollout is the
    expensive part of the phase. Drawing ``k`` timesteps against the one sample
    amortizes it: the estimator stays unbiased and the ``(t, noise)`` component of its
    variance falls by ``k``.

    What it does NOT do is reduce variance over ``y`` or over which sample the rollout
    produced -- those need a larger ``batch_size`` (or a working ``group_size``, see the
    batch assert below). Decompose it as
    ``Var[g] = Var_y[..] + E_y Var_{z|y}[..] + E_{y,z} Var_{t,noise}[..]`` and this
    knob divides the third term only.

    It is also strictly cheaper than reaching the same place with
    ``schedule.updates_per_iter``: ``cond_tokens`` is replicated with a differentiable
    ``repeat``, so the ``k`` copies' gradients sum back into ONE encoder head and there
    is no second encoder forward. A phase update cannot share that forward at all --
    the graph dies with its ``_StepContext``.

    MEMORY, AND WHY ``max_t_chunk_size`` IS NOT THE SAME BARGAIN AS IN ``dmd_kl``. The
    ``k`` draws are cheap in FLOPs but multiply peak activation memory in the score net,
    which is the binding resource in a DMD recipe. ``dmd_kl`` solves this for free
    because its two score nets run under ``no_grad`` and only a detached gradient
    accumulates -- there, chunking costs nothing at all. Here the net is being TRAINED,
    so splitting the draws and summing their losses would keep every chunk's graph alive
    and save NOTHING. So each chunk is wrapped in ``torch.utils.checkpoint`` instead:
    peak activation drops to one chunk's worth, paid for with one extra forward per
    chunk (~4 forward-equivalents per draw instead of 3). ``max_t_chunk_size: 1`` gives
    k-fold variance reduction at k=1 memory.

    That is why there is no separate "checkpoint the chunks" flag: chunking without it
    would be a pure no-op for memory, so the two are one decision.

    Checkpointing here relies on ``preserve_rng_state`` (passed explicitly below rather
    than left to the default, because unlike the model-internal checkpoints this one is
    load-bearing): the delegates draw ``t`` and the path noise INSIDE the checkpointed
    region, so a recompute that re-drew them would differentiate a different loss than
    the forward reported -- silently, with a plausible value. It also keeps a
    ``drop_path`` mask consistent between forward and recompute, which is the hazard
    ``_eval_mode`` documents for the rollout's own per-step checkpointing.

    EXACT IN THE REDUCTION, NOT BIT-IDENTICAL ACROSS SETTINGS. Chunks are accumulated
    size-weighted and divided by ``k`` once, which reconstructs the ``k``-draw mean
    exactly -- including for a trailing short chunk (``k=5, max_t_chunk_size=2`` runs
    2, 2, 1). That is valid because the delegates reduce with ``mean`` over equal-sized
    rows. But ``t`` and the noise are drawn inside the delegate, so a different chunk
    size consumes the RNG differently and produces different draws: two runs differing
    only in ``max_t_chunk_size`` are statistically equivalent and NOT bit-comparable.
    ``-1`` and any value ``>= num_t_samples`` are the same single-chunk path.

    Args:
        score_gen:
            The score network being fitted. NOT the generator whose samples ``x1``
            came from.
        x1:
            (b, nl, dl), samples from ``q`` in NORMALIZED space, DETACHED. The detach
            is a correctness requirement, not a saving: this trains the score net, not
            the generator, and leaving the graph attached would let the score net's
            loss push ``q`` toward being easier to denoise.
        cond_tokens:
            (b, m, d), the score net's OWN conditioning, carrying a graph.
        cfg_scale:
            Guidance scale for an IMF score net, where guidance is conditioning rather
            than a doubled batch. Must agree with what ``compute_dmd_kl_loss`` QUERIES
            the fake score at (it hardcodes 1.0), or the net is trained at one guidance
            value and read at another. UNUSED for a plain flow-matching score net,
            which takes no guidance in its training objective. A ``(b,)`` tensor is
            replicated alongside the batch.
        ffn_use_grad_checkpointing:
            Recompute each block's FFN in backward. Orthogonal to ``max_t_chunk_size``
            and composable with it (both are non-reentrant), so it remains the first
            lever to try when ``num_t_samples: 1`` already does not fit.
        num_t_samples:
            Timestep draws per sample, averaged. ``1`` (the default) is exactly the
            single-draw path this loss had before the knob existed.
        max_t_chunk_size:
            Upper bound, in DRAWS, on how many of ``num_t_samples`` go through the
            score net per call -- so each call sees ``max_t_chunk_size * b`` rows, and
            each is gradient-checkpointed. ``-1`` means no bound.

    Returns:
        dict with ``loss`` (,) plus detached scalar metrics. When chunking engages
        (more than one chunk) only ``loss`` crosses the checkpoint boundary, so the
        delegate's other scalars are not forwarded; both delegates currently return
        only non-scalar extras (``est_ut``, ``t``), which ``_keep_scalars`` drops
        anyway, so nothing is lost in practice.
    """
    assert not x1.requires_grad, (
        "dmd_fake_flow_matching received a sample that still carries a graph. This loss trains the score "
        "net on the generator's output as FIXED DATA; an attached graph would let it push the "
        "generator toward being easier to denoise."
    )
    # The two must agree row-for-row: `x1` is the score net's data and `cond_tokens` is
    # the conditioning each row is fitted under. A rollout with `group_size > 1` returns
    # (b*g, nl, dl) while the adapter builds the score net's own tokens at (b, m, d), and
    # nothing expands them -- so group_size is not wired for this loss. Caught here
    # rather than as a shape error several frames into the DiT.
    assert x1.shape[0] == cond_tokens.shape[0], (
        f"x1 has {x1.shape[0]} rows but cond_tokens has {cond_tokens.shape[0]}. Every sample must be "
        f"fitted under its own conditioning. A rollout with `group_size > 1` produces this: group_size "
        f"is not supported by dmd_fake_flow_matching, because the score net's conditioning is built at "
        f"the unexpanded batch size."
    )
    k = int(num_t_samples)
    assert k >= 1, f"num_t_samples must be >= 1, got {num_t_samples}"
    assert max_t_chunk_size == -1 or max_t_chunk_size >= 1, (
        f"max_t_chunk_size must be -1 (no bound) or >= 1, got {max_t_chunk_size}. It counts DRAWS, so "
        f"the batch the score net sees is max_t_chunk_size * b rows."
    )
    # Clamped, so a chunk larger than k is not an error -- it is the single-chunk path.
    step = k if max_t_chunk_size == -1 else min(int(max_t_chunk_size), k)

    def _expand(draws: int) -> T.Dict[str, T.Any]:
        """Replicate the batch so the score net sees ``draws`` timestep draws per sample.

        ``Tensor.repeat`` copies even at ``(1, 1, 1)``, so the single-draw case -- which
        is the whole point of chunking, and also the default -- aliases instead.

        Args:
            draws: Number of draws to stack, ``>= 1``.

        Returns:
            dict with:
                x1: (draws*b, nl, dl), detached data.
                cond_tokens: (draws*b, m, d), still carrying its graph.
                cfg_scale: (draws*b,) or the original scalar.
        """
        if draws == 1:
            return dict(x1=x1, cond_tokens=cond_tokens, cfg_scale=cfg_scale)
        return dict(
            x1=x1.repeat(draws, 1, 1),  # (draws*b, nl, dl)
            # Differentiable: the copies' gradients sum back into one encoder head, which
            # is what makes extra draws free of a second conditioning forward.
            cond_tokens=cond_tokens.repeat(draws, 1, 1),  # (draws*b, m, d)
            cfg_scale=cfg_scale.repeat(draws) if isinstance(cfg_scale, torch.Tensor) else cfg_scale,
        )

    def _delegate(
        x: torch.Tensor,
        cond: torch.Tensor,
        cfg: T.Union[torch.Tensor, float],
    ) -> T.Dict[str, T.Any]:
        """Run whichever velocity loss matches the score net's estimator type.

        Args:
            x: (n, nl, dl), data rows.
            cond: (n, m, d), conditioning rows.
            cfg: (n,) or scalar guidance scale.

        Returns:
            The delegate's raw loss dict.
        """
        if isinstance(score_gen.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer):
            return score_gen.imf_compute_velocity_loss(
                x=x,  # (n, nl, dl)
                cfg_scale=cfg,
                cond_tokens=cond,  # (n, m, d)
                ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            )
        # `_e2e_estimate_velocity` / `estimate_velocity` assert the estimator type
        # themselves, so an unsupported module still fails loudly, one frame in.
        return score_gen.compute_velocity_loss(
            x=x,  # (n, nl, dl)
            cond_tokens=cond,  # (n, m, d)
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        )

    if step == k:
        # ONE call holding every draw. At k == 1 this is byte-for-byte the path this
        # loss had before the knob existed: no replication, no checkpoint, and the
        # delegate's full dict reaches `_keep_scalars`.
        inputs = _expand(k)
        return _keep_scalars(
            _delegate(
                x=inputs["x1"],  # (k*b, nl, dl)
                cond=inputs["cond_tokens"],  # (k*b, m, d)
                cfg=inputs["cfg_scale"],
            )
        )

    def _chunk_loss(
        x: torch.Tensor,
        cond: torch.Tensor,
        cfg: T.Union[torch.Tensor, float],
    ) -> torch.Tensor:
        """The scalar loss alone, for the checkpoint boundary.

        Only a tensor crosses back, deliberately: forwarding the delegate's whole dict
        through a checkpoint is version-sensitive, and its non-loss entries are
        non-scalar and dropped by ``_keep_scalars`` regardless.

        Args:
            x: (c*b, nl, dl), this chunk's data rows.
            cond: (c*b, m, d), this chunk's conditioning rows.
            cfg: (c*b,) or scalar guidance scale.

        Returns:
            (,), mean loss over this chunk's rows.
        """
        return _delegate(x=x, cond=cond, cfg=cfg)["loss"]

    # Accumulate the size-WEIGHTED sum and divide once, so a trailing short chunk still
    # reconstructs the k-draw mean exactly. Valid because the delegates reduce with
    # `mean` over rows that all hold nl*dl elements.
    loss_sum: T.Optional[torch.Tensor] = None
    for start in range(0, k, step):
        draws = min(step, k - start)  # draws in this chunk
        inputs = _expand(draws)
        loss_chunk = torch.utils.checkpoint.checkpoint(
            _chunk_loss,
            inputs["x1"],  # (draws*b, nl, dl)
            inputs["cond_tokens"],  # (draws*b, m, d)
            inputs["cfg_scale"],
            # Non-reentrant, matching every other checkpoint in this repo, and REQUIRED
            # here rather than stylistic: the reentrant variant decides whether to build
            # a graph from its INPUTS' requires_grad, and `x1` is detached by contract.
            # Freeze the score net's patch encoder (`freeze_submodules`, which this
            # recipe's config suggests as a memory lever) and `cond_tokens` stops
            # requiring grad too -- reentrant would then hand back a graph-free loss and
            # train nothing, with no error. Non-reentrant tracks parameters regardless.
            use_reentrant=False,
            # Load-bearing, not a default worth inheriting silently: `t` and the path
            # noise are drawn inside `_chunk_loss`. See the docstring.
            preserve_rng_state=True,
        )  # (,)
        term = draws * loss_chunk  # (,)
        loss_sum = term if loss_sum is None else loss_sum + term

    return dict(loss=loss_sum / k)  # (,)


def compute_dmd_kl_loss(
    x1: torch.Tensor,
    teacher_gen: "LiToDiTTrainer",
    teacher_cond_tokens: torch.Tensor,
    fake_score_gen: "LiToDiTTrainer",
    fake_score_cond_tokens: torch.Tensor,
    t_min: float = 0.02,
    t_max: float = 0.98,
    num_t_samples: int = 1,
    max_t_chunk_size: int = -1,
    weight_mode: str = "dmd_abs_mean",
    teacher_cfg_scale: float = 1.0,
    teacher_use_ema: bool = False,
    fake_score_use_ema: bool = False,
) -> T.Dict[str, T.Any]:
    """DMD estimate of ``grad KL(q(z|y) || p(z|y))`` -- keep ``q`` near a reference.

    The regularizer half of a KL-regularized objective: paired with a reward (e.g.
    ``compute_img_recon_loss``) it gives ``max E_q[reward] - beta * KL(q || p)``, the
    RLHF shape, with ``beta`` being the loss's config ``weight``. Alone it just pins
    ``q`` to ``p``; the reward alone would let ``q`` collapse to whatever renders well
    from one camera.

    ``q`` is a deterministic ODE pushforward, so it has no density and the KL cannot be
    computed -- only its gradient, from the difference between the reference's score
    and a score fitted to ``q``'s own samples (that fit is
    ``compute_dmd_fake_flow_matching_loss``). See ``lito.models.dmd_loss.DMDLoss`` for the
    derivation against the paper's Eq. 7 and Eq. 8.

    Both score nets are read under ``no_grad`` and enter as detached values, so this
    imposes NO phase-ordering constraint -- the fake-score phase may run before or
    after. Running it first is a modeling choice: a fresher score gives a better
    gradient estimate.

    Args:
        x1:
            (b, nl, dl), a sample from ``q`` in NORMALIZED space, CARRYING GRADIENT.
            The KL gradient is delivered through this tensor and nothing else, so a
            detached sample would train nothing.
        teacher_gen:
            The reference model ``p``.
        teacher_cond_tokens:
            (b, m, d), the teacher's OWN encoding of ``y``, detached. Each score net is
            evaluated on the conditioning it was trained with; feeding one ``q``'s
            tokens instead would be a train/eval mismatch, and a silent one.
        fake_score_gen:
            The model fitted to ``q``'s samples.
        fake_score_cond_tokens:
            (b, m, d), the fake score's own encoding of ``y``, detached.
        t_min / t_max:
            Sampled time range. Bounded away from both ends -- see ``DMDLoss``.
        num_t_samples:
            Timesteps drawn per sample and averaged; pure variance reduction, and cheap
            because the draws reuse the same ``x1``.
        max_t_chunk_size:
            Upper bound, in DRAWS, on how many of ``num_t_samples`` go through each
            score net per call -- so each call sees ``max_t_chunk_size * b`` rows.
            ``-1`` means no bound. This is what makes ``num_t_samples > 1`` affordable:
            the extra draws are cheap in FLOPs but multiply peak activation memory.
            Exactly equivalent, not an approximation; see ``DMDLoss``.
        weight_mode:
            One of ``dmd_loss.WEIGHT_MODES``.
        teacher_cfg_scale:
            Classifier-free guidance on the REFERENCE score; DMD reports it helps.
            There is deliberately no equivalent for the fake score, which is fitted to
            ``q``'s own samples at a fixed conditioning.
        teacher_use_ema / fake_score_use_ema:
            Read each net's EMA copy instead of its live weights. For a FROZEN
            reference, prefer ``ema.replace_live_weights`` on the generator -- it needs
            no plumbing and shows up in the resolved-spec log. These exist for what that
            cannot express: reading a different copy of a generator that is ALSO used
            live, i.e. a mean-teacher DMD where ``p`` is ``q``'s own EMA.

    Returns:
        dict with:
            loss:
                (,) the DMD surrogate. Its gradient w.r.t. ``x1`` is the KL gradient
                estimate.
            grad_norm:
                (,) mean |grad| before the surrogate's 1/numel. The health metric: near
                zero when ``q ~ p``, and the number to compare against the reward's
                gradient when tuning ``weight``.
            normalizer_mean / t_mean:
                (,) see ``DMDLoss``.
    """
    # Parameterless, so constructing per call costs nothing and re-validates the
    # config every step instead of only at startup.
    dmd = dmd_loss_mod.DMDLoss(
        t_min=t_min,
        t_max=t_max,
        num_t_samples=num_t_samples,
        max_t_chunk_size=max_t_chunk_size,
        weight_mode=weight_mode,
        path="linear",
    )
    return dmd(
        x1=x1,  # (b, nl, dl)
        denoise_real=make_score_denoiser(
            gen=teacher_gen,
            cond_tokens=teacher_cond_tokens,  # (b, m, d)
            cfg_scale=teacher_cfg_scale,
            use_ema=teacher_use_ema,
        ),
        denoise_fake=make_score_denoiser(
            gen=fake_score_gen,
            cond_tokens=fake_score_cond_tokens,  # (b, m, d)
            cfg_scale=1.0,
            use_ema=fake_score_use_ema,
        ),
    )


@register("dmd_fake_flow_matching")
def _dmd_fake_flow_matching_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_dmd_fake_flow_matching_loss``.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires ``generator`` (the score net -- it is not the main
            generator, so it must be named) and a rollout. Params:
            ``ffn_use_grad_checkpointing``, ``num_t_samples``, ``max_t_chunk_size``.

    Returns:
        See ``compute_dmd_fake_flow_matching_loss``.
    """
    score_name = _role_module(lspec=lspec, role="generator")

    # The `data` role, NOT `generator`: the samples come from the STUDENT while the model
    # being fitted is the score net. Two different generators, which is exactly why this
    # loss declares two roles. `rollout_for` may serve this from a replay buffer instead
    # of sampling; the dict is the same shape either way.
    sample = ctx.rollout_for(lspec=lspec, role="data")

    return compute_dmd_fake_flow_matching_loss(
        score_gen=ctx.gen(score_name),  # LitoDitTrainer
        x1=sample["x1"].detach(),  # (b, nl, dl) fixed data
        # THE SAMPLE'S OWN conditioning, which is not always the current batch's. This
        # loss fits a CONDITIONAL score, so a replayed latent has to be paired with the
        # conditioning it was generated from; encoding the current batch instead would fit
        # `s_fake(. | y_now)` against samples drawn from `q(. | y_old)` -- the wrong
        # conditional, not a stale one, and invisible in the loss curve. For a live
        # rollout `sample["cond"]` IS the current batch's, so this is uniform.
        cond_tokens=ctx.compute_cond_tokens(
            generator=score_name,
            grad=True,
            cond=sample["cond"],
        )["tokens"],  # (b, m, d)
        # Pinned to 1.0 to match what `compute_dmd_kl_loss` QUERIES the fake score at
        # (its `denoise_fake` hardcodes cfg_scale=1.0). Reading it off the data rollout
        # instead would silently decouple the two the moment a rollout set a guidance
        # scale: the net would be fit at one value and read at another. Only an IMF
        # score net consumes this; a flow-matching one ignores it.
        cfg_scale=1.0,
        ffn_use_grad_checkpointing=lspec.params["ffn_use_grad_checkpointing"],
        # Extra timestep draws against the one rollout this phase already paid for. The
        # conditioning forward is shared too, so the marginal cost is the score net alone.
        num_t_samples=int(lspec.params["num_t_samples"]),
        max_t_chunk_size=int(lspec.params["max_t_chunk_size"]),
    )


@register("dmd_kl")
def _dmd_kl_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_dmd_kl_loss``.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires ``teacher`` (the reference ``p``), ``fake_score`` (the
            model fitted to ``q``), and a rollout WITH gradient. ``generator`` defaults
            to the main generator, and reaches this loss only through the rollout.
            Params: ``t_min``, ``t_max``, ``num_t_samples``, ``max_t_chunk_size``,
            ``weight_mode``, ``anchor_cfg_scale``. Whether each score net is read live
            or from its EMA is ``roles.<role>.use_ema``.

    Returns:
        See ``compute_dmd_kl_loss``.
    """
    rspec = ctx.rollout_spec(ctx.rollout_name_for(lspec=lspec, role="generator"))
    assert rspec.with_grad, (
        f"loss {lspec.name!r} (dmd_kl) needs a rollout with `with_grad: true` -- the KL gradient is "
        f"delivered THROUGH the sample, so a detached rollout would train nothing."
    )

    params = lspec.params
    teacher = lspec.roles["teacher"]
    fake_score = lspec.roles["fake_score"]

    return compute_dmd_kl_loss(
        # THE SAME tensor another loss in this phase may already have pulled -- the memo is
        # keyed by rollout name, so this is one shared sample and one shared graph, not a
        # second 15-30 step ODE. See `_StepContext.rollout`.
        x1=ctx.rollout_for(lspec=lspec, role="generator")["x1"],  # (b, nl, dl) WITH grad
        teacher_gen=ctx.gen(teacher.module),
        teacher_cond_tokens=ctx.compute_cond_tokens(generator=teacher.module, grad=False)["tokens"],  # (b, m, d)
        fake_score_gen=ctx.gen(fake_score.module),
        fake_score_cond_tokens=ctx.compute_cond_tokens(generator=fake_score.module, grad=False)["tokens"],  # (b, m, d)
        t_min=float(params["t_min"]),
        t_max=float(params["t_max"]),
        num_t_samples=int(params["num_t_samples"]),
        max_t_chunk_size=int(params["max_t_chunk_size"]),
        weight_mode=params["weight_mode"],
        teacher_cfg_scale=float(params["anchor_cfg_scale"]),
        teacher_use_ema=teacher.use_ema,
        fake_score_use_ema=fake_score.use_ema,
    )


# ---------------------------------------------------------------------------
# RealUID: inverse distillation with real-data supervision, no GAN
# ---------------------------------------------------------------------------
#
# arXiv:2509.22459, Algorithm 1 (Appendix B). Reference implementation:
# github.com/David-cripto/RealUID (`src/losses.py::dist_loss`, `train_distil.py`).
#
# THE PAPER AND THIS FILE USE OPPOSITE TIME CONVENTIONS, and everything here is in ours.
# The paper runs t=0 -> data, t=1 -> noise (`x_t = (1-t)x_0 + t x_1`, conditional velocity
# `x_1 - x_0`); `flow/path.py::LinearPath` runs t=0 -> noise, t=1 -> data
# (`x_t = (1-t)e + t x`, velocity `x - e`). Substituting `t -> 1-t` gives
# `u_paper(t, .) = -v_ours(1-t, .)`, and the sign appears only inside squared norms -- so
# the alpha/beta structure is untouched, `(x_1 - x_0)` becomes `(x - e)`, and `t ~ U[0,1]`
# is invariant. The authors' released code in fact already uses OUR convention; only the
# paper's prose is flipped.
#
# Algorithm 1 in our convention, with `c = beta/alpha` and `c' = (1-beta)/(1-alpha)`:
#
#   e ~ N(0,I);  x_th = G_theta(z);  t ~ U[t_min, t_max]        # e, t SHARED by both halves
#   x_th_t = (1-t)e + t*x_th                                    # generated path
#   x_star_t = (1-t)e + t*x_star                                # real path
#
#   fake step (line 6, MINIMIZE over psi):
#       alpha * ||v_psi(t, sg[x_th_t]) - c *(sg[x_th] - e)||^2
#     + (1-alpha) * ||v_psi(t, x_star_t) - c'*(x_star   - e)||^2
#
#   generator step (line 8, MINIMIZE over theta):
#       alpha * ||v_star(t, x_th_t)     - c*(x_th - e)||^2
#     - alpha * ||sg[v_psi](t, x_th_t)  - c*(x_th - e)||^2
#
# Two notes on that transcription. Line 6 is the paper's own reformulation of the min-max's
# MAXIMIZATION as a minimization (App. B: "For the fake model, we reformulate the
# maximization objective as a minimization"), which is why it drops straight into a phase's
# single `manual_backward` on a plain minimizing AdamW -- the reference code instead returns
# the negated form and pairs it with `Adam(..., maximize=True)`. And the paper labels line 4
# "student step" while it updates the FAKE MODEL: in its theory vocabulary the *student
# function* is `f = v_psi`, not the generator. We use DMD's vocabulary throughout.
#
# `sg[psi]` in line 8 needs no code here: `toggle_optimizer` sets `requires_grad=False` on
# every parameter owned by another optimizer, which is exactly psi. Gradient still flows
# through psi's INPUT, which is the point -- see `compute_realuid_distill_loss`.


def compute_realuid_fake_loss(
    fake_gen: "LiToDiTTrainer",
    x1_gen: torch.Tensor,
    cond_tokens_gen: torch.Tensor,
    x1_real: T.Optional[torch.Tensor] = None,
    cond_tokens_real: T.Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    t_min: float = 0.02,
    t_max: float = 0.98,
    cfg_scale: T.Union[torch.Tensor, float] = 1.0,
    ffn_use_grad_checkpointing: T.Union[bool, int] = False,
) -> T.Dict[str, T.Any]:
    """Fit the fake velocity field to q's samples AND to real data (Alg. 1, line 6).

    The RealUID replacement for ``compute_dmd_fake_flow_matching_loss``, and at
    ``alpha == beta == 1`` literally the same objective: the real term vanishes, ``beta/alpha``
    is 1, and what is left is plain CFM on the generator's own output. That equivalence is the
    baseline arm and the test that this port is the thing the paper reduces to.

    THE TWO HALVES ARE INDEPENDENT EXPECTATIONS, which is what the separate ``cond_tokens_*``
    arguments encode. RealUM (Def. 2) is a weighted sum of two expectations, one over the
    generated path and one over the real path, and nothing couples them. The requirement is
    per half: each sample must be paired with the conditioning IT came from. The two halves
    need NOT agree -- so the generated half may be replayed from a buffer, carrying a PAST
    batch's conditioning, while the real half uses the current batch's. (The reference
    implementation passes one class label to both, because in its pipeline the generated and
    real sample of a step share a label. That is a property of its data, not of the objective.)

    WHAT THE FAKE MODEL CONVERGES TO, because reading it wrong changes what you conclude from
    every curve. Minimizing this pointwise over ``v`` gives the density-weighted blend of the
    two targets (paper App. A, p.22 -- the ``s^{theta,alpha}`` formula), NOT ``c * v_q``::

                         alpha*q_t(x)*c*v_q(x)  +  (1-alpha)*p_t(x)*c'*v_p(x)
        v_psi_opt(x)  =  ---------------------------------------------------
                              alpha*q_t(x)  +  (1-alpha)*p_t(x)

    with ``c = beta/alpha`` and ``c' = (1-beta)/(1-alpha)``. At ``q = p`` this collapses to
    ``[alpha*c + (1-alpha)*c'] * v_star = [beta + (1-beta)] * v_star = v_star`` -- the
    coefficient bookkeeping is the entire trick of Definition 2, and it is what makes
    ``alpha != beta`` safe and what makes a DMD term reading this model still vanish at
    ``q = p``. ``c * v_q`` is only the ``alpha == 1`` limit.

    TWO NETWORK CALLS OF ``b`` ROWS, not one batched call of ``2b``. Both halves' graphs have to
    survive to the backward either way, so the RETAINED activations are identical -- what the
    split buys is the TRANSIENT peak, since the in-flight working set of one transformer block
    (attention intermediates especially) is ``b`` rows rather than ``2b``. A batched call was the
    first version of this: same arithmetic, worse peak, and the kernel-launch overhead it saved
    is noise against a DiT forward.

    Args:
        fake_gen:
            The fake model being fitted. NOT the generator whose samples ``x1_gen`` are.
        x1_gen:
            (b, nl, dl), samples from q in NORMALIZED space, DETACHED. Alg. 1's ``sg[theta]``;
            an attached graph would let this loss push q toward being easier to fit.
        cond_tokens_gen:
            (b, m, d), the fake model's encoding of the conditioning THIS SAMPLE was generated
            from. Carries a graph, so this loss trains the fake model's patch encoder.
        x1_real:
            (b, nl, dl), the tokenizer's real latent, in the SAME normalization as ``x1_gen``.
            Required iff ``alpha < 1``; must be None at ``alpha == 1``, where the real term
            does not exist and computing it would be a wasted encoder forward.
        cond_tokens_real:
            (b, m, d), the fake model's encoding of the conditioning ``x1_real`` belongs to.
            Same presence rule as ``x1_real``.
        alpha:
            Weight on the generated-data term, in (0, 1]; ``1 - alpha`` weights the real one.
            At exactly 1 the real term is dropped entirely, matching the reference's
            ``if alpha != 1.0`` -- NOT the ``2(1-beta)<f, f*>`` limit Definition 2's
            parenthetical describes. ``spec`` validates the range.
        beta:
            Sets both target scales: ``beta/alpha`` on the generated half and
            ``(1-beta)/(1-alpha)`` on the real one. In (0, 1]. Note ``beta == 1`` makes the real
            term a pure norm penalty ``(1-alpha)*||v_psi(t, x_star_t)||^2``, which is the
            paper's best fine-tuning configuration, not a degenerate case.
        t_min / t_max:
            Uniform sampling range for t. 0 is noise, 1 is data.
        cfg_scale:
            Guidance for an IMF fake model, where guidance is conditioning rather than a
            doubled batch. Its adapter pins 1.0 to match what a DMD or RealUID generator-phase
            loss QUERIES this model at; fitting at one value and reading at another is silent.
            UNUSED for a plain flow-matching estimator.
        ffn_use_grad_checkpointing:
            Recompute each block's FFN in backward. The first memory lever, and it matters more
            here than in the DMD counterpart: at ``alpha < 1`` this loss holds TWO halves'
            activations for one backward, so the retained total is doubled even though each
            forward is only ``b`` rows.

    Returns:
        dict with:
            loss:      (,) the weighted sum.
            loss_gen:  (,) the generated-data half, UNWEIGHTED, detached.
            loss_real: (,) the real-data half, UNWEIGHTED, detached. 0 when alpha == 1.
            t_mean:    (,) mean sampled t, detached.

        ``loss_gen`` and ``loss_real`` are reported unweighted deliberately: their RATIO is
        what says whether ``alpha`` is in the right ballpark for this latent space, and the
        paper's 0.94 was fitted on CIFAR-10 pixels. Read them before trusting alpha.
    """
    b = x1_gen.shape[0]
    uses_real = float(alpha) < 1.0

    assert not x1_gen.requires_grad, (
        "realuid_fake received a generated sample that still carries a graph. Alg. 1 line 6 is "
        "sg[theta]: this loss fits the fake model to q's output as FIXED DATA, and an attached graph "
        "would let it push q toward being easier to fit."
    )
    # Row alignment, and the message names `group_size` because that is how this actually
    # happens: a rollout with `group_size > 1` returns (b*g, nl, dl) while the adapter builds
    # conditioning at the unexpanded batch size. Same limitation, same reason, as
    # `compute_dmd_fake_flow_matching_loss`.
    assert x1_gen.shape[0] == cond_tokens_gen.shape[0], (
        f"x1_gen has {x1_gen.shape[0]} rows but cond_tokens_gen has {cond_tokens_gen.shape[0]}. Every "
        f"sample must be fitted under its own conditioning. A rollout with `group_size > 1` produces "
        f"this: group_size is not supported by realuid_fake."
    )
    # Both directions are errors, and neither is cosmetic. A real half at alpha == 1 is an
    # encoder forward plus a tokenizer read paid for a term that does not exist; a missing one
    # at alpha < 1 would silently make the loss FGM while the config claims real-data
    # supervision. The adapter is what decides, so this is really an adapter/param agreement
    # check -- kept here so a direct caller gets it too.
    assert (x1_real is not None) == uses_real, (
        f"realuid_fake: alpha={alpha} implies uses_real={uses_real}, but x1_real is "
        f"{'set' if x1_real is not None else 'None'}. At alpha == 1 the real-data term does not "
        f"exist (pass None); at alpha < 1 it is required."
    )
    assert (cond_tokens_real is not None) == uses_real, (
        f"realuid_fake: cond_tokens_real must be present iff alpha < 1 (alpha={alpha})."
    )
    if uses_real:
        assert x1_real.shape == x1_gen.shape, (
            f"realuid_fake: x1_real {tuple(x1_real.shape)} and x1_gen {tuple(x1_gen.shape)} must have "
            f"the same shape -- they share one noise draw, and both are read in the fake model's latent "
            f"space. A mismatch usually means the generators disagree on num_latent / dim_latent / "
            f"include_latent_coord."
        )
        assert cond_tokens_real.shape[0] == b, (
            f"realuid_fake: cond_tokens_real has {cond_tokens_real.shape[0]} rows, expected {b}."
        )

    device = x1_gen.device
    # ONE draw for both halves, matching Alg. 1 line 5 (which reuses line 3's noise batch and
    # t) and the reference. This is FAITHFULNESS, not variance reduction -- the objective is a
    # SUM of two terms, so sharing makes them positively correlated and nudges Var(A+B) up
    # rather than down. It costs nothing either way.
    t = torch.rand(b, device=device) * (float(t_max) - float(t_min)) + float(t_min)  # (b,)
    e = torch.randn_like(x1_gen)  # (b, nl, dl)

    def _half(
        x1: torch.Tensor,
        cond_tokens: torch.Tensor,
        target_scale: float,
    ) -> torch.Tensor:
        """One half of Alg. 1 line 6: interpolate, read the fake model, MSE against the target.

        `path.compute_xt_ut` rather than a hardcoded ``(1-t)e + t*x1``: the RealUM target is
        ``target_scale * f_t(x_t|x_0)``, the CONDITIONAL VELOCITY, which is
        ``alpha_dot*x1 + sigma_dot*x0`` for a general Gaussian path and ``x1 - e`` only for the
        linear one. Going through ``path`` makes this correct for whatever path the generator
        declares.

        Args:
            x1:
                (b, nl, dl), this half's t=1 endpoint -- q's sample or the real latent.
            cond_tokens:
                (b, m, d), the conditioning THIS half's sample belongs to.
            target_scale:
                ``beta/alpha`` for the generated half, ``(1-beta)/(1-alpha)`` for the real one.

        Returns:
            (,), mean squared error over this half's rows, UNWEIGHTED.
        """
        x_t, u = fake_gen.path.compute_xt_ut(t=t, x0=e, x1=x1)  # (b, nl, dl) each
        v = estimate_velocity_at(
            gen=fake_gen,
            x_t=x_t,  # (b, nl, dl)
            t=t,  # (b,)
            cond_tokens=cond_tokens,  # (b, m, d)
            cfg_scale=cfg_scale,
            use_ema=False,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        )  # (b, nl, dl)
        return torch.nn.functional.mse_loss(input=v, target=target_scale * u, reduction="mean")  # (,)

    # TWO CALLS OF b ROWS, not one of 2b. Both halves' graphs have to survive to the backward
    # either way, so the RETAINED activations are the same -- what two calls buy is the
    # TRANSIENT peak: the in-flight working set of one transformer block (attention
    # intermediates especially) is b rows rather than 2b. A batched call was the first version;
    # it is the same arithmetic and a worse peak, and the launch overhead it saves is noise
    # against a DiT forward.
    loss_gen = _half(
        x1=x1_gen,  # (b, nl, dl)
        cond_tokens=cond_tokens_gen,  # (b, m, d)
        target_scale=float(beta) / float(alpha),
    )  # (,)
    loss = float(alpha) * loss_gen  # (,)
    # Not merely weighted by zero at alpha == 1: the term does not exist, and the asserts above
    # refuse a caller that supplied one. So no network call and no allocation for it.
    loss_real = torch.zeros((), device=device)  # (,)
    if uses_real:
        loss_real = _half(
            x1=x1_real,  # (b, nl, dl)
            cond_tokens=cond_tokens_real,  # (b, m, d)
            target_scale=(1.0 - float(beta)) / (1.0 - float(alpha)),
        )  # (,)
        loss = loss + (1.0 - float(alpha)) * loss_real  # (,)

    return dict(
        loss=loss,  # (,)
        loss_gen=loss_gen.detach(),  # (,)
        loss_real=loss_real.detach(),  # (,)
        t_mean=t.mean().detach(),  # (,)
    )


def compute_realuid_distill_loss(
    x1: torch.Tensor,
    teacher_gen: "LiToDiTTrainer",
    teacher_cond_tokens: torch.Tensor,
    fake_score_gen: "LiToDiTTrainer",
    fake_score_cond_tokens: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    t_min: float = 0.02,
    t_max: float = 0.98,
    teacher_cfg_scale: float = 1.0,
    teacher_use_ema: bool = False,
    fake_score_use_ema: bool = False,
    use_grad_checkpointing: bool = False,
    ffn_use_grad_checkpointing: T.Union[bool, int] = False,
) -> T.Dict[str, T.Any]:
    """The RealUID inverse-distillation surrogate the generator minimizes (Alg. 1, line 8).

    THIS BACKPROPAGATES THROUGH BOTH NETWORKS, and that is the one structural difference from
    ``compute_dmd_kl_loss``. ``theta`` enters three ways -- through ``x1`` in the target,
    through ``x_t``'s interpolation, and **through ``x_t`` as the networks' input** -- so the
    gradient contains ``dv/dx_t`` for the teacher and for the fake model. It is a first-class
    term of the FGM/SiD estimator, not an approximation we may drop (it is why SiD's memory
    footprint is famously higher than DMD's), and the reference implementation confirms the
    reading: it calls both networks on a graph-carrying ``xt_gen`` with no ``detach`` and no
    ``no_grad``. Consequences, all load-bearing:

      * neither read may be wrapped in ``no_grad``, so ``make_score_denoiser`` is unusable here;
      * neither may be wrapped in ``_eval_mode``, whose contract is ``no_grad``-only -- the
        backward runs long after the context unwinds. Determinism is instead a precondition on
        the architecture, checked by ``_assert_no_stochastic_depth``;
      * ``use_grad_checkpointing`` is the memory lever, and it is safe *because* of that check.

    A DIFFERENT OBJECTIVE FROM ``dmd_kl``, not a variant of it: this minimizes an L2 distance
    between velocity fields under ``p^theta_t``, ``dmd_kl`` minimizes ``KL(q || p)``. Summing
    them in one phase is supported and is the target configuration -- name the SAME rollout in
    both losses' ``generator`` role and they share one ODE and one graph. Note only ``dmd_kl``
    is gradient-normalized (``weight_mode``), so their relative share DRIFTS as the fake model's
    quality changes; ``grad_x1_norm`` is the common unit for weighting them.

    WHAT THE LOSS VALUE MEANS. It is a difference of squares, so it can be negative per batch.
    Its expectation at psi-optimality is Lemma 2's rescaled distance,
    ``integral (alpha*q_t + (1-alpha)*p_t) * ||v_star - v_psi_opt||^2``, which is ``>= 0`` and is
    0 exactly at ``q = p``. It is NOT ``E||v_star - (beta/alpha)*v_q||^2`` -- that expression is
    minimized at ``v_q = (alpha/beta)*v_star``, i.e. at ``q != p``, and would suggest RealUID has
    a shifted fixed point. It does not; see ``compute_realuid_fake_loss`` for the blend that
    resolves it. ``delta_sq`` is the metric to actually watch.

    Args:
        x1:
            (b, nl, dl), a sample from q in NORMALIZED space, CARRYING GRADIENT. The entire
            gradient is delivered through this tensor, so a detached rollout trains nothing.
        teacher_gen:
            The frozen reference p (``generator_anchor`` in the shipped recipes). ``spec``
            refuses a trainable one read live -- the objective could otherwise be minimized by
            moving the reference.
        teacher_cond_tokens:
            (b, m, d), the teacher's OWN encoding of y, detached. It does not depend on theta,
            and each net is read on the conditioning it was trained with.
        fake_score_gen:
            The model fitted to q's samples (by ``realuid_fake``, or by
            ``dmd_fake_flow_matching`` for the FGM arm). Its PARAMETERS must already be
            gradient-disabled -- that is Alg. 1's ``sg[psi]``, and the phase's
            ``toggle_optimizer`` is what does it.
        fake_score_cond_tokens:
            (b, m, d), the fake model's own encoding of y, detached.
        alpha:
            Multiplies BOTH terms, so here it is only a learning-rate scale; only the ratio
            ``beta/alpha`` shapes the target. The two coefficients act independently in
            ``realuid_fake``, not here.
        beta:
            With ``alpha``, sets the target scale ``beta/alpha`` on the conditional velocity.
        t_min / t_max:
            Uniform sampling range for t. 0 is noise, 1 is data.
        teacher_cfg_scale:
            Classifier-free guidance on the REFERENCE only. There is deliberately no equivalent
            for the fake model, which is fitted at a fixed guidance.
        teacher_use_ema / fake_score_use_ema:
            Read each net's EMA copy. For a frozen reference prefer
            ``ema.replace_live_weights`` on the generator; these exist for reading a different
            copy of a generator that is ALSO used live (a mean-teacher setup).
        use_grad_checkpointing:
            Recompute each network's forward in the backward. THE memory lever for this loss:
            it holds two grad-carrying DiT forwards where ``dmd_kl`` holds none.
        ffn_use_grad_checkpointing:
            Recompute each block's FFN. Orthogonal to the above and composable with it.

    Returns:
        dict with:
            loss:
                (,) the surrogate. May be negative; see above.
            loss_teacher / loss_fake:
                (,) the two terms, UNWEIGHTED, detached.
            delta_sq:
                (,) mean ``||v_star - v_psi||^2`` at ``x^theta_t``, detached. THE health metric:
                the teacher/student disagreement being closed. Exactly 0 when the two nets hold
                identical weights, which is worth knowing but is NOT assumed of iteration 0 --
                the recipes do not require all three generators to load one checkpoint.
            t_mean:
                (,) mean sampled t, detached.
    """
    b = x1.shape[0]
    assert x1.requires_grad or not torch.is_grad_enabled(), (
        "realuid_distill received a sample with no graph while grad is enabled. The gradient is "
        "delivered THROUGH the sample, so a `with_grad: false` rollout would train nothing. (Under "
        "`no_grad` -- validation -- a graph-free sample is expected and this is inert.)"
    )
    assert teacher_cond_tokens.shape[0] == b and fake_score_cond_tokens.shape[0] == b, (
        f"realuid_distill: x1 has {b} rows but conditioning has {teacher_cond_tokens.shape[0]} "
        f"(teacher) / {fake_score_cond_tokens.shape[0]} (fake). A rollout with `group_size > 1` "
        f"produces this; group_size is not supported by realuid_distill."
    )
    # Both networks are read WITH gradient, so neither may have stochastic depth active. See
    # the helper for why `_eval_mode` cannot be used instead. Once per module per process.
    _assert_no_stochastic_depth(gen=teacher_gen, use_ema=teacher_use_ema, where="realuid_distill teacher")
    _assert_no_stochastic_depth(gen=fake_score_gen, use_ema=fake_score_use_ema, where="realuid_distill fake_score")

    device = x1.device
    t = torch.rand(b, device=device) * (float(t_max) - float(t_min)) + float(t_min)  # (b,)
    # Fresh, and INDEPENDENT of the rollout's own initial noise -- the reference draws the path
    # noise and the generator's latent separately, and reusing the rollout's would correlate the
    # path with the sample in a way the estimator does not assume.
    e = torch.randn_like(x1)  # (b, nl, dl)

    # The TEACHER's path: it defines the reference trajectory. Both generators declare the same
    # path in every supported recipe (the latent space has to match for any of this to mean
    # anything), so this is a statement about which one is authoritative, not a choice.
    # Both outputs carry x1's graph, which is what makes the target theta-dependent.
    x_t, u = teacher_gen.path.compute_xt_ut(t=t, x0=e, x1=x1)  # (b, nl, dl) each
    target = (float(beta) / float(alpha)) * u  # (b, nl, dl)

    def _velocity(
        gen: "LiToDiTTrainer",
        cond_tokens: torch.Tensor,
        cfg_scale: float,
        use_ema: bool,
    ) -> torch.Tensor:
        """One network read at ``(x_t, t)``, optionally gradient-checkpointed.

        Args:
            gen: The generator to read.
            cond_tokens: (b, m, d), its own conditioning, detached.
            cfg_scale: Guidance for this read.
            use_ema: Read its EMA copy.

        Returns:
            (b, nl, dl), instantaneous velocity, carrying the graph from ``x_t``.
        """
        if not use_grad_checkpointing:
            return estimate_velocity_at(
                gen=gen,
                x_t=x_t,  # (b, nl, dl)
                t=t,  # (b,)
                cond_tokens=cond_tokens,  # (b, m, d)
                cfg_scale=cfg_scale,
                use_ema=use_ema,
                ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            )  # (b, nl, dl)

        def _run(x_t_in: torch.Tensor, t_in: torch.Tensor, cond_in: torch.Tensor) -> torch.Tensor:
            """The checkpointed region: one velocity read. Args mirror the closure's."""
            return estimate_velocity_at(
                gen=gen,
                x_t=x_t_in,  # (b, nl, dl)
                t=t_in,  # (b,)
                cond_tokens=cond_in,  # (b, m, d)
                cfg_scale=cfg_scale,
                use_ema=use_ema,
                ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            )  # (b, nl, dl)

        return torch.utils.checkpoint.checkpoint(
            _run,
            x_t,
            t,
            cond_tokens,
            # Non-reentrant, matching every other checkpoint in this repo, and REQUIRED rather
            # than stylistic: the reentrant variant decides whether to build a graph from its
            # INPUTS' requires_grad, and `cond_tokens` is detached by contract here. Only `x_t`
            # carries a graph, and for a frozen teacher the parameters do not -- reentrant would
            # then hand back a graph-free velocity and train nothing, with no error.
            use_reentrant=False,
            # Belt-and-braces: `_assert_no_stochastic_depth` already guarantees there is no RNG
            # in this region, so this is insurance against a future block type rather than a
            # load-bearing flag. `t` and `e` are drawn OUTSIDE, unlike in
            # `compute_dmd_fake_flow_matching_loss` where preserving state is essential.
            preserve_rng_state=True,
        )  # (b, nl, dl)

    v_teacher = _velocity(
        gen=teacher_gen,
        cond_tokens=teacher_cond_tokens,  # (b, m, d)
        cfg_scale=float(teacher_cfg_scale),
        use_ema=teacher_use_ema,
    )  # (b, nl, dl)
    v_fake = _velocity(
        gen=fake_score_gen,
        cond_tokens=fake_score_cond_tokens,  # (b, m, d)
        # Pinned to 1.0, matching what `realuid_fake` (and `dmd_fake_flow_matching`) FIT this
        # model at. Reading it at another guidance would put it off-distribution, silently.
        cfg_scale=1.0,
        use_ema=fake_score_use_ema,
    )  # (b, nl, dl)

    loss_teacher = torch.nn.functional.mse_loss(input=v_teacher, target=target, reduction="mean")  # (,)
    loss_fake = torch.nn.functional.mse_loss(input=v_fake, target=target, reduction="mean")  # (,)

    return dict(
        loss=float(alpha) * (loss_teacher - loss_fake),  # (,)
        loss_teacher=loss_teacher.detach(),  # (,)
        loss_fake=loss_fake.detach(),  # (,)
        delta_sq=(v_teacher - v_fake).detach().pow(2).mean(),  # (,)
        t_mean=t.mean().detach(),  # (,)
    )


@register("realuid_fake")
def _realuid_fake_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_realuid_fake_loss``.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires ``generator`` (the fake model being fitted -- it is not the
            main generator, so it must be named) and ``data`` (the student, WITH a rollout).
            Params: ``alpha``, ``beta``, ``t_min``, ``t_max``,
            ``ffn_use_grad_checkpointing``.

    Returns:
        See ``compute_realuid_fake_loss``.
    """
    fake_name = _role_module(lspec=lspec, role="generator")
    # The `data` role, NOT `generator`: the samples come from the STUDENT while the model being
    # fitted is the fake velocity field. Two different generators, which is why this loss
    # declares two roles. `rollout_for` may serve this from a replay buffer instead of sampling;
    # the dict is the same shape either way, and a replayed sample is LEGAL here -- see below.
    sample = ctx.rollout_for(lspec=lspec, role="data")

    alpha = float(lspec.params["alpha"])
    uses_real = alpha < 1.0

    return compute_realuid_fake_loss(
        fake_gen=ctx.gen(fake_name),
        x1_gen=sample["x1"].detach(),  # (b, nl, dl) fixed data
        # THE SAMPLE'S OWN conditioning, which for a replayed latent is a PAST batch's. Same
        # argument as `dmd_fake_flow_matching`: this fits a CONDITIONAL field, so encoding the
        # current batch instead would fit the wrong conditional -- not a stale one -- and it
        # would be invisible in the loss curve.
        cond_tokens_gen=ctx.compute_cond_tokens(
            generator=fake_name,
            grad=True,
            cond=sample["cond"],
        )["tokens"],  # (b, m, d)
        # The real half is ALWAYS the current batch: it IS the batch's ground truth, so there is
        # nothing else it could be paired with. And it need not agree with the generated half --
        # the two are independent expectations, which is exactly what makes replay legal.
        #
        # Read in the FAKE MODEL's normalization, because that is the space `v_psi` predicts in.
        # `real_latent` asserts the latent width matches that generator; a mismatch in
        # latent_mean / latent_std between it and the student would survive that and is caught by
        # the shape assert plus the recipe-level requirement that all three share a tokenizer.
        x1_real=ctx.real_latent(generator=fake_name)["latent"] if uses_real else None,  # (b, nl, dl)
        # Not computed at all at alpha == 1, so the FGM arm pays no encoder forward for a term it
        # does not have.
        cond_tokens_real=(
            ctx.compute_cond_tokens(generator=fake_name, grad=True)["tokens"] if uses_real else None
        ),  # (b, m, d)
        alpha=alpha,
        beta=float(lspec.params["beta"]),
        t_min=float(lspec.params["t_min"]),
        t_max=float(lspec.params["t_max"]),
        # Pinned to 1.0 to match what a generator-phase loss QUERIES this model at
        # (`compute_realuid_distill_loss` and `compute_dmd_kl_loss` both hardcode 1.0). Reading it
        # off the data rollout instead would decouple the two the moment a rollout set a guidance
        # scale: fitted at one value, read at another. Only an IMF estimator consumes this.
        cfg_scale=1.0,
        ffn_use_grad_checkpointing=lspec.params["ffn_use_grad_checkpointing"],
    )


@register("realuid_distill")
def _realuid_distill_from_context(ctx: _StepContext, lspec: spec_mod.LossSpec) -> T.Dict[str, T.Any]:
    """Adapter for ``compute_realuid_distill_loss``.

    Args:
        ctx: Step context.
        lspec:
            Loss spec. Requires ``generator`` (the student q, with a ``with_grad: true``
            rollout), ``teacher`` (the reference p) and ``fake_score`` (the model fitted to q).
            The role names are identical to ``dmd_kl``'s so a phase running both reads as one
            thing. Params: ``alpha``, ``beta``, ``t_min``, ``t_max``, ``anchor_cfg_scale``,
            ``use_grad_checkpointing``, ``ffn_use_grad_checkpointing``. Whether each net is read
            live or from its EMA is ``roles.<role>.use_ema``.

    Returns:
        See ``compute_realuid_distill_loss``.
    """
    rollout_name = ctx.rollout_name_for(lspec=lspec, role="generator")
    assert ctx.rollout_spec(rollout_name).with_grad, (
        f"loss {lspec.name!r} (realuid_distill) needs a rollout with `with_grad: true` -- the whole "
        f"gradient is delivered THROUGH the sample, so a detached rollout would train nothing."
    )

    params = lspec.params
    teacher = lspec.roles["teacher"]
    fake_score = lspec.roles["fake_score"]

    out = compute_realuid_distill_loss(
        # THE SAME tensor `dmd_kl` pulls when both are in one phase -- the memo is keyed by
        # rollout name, so naming one rollout in both losses buys one shared sample and one
        # shared graph rather than two ODEs. See `_StepContext.rollout`.
        x1=ctx.rollout_for(lspec=lspec, role="generator")["x1"],  # (b, nl, dl) WITH grad
        teacher_gen=ctx.gen(teacher.module),
        teacher_cond_tokens=ctx.compute_cond_tokens(generator=teacher.module, grad=False)["tokens"],
        fake_score_gen=ctx.gen(fake_score.module),
        fake_score_cond_tokens=ctx.compute_cond_tokens(generator=fake_score.module, grad=False)["tokens"],
        alpha=float(params["alpha"]),
        beta=float(params["beta"]),
        t_min=float(params["t_min"]),
        t_max=float(params["t_max"]),
        teacher_cfg_scale=float(params["anchor_cfg_scale"]),
        teacher_use_ema=teacher.use_ema,
        fake_score_use_ema=fake_score.use_ema,
        use_grad_checkpointing=bool(params["use_grad_checkpointing"]),
        ffn_use_grad_checkpointing=params["ffn_use_grad_checkpointing"],
    )
    # Puts this term on the same ||dL/dx1|| axis as `dmd_kl` and every reward term. It is the
    # ONLY commensurable quantity between this loss and `dmd_kl` -- their loss values are not
    # comparable (DMD's is a surrogate whose magnitude means nothing) -- so it is what a
    # combined phase's two weights have to be set from.
    _add_grad_x1_norm(ctx=ctx, out=out, rollout_name=rollout_name)
    return out
